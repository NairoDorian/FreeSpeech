//! Hybrid CPU scheduling and power-throttling QoS hints.
//!
//! On Windows 11 hybrid CPUs (such as Intel 12th–14th Gen P-core + E-core processors),
//! background/tray/hidden-overlay processes like FreeSpeech are frequently demoted by the OS
//! scheduler or Intel Thread Director onto E-cores (Efficiency Mode / EcoQoS).
//!
//! Calling [`prefer_p_cores_for_current_process`] at application startup does two things using
//! documented, non-privileged Win32 APIs:
//!
//! 1. **Disables EcoQoS** (`SetProcessInformation(ProcessPowerThrottling)` with
//!    `ControlMask = EXECUTION_SPEED`, `StateMask = 0`) so Windows never throttles FreeSpeech
//!    when its window is hidden or minimized to the tray.
//! 2. **Applies soft P-core CPU Sets** (`SetProcessDefaultCpuSets` with all logical processors in
//!    the highest `EfficiencyClass` returned by `GetSystemCpuSetInformation`). Unlike hard
//!    `SetProcessAffinityMask`, Windows CPU Sets are **soft affinity**: the scheduler runs threads
//!    on P-cores first and automatically overflows onto E-cores as an extra bonus when all P-cores
//!    are saturated, without ever hard-locking E-cores out.

/// Summary of the hybrid P-core / QoS configuration applied to the current process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuQosReport {
    /// Whether OS EcoQoS / Efficiency Mode throttling was explicitly disabled.
    pub eco_qos_disabled: bool,
    /// Number of highest-efficiency-class (P-core) logical processors detected (`0` if homogeneous
    /// or unsupported).
    pub p_core_lps: usize,
    /// Number of lower-efficiency-class (E-core) logical processors detected.
    pub e_core_lps: usize,
    /// Whether soft P-core CPU Sets were applied via `SetProcessDefaultCpuSets`.
    pub soft_p_core_sets_applied: bool,
}

impl CpuQosReport {
    /// Returns `true` when the host CPU exposes distinct performance and efficiency classes.
    #[must_use]
    pub const fn is_hybrid(&self) -> bool {
        self.p_core_lps > 0 && self.e_core_lps > 0
    }
}

/// Opts the current process out of OS background Efficiency Mode and (on hybrid CPUs) sets soft
/// default CPU Sets preferring P-cores while leaving E-cores available for overflow.
///
/// Safe to call early in `main()` on every platform; non-Windows platforms return an empty report.
pub fn prefer_p_cores_for_current_process() -> CpuQosReport {
    #[cfg(windows)]
    {
        windows_imp::prefer_p_cores_for_current_process()
    }
    #[cfg(not(windows))]
    {
        CpuQosReport::default()
    }
}

/// Disables EcoQoS and raises priority on the calling thread for real-time audio capture or FFT
/// processing.
///
/// Returns `true` if the thread QoS/priority boost succeeded on this platform.
pub fn boost_audio_thread() -> bool {
    #[cfg(windows)]
    {
        windows_imp::boost_audio_thread()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Returns the current process's active soft CPU Set IDs (empty if unset or unsupported).
#[cfg(test)]
fn current_process_default_cpu_sets() -> Vec<u32> {
    #[cfg(windows)]
    {
        windows_imp::current_process_default_cpu_sets()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

#[cfg(windows)]
mod windows_imp {
    use core::ffi::c_void;

    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation, SetThreadInformation, SetThreadPriority,
        THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_HIGHEST, ThreadPowerThrottling,
    };

    use super::CpuQosReport;

    /// Byte offsets inside Win32 `SYSTEM_CPU_SET_INFORMATION` (`Type == CpuSetInformation == 0`).
    ///
    /// Layout (stable ABI since Windows 10 1507):
    /// - `0..4`: `Size: u32`
    /// - `4..8`: `Type: u32` (`0` = `CpuSetInformation`)
    /// - `8..12`: `CpuSet.Id: u32`
    /// - `18`: `CpuSet.EfficiencyClass: u8`
    const CPU_SET_MIN_RECORD_SIZE: usize = 20;
    const CPU_SET_TYPE_INFO: u32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemCpuSetInformation(
            information: *mut c_void,
            buffer_length: u32,
            returned_length: *mut u32,
            process: *mut c_void,
            flags: u32,
        ) -> i32;

        fn SetProcessDefaultCpuSets(
            process: *mut c_void,
            cpu_set_ids: *const u32,
            cpu_set_id_count: u32,
        ) -> i32;

        #[cfg(test)]
        fn GetProcessDefaultCpuSets(
            process: *mut c_void,
            cpu_set_ids: *mut u32,
            cpu_set_id_count: u32,
            required_id_count: *mut u32,
        ) -> i32;
    }

    pub(super) fn prefer_p_cores_for_current_process() -> CpuQosReport {
        // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the calling process.
        let proc_handle: HANDLE = unsafe { GetCurrentProcess() };

        let throttling = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        // SAFETY: `throttling` is a valid stack-local `PROCESS_POWER_THROTTLING_STATE` whose exact
        // byte size is passed to `SetProcessInformation` for the current process pseudo-handle.
        let eco_qos_disabled = unsafe {
            SetProcessInformation(
                proc_handle,
                ProcessPowerThrottling,
                (&raw const throttling).cast::<c_void>(),
                size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
            )
            .is_ok()
        };

        let (p_ids, e_core_lps) = enumerate_p_core_cpu_set_ids();
        let p_core_lps = p_ids.len();
        let mut soft_p_core_sets_applied = false;

        if !p_ids.is_empty() && e_core_lps > 0 {
            // SAFETY: `proc_handle.0` is the current process pseudo-handle, and `p_ids` is a live
            // contiguous slice of valid CPU Set IDs returned by `GetSystemCpuSetInformation`.
            let ok = unsafe {
                SetProcessDefaultCpuSets(proc_handle.0, p_ids.as_ptr(), p_ids.len() as u32)
            };
            soft_p_core_sets_applied = ok != 0;
        }

        let report = CpuQosReport {
            eco_qos_disabled,
            p_core_lps,
            e_core_lps,
            soft_p_core_sets_applied,
        };
        log::debug!(
            "cpu_qos: eco_qos_disabled={} p_core_lps={} e_core_lps={} soft_p_core_sets_applied={}",
            report.eco_qos_disabled,
            report.p_core_lps,
            report.e_core_lps,
            report.soft_p_core_sets_applied,
        );
        report
    }

    pub(super) fn boost_audio_thread() -> bool {
        // SAFETY: `GetCurrentThread` returns the pseudo-handle for the calling thread.
        let thread_handle: HANDLE = unsafe { GetCurrentThread() };

        let throttling = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        // SAFETY: `throttling` is a valid stack-local `THREAD_POWER_THROTTLING_STATE` passed to
        // `SetThreadInformation` for the calling thread pseudo-handle.
        let qos_ok = unsafe {
            SetThreadInformation(
                thread_handle,
                ThreadPowerThrottling,
                (&raw const throttling).cast::<c_void>(),
                size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
            )
            .is_ok()
        };
        // SAFETY: Raising the calling audio thread to `THREAD_PRIORITY_HIGHEST` requires no
        // special privileges and never starves kernel/input threads like `TIME_CRITICAL` can.
        let prio_ok = unsafe { SetThreadPriority(thread_handle, THREAD_PRIORITY_HIGHEST).is_ok() };
        qos_ok || prio_ok
    }

    /// Queries `GetSystemCpuSetInformation` and returns `(p_core_cpu_set_ids, e_core_lp_count)`.
    ///
    /// On homogeneous CPUs (where all logical processors share the same `EfficiencyClass`),
    /// returns `(Vec::new(), 0)` so the OS default scheduling is left untouched.
    fn enumerate_p_core_cpu_set_ids() -> (Vec<u32>, usize) {
        let mut required: u32 = 0;
        // SAFETY: First probe call passes null buffer and zero length to query the required size.
        unsafe {
            let _ = GetSystemCpuSetInformation(
                core::ptr::null_mut(),
                0,
                &raw mut required,
                core::ptr::null_mut(),
                0,
            );
        }
        if required == 0 {
            return (Vec::new(), 0);
        }

        let mut buf = vec![0u8; required as usize];
        let mut written: u32 = 0;
        // SAFETY: `buf` is allocated with `required` bytes and remains exclusively owned while
        // `GetSystemCpuSetInformation` writes into it.
        let ok = unsafe {
            GetSystemCpuSetInformation(
                buf.as_mut_ptr().cast::<c_void>(),
                required,
                &raw mut written,
                core::ptr::null_mut(),
                0,
            )
        };
        if ok == 0 {
            return (Vec::new(), 0);
        }

        parse_cpu_set_records(&buf[..(written as usize).min(buf.len())])
    }

    pub(super) fn parse_cpu_set_records(bytes: &[u8]) -> (Vec<u32>, usize) {
        let mut entries: Vec<(u32, u8)> = Vec::new();
        let mut max_eff: u8 = 0;
        let mut min_eff: u8 = u8::MAX;
        let mut offset: usize = 0;

        while offset + 8 <= bytes.len() {
            let size = u32::from_ne_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            if size < 8 || offset + size > bytes.len() {
                break;
            }
            let record_type = u32::from_ne_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]);
            if record_type == CPU_SET_TYPE_INFO && size >= CPU_SET_MIN_RECORD_SIZE {
                let id = u32::from_ne_bytes([
                    bytes[offset + 8],
                    bytes[offset + 9],
                    bytes[offset + 10],
                    bytes[offset + 11],
                ]);
                let eff = bytes[offset + 18];
                max_eff = max_eff.max(eff);
                min_eff = min_eff.min(eff);
                entries.push((id, eff));
            }
            offset += size;
        }

        if entries.is_empty() || max_eff <= min_eff {
            return (Vec::new(), 0);
        }

        let mut p_ids = Vec::new();
        let mut e_count = 0usize;
        for (id, eff) in entries {
            if eff == max_eff {
                p_ids.push(id);
            } else {
                e_count += 1;
            }
        }
        (p_ids, e_count)
    }

    #[cfg(test)]
    pub(super) fn current_process_default_cpu_sets() -> Vec<u32> {
        // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the calling process.
        let proc_handle: HANDLE = unsafe { GetCurrentProcess() };
        let mut ids = vec![0u32; 128];
        let mut required: u32 = 0;
        // SAFETY: `ids` has capacity 128 `u32` elements and `required` is a valid stack output.
        let ok = unsafe {
            GetProcessDefaultCpuSets(
                proc_handle.0,
                ids.as_mut_ptr(),
                ids.len() as u32,
                &raw mut required,
            )
        };
        if ok == 0 {
            return Vec::new();
        }
        ids.truncate((required as usize).min(ids.len()));
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefer_p_cores_succeeds_and_applies_soft_sets_on_hybrid_windows() {
        let report = prefer_p_cores_for_current_process();
        #[cfg(windows)]
        {
            assert!(
                report.eco_qos_disabled,
                "EcoQoS disable should succeed on Windows 10/11"
            );
            if report.is_hybrid() {
                assert!(
                    report.soft_p_core_sets_applied,
                    "soft P-core CPU sets should apply on hybrid CPUs"
                );
                let active = current_process_default_cpu_sets();
                assert_eq!(
                    active.len(),
                    report.p_core_lps,
                    "active default CPU sets should match detected P-core LP count"
                );
            }
        }
        #[cfg(not(windows))]
        {
            assert!(!report.eco_qos_disabled);
            assert!(!report.soft_p_core_sets_applied);
        }
    }

    #[test]
    fn boost_audio_thread_runs_safely_on_worker_thread() {
        let ok = std::thread::spawn(boost_audio_thread)
            .join()
            .expect("audio thread test should not panic");
        #[cfg(windows)]
        assert!(ok);
        #[cfg(not(windows))]
        assert!(!ok);
    }

    #[cfg(windows)]
    #[test]
    fn parse_cpu_set_records_splits_hybrid_and_ignores_homogeneous() {
        fn make_record(id: u32, eff: u8) -> [u8; 32] {
            let mut rec = [0u8; 32];
            rec[0..4].copy_from_slice(&32u32.to_ne_bytes());
            rec[4..8].copy_from_slice(&0u32.to_ne_bytes());
            rec[8..12].copy_from_slice(&id.to_ne_bytes());
            rec[18] = eff;
            rec
        }

        // Hybrid: 2 P-cores (eff=1) + 2 E-cores (eff=0)
        let mut hybrid = Vec::new();
        hybrid.extend_from_slice(&make_record(0x100, 1));
        hybrid.extend_from_slice(&make_record(0x101, 1));
        hybrid.extend_from_slice(&make_record(0x102, 0));
        hybrid.extend_from_slice(&make_record(0x103, 0));
        let (p_ids, e_count) = windows_imp::parse_cpu_set_records(&hybrid);
        assert_eq!(p_ids, vec![0x100, 0x101]);
        assert_eq!(e_count, 2);

        // Homogeneous: all eff=0 -> returns empty so default scheduling is untouched
        let mut homo = Vec::new();
        homo.extend_from_slice(&make_record(0x100, 0));
        homo.extend_from_slice(&make_record(0x101, 0));
        let (p_ids, e_count) = windows_imp::parse_cpu_set_records(&homo);
        assert!(p_ids.is_empty());
        assert_eq!(e_count, 0);
    }
}
