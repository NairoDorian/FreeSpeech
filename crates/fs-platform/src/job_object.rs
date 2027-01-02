//! Ties child processes to the lifetime of this one.
//!
//! A `llama-server` that outlives a crashed application keeps its port and its video memory. On
//! Windows the kernel ends every process of a [`ProcessJob`] when the last handle to the job is
//! closed, which a crash does too. Other platforms have no equivalent that works from the parent's
//! side; there a `ProcessJob` does nothing, and the supervisor has to stop its children itself.

use std::process::Child;

use anyhow::Result;

/// A group of processes that ends when this value is dropped. Hold it for as long as the children
/// should run.
#[derive(Debug)]
pub struct ProcessJob {
    #[cfg(windows)]
    handle: std::os::windows::io::OwnedHandle,
}

#[cfg(not(windows))]
impl ProcessJob {
    pub fn new() -> Result<Self> {
        Ok(Self {})
    }

    pub fn assign_pid(&self, _pid: u32) -> Result<()> {
        Ok(())
    }

    pub fn assign_child(&self, _child: &Child) -> Result<()> {
        Ok(())
    }
}

#[cfg(windows)]
impl ProcessJob {
    pub fn new() -> Result<Self> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

        use anyhow::Context as _;
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::JobObjects::{
            CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        // SAFETY: no pointer is passed: the job gets no name and default security.
        let job = unsafe { CreateJobObjectW(None, None) }.context("create a job object")?;
        // SAFETY: the handle was just opened and has no other owner.
        let handle = unsafe { OwnedHandle::from_raw_handle(job.0) };

        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: the pointer is to the structure this information class takes, which outlives the
        // call, and the size is that of the structure.
        unsafe {
            SetInformationJobObject(
                HANDLE(handle.as_raw_handle()),
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        }
        .context("set the limits of the job object")?;
        Ok(Self { handle })
    }

    /// Adds a running process. Prefer [`Self::assign_child`] for one this process has started: an
    /// id may have been given to another process once its owner has ended.
    pub fn assign_pid(&self, pid: u32) -> Result<()> {
        use std::os::windows::io::{AsHandle, FromRawHandle, OwnedHandle};

        use anyhow::Context as _;
        use windows::Win32::System::Threading::{
            OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
        };

        // SAFETY: passes values only; the result is checked.
        let process = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, false, pid) }
            .with_context(|| format!("open process {pid}"))?;
        // SAFETY: the handle was just opened and has no other owner.
        let process = unsafe { OwnedHandle::from_raw_handle(process.0) };
        self.assign(process.as_handle())
    }

    /// Adds a child. What it starts from then on belongs to the job as well.
    pub fn assign_child(&self, child: &Child) -> Result<()> {
        use std::os::windows::io::AsHandle;

        self.assign(child.as_handle())
    }

    fn assign(&self, process: std::os::windows::io::BorrowedHandle<'_>) -> Result<()> {
        use std::os::windows::io::AsRawHandle;

        use anyhow::Context as _;
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::JobObjects::AssignProcessToJobObject;

        // SAFETY: both handles are borrowed and therefore open during the call.
        unsafe {
            AssignProcessToJobObject(
                HANDLE(self.handle.as_raw_handle()),
                HANDLE(process.as_raw_handle()),
            )
        }
        .context("add the process to the job object")
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    /// A process that runs for half a minute if nothing ends it.
    fn sleeper() -> Child {
        Command::new("ping")
            .args(["-n", "30", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .expect("start ping")
    }

    fn ends_soon(child: &mut Child) -> bool {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if child.try_wait().expect("query the child").is_some() {
                return true;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let _ = child.kill();
        let _ = child.wait();
        false
    }

    #[test]
    fn dropping_the_job_ends_its_processes() {
        let job = ProcessJob::new().expect("create a job");
        let mut by_pid = sleeper();
        let mut by_handle = sleeper();
        job.assign_pid(by_pid.id()).expect("assign by id");
        job.assign_child(&by_handle).expect("assign by handle");
        assert!(by_pid.try_wait().expect("query the child").is_none());
        assert!(by_handle.try_wait().expect("query the child").is_none());

        drop(job);
        let ended = [ends_soon(&mut by_pid), ends_soon(&mut by_handle)];
        assert_eq!(ended, [true, true]);
    }

    #[test]
    fn a_process_that_does_not_exist_is_an_error() {
        let job = ProcessJob::new().expect("create a job");
        // Ids are multiples of four, and 0 is the idle process.
        assert!(job.assign_pid(0).is_err());
    }
}
