//! Audio device enumeration and concrete default endpoint resolution.
//!
//! On Windows, `cpal 0.18`'s `host.default_input_device()` / `host.default_output_device()` return
//! virtual handles that activate through `ActivateAudioInterfaceAsync` and install an
//! `IMMNotificationClient` whose callbacks initialize STA COM on arbitrary OS threads, causing
//! subsequent activations in the process to fail with `RPC_E_CHANGED_MODE`.
//!
//! This module resolves the system default endpoint directly through `IMMDeviceEnumerator`
//! (`GetDefaultAudioEndpoint` + `IMMDevice::GetId`) and matches it to the concrete enumerated
//! `cpal::Device` (`DeviceHandle::Specific`), which activates via plain `IMMDevice::Activate` and
//! registers zero notification clients.

use cpal::traits::{DeviceTrait, HostTrait};

/// Metadata and concrete `cpal::Device` handle for an audio endpoint.
pub struct CpalDeviceInfo {
    pub index: String,
    pub id: Option<String>,
    pub name: String,
    pub is_default: bool,
    pub device: cpal::Device,
}

/// Returns the platform-appropriate `cpal` host (ALSA on Linux, default host elsewhere).
#[must_use]
pub fn get_cpal_host() -> cpal::Host {
    #[cfg(target_os = "linux")]
    {
        cpal::host_from_id(cpal::HostId::Alsa).unwrap_or_else(|_| cpal::default_host())
    }
    #[cfg(not(target_os = "linux"))]
    {
        cpal::default_host()
    }
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "Unknown".to_owned())
}

fn device_backend_id(device: &cpal::Device) -> Option<String> {
    device.id().ok().map(|id| id.id().to_owned())
}

#[cfg(target_os = "windows")]
mod win_endpoint {
    use windows::Win32::Foundation::{RPC_E_CHANGED_MODE, S_FALSE, S_OK};
    use windows::Win32::Media::Audio::{
        EDataFlow, IMMDeviceEnumerator, MMDeviceEnumerator, eCapture, eConsole, eRender,
    };
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        CoUninitialize,
    };
    use windows::core::PWSTR;

    struct ComInitGuard {
        should_uninit: bool,
    }

    impl ComInitGuard {
        fn enter() -> Option<Self> {
            // SAFETY: `CoInitializeEx` initializes COM for the calling thread; `None` is the
            // documented reserved pointer.
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if hr == S_OK || hr == S_FALSE {
                Some(Self {
                    should_uninit: true,
                })
            } else if hr == RPC_E_CHANGED_MODE {
                // COM is already initialized on this thread in another apartment (e.g. STA on the
                // UI thread); `MMDeviceEnumerator` works across apartments and we must NOT call
                // `CoUninitialize` because we did not increment the init count.
                Some(Self {
                    should_uninit: false,
                })
            } else {
                None
            }
        }
    }

    impl Drop for ComInitGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                // SAFETY: balances a matching `S_OK` / `S_FALSE` `CoInitializeEx` on this thread.
                unsafe { CoUninitialize() };
            }
        }
    }

    struct CoTaskPwstr(PWSTR);

    impl Drop for CoTaskPwstr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `IMMDevice::GetId` via the COM task allocator.
                unsafe { CoTaskMemFree(Some(self.0.0.cast())) };
            }
        }
    }

    fn default_endpoint_id(flow: EDataFlow) -> Option<String> {
        let _com = ComInitGuard::enter()?;
        // SAFETY: COM is initialized on this thread; `MMDeviceEnumerator` is a valid CLSID and
        // `IMMDeviceEnumerator` is its documented interface.
        let enumerator: IMMDeviceEnumerator =
            unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }.ok()?;
        // SAFETY: `enumerator` is a valid COM interface pointer on an initialized COM thread.
        let device = unsafe { enumerator.GetDefaultAudioEndpoint(flow, eConsole) }.ok()?;
        // SAFETY: `device` is a valid `IMMDevice` interface; `GetId` returns a COM-allocated
        // null-terminated UTF-16 string that `CoTaskPwstr` frees on drop.
        let pwstr = CoTaskPwstr(unsafe { device.GetId() }.ok()?);
        // SAFETY: `pwstr.0` is a valid null-terminated UTF-16 string returned by `GetId`.
        unsafe { pwstr.0.to_string() }.ok()
    }

    pub(super) fn default_input_id() -> Option<String> {
        default_endpoint_id(eCapture)
    }

    pub(super) fn default_output_id() -> Option<String> {
        default_endpoint_id(eRender)
    }
}

/// Enumerates concrete input audio devices and marks the system default without instantiating
/// cpal's virtual default handle on Windows.
///
/// # Errors
/// Returns an error if the audio backend fails to enumerate input devices.
pub fn list_input_devices() -> Result<Vec<CpalDeviceInfo>, Box<dyn std::error::Error>> {
    let host = get_cpal_host();
    #[cfg(target_os = "windows")]
    let default_id = win_endpoint::default_input_id();
    #[cfg(not(target_os = "windows"))]
    let default_name = host.default_input_device().map(|d| device_name(&d));

    let mut out = Vec::new();
    for (index, device) in host.input_devices()?.enumerate() {
        let name = device_name(&device);
        let id = device_backend_id(&device);
        #[cfg(target_os = "windows")]
        let is_default = default_id.is_some() && id == default_id;
        #[cfg(not(target_os = "windows"))]
        let is_default = default_name.as_deref() == Some(name.as_str());

        out.push(CpalDeviceInfo {
            index: index.to_string(),
            id,
            name,
            is_default,
            device,
        });
    }
    Ok(out)
}

/// Enumerates concrete output audio devices and marks the system default without instantiating
/// cpal's virtual default handle on Windows.
///
/// # Errors
/// Returns an error if the audio backend fails to enumerate output devices.
pub fn list_output_devices() -> Result<Vec<CpalDeviceInfo>, Box<dyn std::error::Error>> {
    let host = get_cpal_host();
    #[cfg(target_os = "windows")]
    let default_id = win_endpoint::default_output_id();
    #[cfg(not(target_os = "windows"))]
    let default_name = host.default_output_device().map(|d| device_name(&d));

    let mut out = Vec::new();
    for (index, device) in host.output_devices()?.enumerate() {
        let name = device_name(&device);
        let id = device_backend_id(&device);
        #[cfg(target_os = "windows")]
        let is_default = default_id.is_some() && id == default_id;
        #[cfg(not(target_os = "windows"))]
        let is_default = default_name.as_deref() == Some(name.as_str());

        out.push(CpalDeviceInfo {
            index: index.to_string(),
            id,
            name,
            is_default,
            device,
        });
    }
    Ok(out)
}

#[cfg(not(target_os = "windows"))]
fn concrete_default_non_windows<I>(handle: cpal::Device, devices: Option<I>) -> CpalDeviceInfo
where
    I: Iterator<Item = cpal::Device>,
{
    let name = device_name(&handle);
    let found = devices.and_then(|devices| {
        devices
            .enumerate()
            .find(|(_, device)| device_name(device) == name)
    });
    match found {
        Some((index, device)) => CpalDeviceInfo {
            index: index.to_string(),
            id: device_backend_id(&device),
            name,
            is_default: true,
            device,
        },
        None => CpalDeviceInfo {
            index: "default".to_owned(),
            id: device_backend_id(&handle),
            name,
            is_default: true,
            device: handle,
        },
    }
}

/// Returns the system default input as a **concrete enumerated endpoint**, never cpal's virtual
/// default handle.
#[must_use]
pub fn default_input_endpoint() -> Option<CpalDeviceInfo> {
    #[cfg(target_os = "windows")]
    {
        let target_id = win_endpoint::default_input_id();
        let devices = list_input_devices().ok()?;
        if let Some(ref wanted) = target_id
            && let Some(found) = devices
                .into_iter()
                .find(|info| info.id.as_deref() == Some(wanted.as_str()))
        {
            return Some(found);
        }
        // Fallback: first concrete enumerated input device (still never cpal's virtual handle).
        list_input_devices().ok()?.into_iter().next()
    }
    #[cfg(not(target_os = "windows"))]
    {
        let host = get_cpal_host();
        let handle = host.default_input_device()?;
        Some(concrete_default_non_windows(
            handle,
            host.input_devices().ok(),
        ))
    }
}

/// Returns the system default output as a **concrete enumerated endpoint**, never cpal's virtual
/// default handle.
#[must_use]
pub fn default_output_endpoint() -> Option<CpalDeviceInfo> {
    #[cfg(target_os = "windows")]
    {
        let target_id = win_endpoint::default_output_id();
        let devices = list_output_devices().ok()?;
        if let Some(ref wanted) = target_id
            && let Some(found) = devices
                .into_iter()
                .find(|info| info.id.as_deref() == Some(wanted.as_str()))
        {
            return Some(found);
        }
        list_output_devices().ok()?.into_iter().next()
    }
    #[cfg(not(target_os = "windows"))]
    {
        let host = get_cpal_host();
        let handle = host.default_output_device()?;
        Some(concrete_default_non_windows(
            handle,
            host.output_devices().ok(),
        ))
    }
}
