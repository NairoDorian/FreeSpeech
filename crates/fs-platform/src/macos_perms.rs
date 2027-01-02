//! The macOS privacy permissions the application needs. Everywhere else they count as granted.
//!
//! Nothing here waits for the user: [`request`] makes the system ask, and the answer is seen by a
//! later [`check`]. A granted Input Monitoring permission may only take effect after a restart of
//! the application.

/// A switch in System Settings > Privacy & Security.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Permission {
    /// Sending keystrokes to other applications, and keeping hotkeys from reaching them.
    Accessibility,
    /// Seeing hotkeys while another application is focused.
    InputMonitoring,
    Microphone,
}

impl Permission {
    pub const ALL: [Self; 3] = [Self::Accessibility, Self::InputMonitoring, Self::Microphone];

    /// The address of the System Settings page with this switch.
    pub fn settings_url(self) -> &'static str {
        match self {
            Self::Accessibility => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            }
            Self::InputMonitoring => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
            }
            Self::Microphone => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionStatus {
    Granted,
    /// Refused, or, for everything but the microphone, possibly never asked for: macOS does not
    /// tell these apart.
    Denied,
    /// The user has not been asked yet. Only reported for the microphone.
    NotDetermined,
}

impl PermissionStatus {
    pub fn is_granted(self) -> bool {
        self == Self::Granted
    }
}

/// The current state. Cheap, shows nothing.
pub fn check(permission: Permission) -> PermissionStatus {
    os::check(permission)
}

/// Makes macOS show its permission dialog if it still does so for this application, and returns
/// the state as of now.
///
/// There is no dialog to open for the microphone: macOS shows it by itself when the application
/// first opens an input stream.
pub fn request(permission: Permission) -> PermissionStatus {
    os::request(permission)
}

/// Opens the System Settings page of `permission`. Does nothing on other platforms.
pub fn open_settings(permission: Permission) -> std::io::Result<()> {
    os::open_settings(permission)
}

#[cfg(not(target_os = "macos"))]
mod os {
    use std::io;

    use super::{Permission, PermissionStatus};

    pub(super) fn check(_permission: Permission) -> PermissionStatus {
        PermissionStatus::Granted
    }

    pub(super) fn request(_permission: Permission) -> PermissionStatus {
        PermissionStatus::Granted
    }

    pub(super) fn open_settings(_permission: Permission) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod os {
    use std::io;
    use std::process::Command;
    use std::thread;

    use core_foundation::base::TCFType;
    use core_foundation::boolean::CFBoolean;
    use core_foundation::dictionary::{CFDictionary, CFDictionaryRef};
    use core_foundation::string::{CFString, CFStringRef};
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    use super::{Permission, PermissionStatus};

    // SAFETY: these are the declarations of HIServices' AXUIElement.h; `Boolean` is a byte.
    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        static kAXTrustedCheckOptionPrompt: CFStringRef;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> u8;
    }

    // SAFETY: these are the declarations of CGEvent.h.
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGPreflightListenEventAccess() -> bool;
        fn CGRequestListenEventAccess() -> bool;
    }

    // SAFETY: an `NSString *` constant of AVMediaFormat.h. Naming it also links the framework,
    // without which the class below would not exist.
    #[link(name = "AVFoundation", kind = "framework")]
    unsafe extern "C" {
        static AVMediaTypeAudio: *const AnyObject;
    }

    /// `AVAuthorizationStatus`; the other values are "restricted" and "denied".
    const NOT_DETERMINED: isize = 0;
    const AUTHORIZED: isize = 3;

    pub(super) fn check(permission: Permission) -> PermissionStatus {
        match permission {
            Permission::Accessibility => status(is_trusted(false)),
            Permission::InputMonitoring => {
                // SAFETY: no arguments; available since macOS 10.15.
                status(unsafe { CGPreflightListenEventAccess() })
            }
            Permission::Microphone => microphone(),
        }
    }

    pub(super) fn request(permission: Permission) -> PermissionStatus {
        match permission {
            Permission::Accessibility => status(is_trusted(true)),
            Permission::InputMonitoring => {
                // SAFETY: no arguments; available since macOS 10.15.
                status(unsafe { CGRequestListenEventAccess() })
            }
            Permission::Microphone => microphone(),
        }
    }

    fn status(granted: bool) -> PermissionStatus {
        if granted {
            PermissionStatus::Granted
        } else {
            PermissionStatus::Denied
        }
    }

    fn is_trusted(prompt: bool) -> bool {
        // SAFETY: a constant string of the framework, which is retained here and never freed.
        let key = unsafe { CFString::wrap_under_get_rule(kAXTrustedCheckOptionPrompt) };
        let options = CFDictionary::from_CFType_pairs(&[(key, CFBoolean::from(prompt))]);
        // SAFETY: the dictionary is valid during the call and holds what this function expects.
        unsafe { AXIsProcessTrustedWithOptions(options.as_concrete_TypeRef()) != 0 }
    }

    fn microphone() -> PermissionStatus {
        // SAFETY: the selector takes an NSString constant and returns an NSInteger.
        let status: isize = unsafe {
            msg_send![
                class!(AVCaptureDevice),
                authorizationStatusForMediaType: AVMediaTypeAudio
            ]
        };
        match status {
            AUTHORIZED => PermissionStatus::Granted,
            NOT_DETERMINED => PermissionStatus::NotDetermined,
            _ => PermissionStatus::Denied,
        }
    }

    pub(super) fn open_settings(permission: Permission) -> io::Result<()> {
        let mut open = Command::new("/usr/bin/open")
            .arg(permission.settings_url())
            .spawn()?;
        // Waited for elsewhere, so that it neither blocks the caller nor stays a zombie.
        thread::Builder::new()
            .name("open-settings".to_owned())
            .spawn(move || open.wait())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_permission_has_its_own_settings_page() {
        let urls = Permission::ALL.map(Permission::settings_url);
        for url in urls {
            assert!(
                url.starts_with("x-apple.systempreferences:com.apple.preference.security?Privacy_")
            );
        }
        assert!(urls[0] != urls[1] && urls[1] != urls[2] && urls[0] != urls[2]);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn other_platforms_need_no_permission() {
        for permission in Permission::ALL {
            assert!(check(permission).is_granted());
            assert!(request(permission).is_granted());
            assert!(open_settings(permission).is_ok());
        }
    }
}
