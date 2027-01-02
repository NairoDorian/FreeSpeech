//! Mutes the system output while dictating, so that music does not end up in the microphone.
//!
//! [`SystemAudioMuteGuard::engage`] mutes the default playback device unless the user already had,
//! and dropping the guard undoes only what the guard did. Implemented on Windows (WASAPI endpoint
//! volume); elsewhere the guard does nothing.
//!
//! COM is entered and left inside each call and the guard keeps no interface, only the device's
//! identifier. It can therefore be dropped on any thread, and it unmutes the device it muted even
//! if the default device has changed meanwhile.
//!
//! A process that is killed cannot run the destructor: the device then stays muted.

/// Keeps the default playback device muted; see the [module documentation](self).
#[derive(Debug, Default)]
#[must_use = "the audio is unmuted when the guard is dropped"]
pub struct SystemAudioMuteGuard {
    /// `None` when there is nothing to undo.
    muted: Option<imp::Muted>,
}

impl SystemAudioMuteGuard {
    /// Mutes the default playback device.
    ///
    /// Blocks on the audio service for a moment, so call it off the UI thread.
    pub fn engage() -> anyhow::Result<Self> {
        Ok(Self {
            muted: imp::mute()?,
        })
    }

    /// Whether this guard muted the device, and so will unmute it.
    #[must_use]
    pub fn muted_by_guard(&self) -> bool {
        self.muted.is_some()
    }
}

impl Drop for SystemAudioMuteGuard {
    fn drop(&mut self) {
        if let Some(muted) = self.muted.take()
            && let Err(err) = imp::unmute(&muted)
        {
            log::warn!("failed to unmute the system audio: {err:#}");
        }
    }
}

#[cfg(any(windows, test))]
trait MuteSwitch {
    fn is_muted(&self) -> anyhow::Result<bool>;
    fn set_muted(&self, muted: bool) -> anyhow::Result<()>;
}

/// Mutes `switch` unless it is muted already. Returns `true` if this call muted it.
#[cfg(any(windows, test))]
fn mute_if_audible(switch: &impl MuteSwitch) -> anyhow::Result<bool> {
    if switch.is_muted()? {
        return Ok(false);
    }
    switch.set_muted(true)?;
    Ok(true)
}

#[cfg(windows)]
mod imp {
    use std::marker::PhantomData;

    use anyhow::Context as _;
    use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
    use windows::Win32::Media::Audio::Endpoints::IAudioEndpointVolume;
    use windows::Win32::Media::Audio::{
        IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, eMultimedia, eRender,
    };
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        CoUninitialize,
    };
    use windows::core::PCWSTR;

    use super::{MuteSwitch, mute_if_audible};

    #[derive(Debug)]
    pub(super) struct Muted {
        /// Nul-terminated endpoint identifier.
        device_id: Vec<u16>,
    }

    /// COM on the current thread for as long as this lives.
    struct ComScope {
        uninitialize: bool,
        /// `CoUninitialize` belongs to the thread that initialized.
        _thread_bound: PhantomData<*const ()>,
    }

    impl ComScope {
        fn enter() -> anyhow::Result<Self> {
            // SAFETY: no reserved pointer; every success is balanced by `Drop` on this thread.
            let result = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            // A thread that is already single-threaded (the UI thread) is usable as it is.
            let uninitialize = result != RPC_E_CHANGED_MODE;
            if uninitialize {
                result.ok().context("CoInitializeEx failed")?;
            }
            Ok(Self {
                uninitialize,
                _thread_bound: PhantomData,
            })
        }
    }

    impl Drop for ComScope {
        fn drop(&mut self) {
            if self.uninitialize {
                // SAFETY: pairs with the successful `CoInitializeEx` of `enter`, on the same
                // thread; the interfaces obtained inside the scope are declared after it and so
                // have been released already.
                unsafe { CoUninitialize() };
            }
        }
    }

    impl MuteSwitch for IAudioEndpointVolume {
        fn is_muted(&self) -> anyhow::Result<bool> {
            // SAFETY: `self` is a live interface and COM is initialized by the caller's scope.
            let muted = unsafe { self.GetMute() }.context("GetMute failed")?;
            Ok(muted.as_bool())
        }

        fn set_muted(&self, muted: bool) -> anyhow::Result<()> {
            // SAFETY: as above; a null event context is allowed.
            unsafe { self.SetMute(muted, std::ptr::null()) }.context("SetMute failed")
        }
    }

    fn enumerator() -> anyhow::Result<IMMDeviceEnumerator> {
        // SAFETY: standard in-process COM activation of the system device enumerator.
        unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
            .context("failed to create the audio device enumerator")
    }

    fn volume_of(device: &IMMDevice) -> anyhow::Result<IAudioEndpointVolume> {
        // SAFETY: `device` is a live interface; no activation parameters are needed.
        unsafe { device.Activate::<IAudioEndpointVolume>(CLSCTX_ALL, None) }
            .context("failed to open the endpoint volume")
    }

    fn id_of(device: &IMMDevice) -> anyhow::Result<Vec<u16>> {
        // SAFETY: `device` is a live interface.
        let raw = unsafe { device.GetId() }.context("IMMDevice::GetId failed")?;
        // SAFETY: on success `GetId` returns a nul-terminated string, valid until freed below.
        let mut id = unsafe { raw.as_wide() }.to_vec();
        id.push(0);
        // SAFETY: `GetId` allocates with `CoTaskMemAlloc`, the caller frees it once, and `id` is
        // an independent copy.
        unsafe { CoTaskMemFree(Some(raw.0.cast_const().cast())) };
        Ok(id)
    }

    pub(super) fn mute() -> anyhow::Result<Option<Muted>> {
        let _com = ComScope::enter()?;
        let enumerator = enumerator()?;
        // SAFETY: `enumerator` is a live interface.
        let device = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eMultimedia) }
            .context("there is no default playback device")?;
        // Read the identifier first, so that nothing can fail once the device is muted.
        let device_id = id_of(&device)?;
        let volume = volume_of(&device)?;
        Ok(mute_if_audible(&volume)?.then_some(Muted { device_id }))
    }

    pub(super) fn unmute(muted: &Muted) -> anyhow::Result<()> {
        let _com = ComScope::enter()?;
        let enumerator = enumerator()?;
        // SAFETY: `device_id` is nul-terminated and outlives the call.
        let device = unsafe { enumerator.GetDevice(PCWSTR(muted.device_id.as_ptr())) }
            .context("the muted playback device is gone")?;
        volume_of(&device)?.set_muted(false)
    }
}

#[cfg(not(windows))]
mod imp {
    /// Nothing is ever muted here.
    #[derive(Debug)]
    pub(super) enum Muted {}

    pub(super) fn mute() -> anyhow::Result<Option<Muted>> {
        Ok(None)
    }

    pub(super) fn unmute(muted: &Muted) -> anyhow::Result<()> {
        match *muted {}
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    // The tests never call `engage` on Windows: it would mute the machine running them.

    #[derive(Default)]
    struct FakeSwitch {
        muted: Cell<bool>,
        writes: RefCell<Vec<bool>>,
    }

    impl MuteSwitch for FakeSwitch {
        fn is_muted(&self) -> anyhow::Result<bool> {
            Ok(self.muted.get())
        }

        fn set_muted(&self, muted: bool) -> anyhow::Result<()> {
            self.muted.set(muted);
            self.writes.borrow_mut().push(muted);
            Ok(())
        }
    }

    #[test]
    fn an_audible_device_is_muted_and_claimed() {
        let switch = FakeSwitch::default();
        assert!(mute_if_audible(&switch).expect("mute"));
        assert_eq!(*switch.writes.borrow(), [true]);
    }

    #[test]
    fn a_device_the_user_muted_is_left_alone() {
        let switch = FakeSwitch::default();
        switch.muted.set(true);
        assert!(!mute_if_audible(&switch).expect("query"));
        assert!(switch.writes.borrow().is_empty());
    }

    #[test]
    fn an_empty_guard_drops_without_touching_audio() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SystemAudioMuteGuard>();

        let guard = SystemAudioMuteGuard::default();
        assert!(!guard.muted_by_guard());
        drop(guard);
    }

    #[cfg(not(windows))]
    #[test]
    fn engaging_is_a_no_op_off_windows() {
        let guard = SystemAudioMuteGuard::engage().expect("no-op");
        assert!(!guard.muted_by_guard());
    }
}
