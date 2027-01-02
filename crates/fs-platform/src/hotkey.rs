//! Global hotkeys, delivered by event.
//!
//! One thread blocks in [`KeyboardListener::recv`] and matches key events against the registered
//! bindings; registering, updating and suspending only touch shared state, so no command channel
//! has to be polled. This deliberately sits on `handy-keys`' listener and not on its
//! `HotkeyManager`: the manager runs a second thread that wakes every 100 ms, and its receiver
//! cannot be waited on while another thread registers a hotkey.
//!
//! What remains is inside `handy-keys` 0.3.6: its Windows hook thread wakes every 10 ms to look at
//! its stop flag. Only a change in that crate can remove it.
//!
//! Where no listener can run (macOS without the Accessibility permission, Linux without access to
//! `/dev/input`), the service still works as the one source of hotkey events:
//! [`HotkeyService::trigger_external`] feeds it from a compositor keybinding that launches the app
//! with a command-line flag, and [`HotkeyService::retry_backend`] picks the keyboard up once access
//! is granted.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;

use handy_keys::{BlockingHotkeys, Hotkey, Key, KeyEvent, KeyboardListener, Modifiers};

/// Identifiers of the bindings the application defines. Any other string works too.
pub mod binding {
    pub const TRANSCRIBE: &str = "transcribe";
    pub const TRANSCRIBE_WITH_POST_PROCESS: &str = "transcribe_with_post_process";
    pub const MULTI_STT_TRANSCRIBE: &str = "multi_stt_transcribe";
    pub const PUSH_TO_TALK: &str = "push_to_talk";
    pub const CANCEL: &str = "cancel";
    pub const LIVE_MODE: &str = "live_mode";
    pub const FIX_LAST_TAKE: &str = "fix_last_take";
}

/// How long a dropped [`SuspendGuard`] keeps hotkeys off. Injected keys reach the hook thread
/// after the call that injected them has returned, so resuming at once would still see them.
const RESUME_SETTLE: Duration = Duration::from_millis(250);

/// A binding was pressed or released.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeyActionEvent {
    pub binding_id: String,
    pub pressed: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum HotkeyError {
    #[error("the shortcut is empty")]
    Empty,
    #[error("\"{hotkey}\" is not a valid shortcut: {reason}")]
    Invalid { hotkey: String, reason: String },
    #[error("\"{hotkey}\" is already used by \"{binding_id}\"")]
    InUse { hotkey: String, binding_id: String },
    #[error("global hotkeys are unavailable: {0}")]
    Backend(String),
}

/// What is delivering key events.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotkeyBackend {
    /// Hotkeys work and the focused application does not see them.
    Blocking,
    /// Hotkeys work but also reach the focused application (Linux without `/dev/uinput`).
    PassThrough,
    /// No keyboard access; only [`HotkeyService::trigger_external`] delivers events.
    Unavailable(String),
}

/// Parses `raw` and returns its canonical spelling ("Control + SPACE" becomes `ctrl+space`), the
/// same one the settings of earlier releases hold.
pub fn normalize_hotkey(raw: &str) -> Result<String, HotkeyError> {
    parse_hotkey(raw).map(|hotkey| hotkey.to_handy_string())
}

fn parse_hotkey(raw: &str) -> Result<Hotkey, HotkeyError> {
    if raw.trim().is_empty() {
        return Err(HotkeyError::Empty);
    }
    let invalid = |reason: String| HotkeyError::Invalid {
        hotkey: raw.trim().to_owned(),
        reason,
    };
    let hotkey: Hotkey = raw
        .parse()
        .map_err(|err: handy_keys::Error| invalid(err.to_string()))?;
    if !cfg!(target_os = "macos") && hotkey.modifiers.contains(Modifiers::FN) {
        return Err(invalid("the Fn key is only visible on macOS".to_owned()));
    }
    Ok(hotkey)
}

struct Binding {
    hotkey: Hotkey,
    pressed: bool,
}

/// The bindings and the press state derived from key events. Holds no OS resource.
#[derive(Default)]
struct Registry {
    bindings: BTreeMap<String, Binding>,
    suspended: usize,
    /// Keys that went down while suspended. Their auto-repeat must not fire a hotkey after the
    /// resume, e.g. the combination the user has just recorded and is still holding.
    ignored_keys: HashSet<Key>,
}

impl Registry {
    /// Binds `id` to `hotkey`, replacing what it was bound to. Returns the release of a binding
    /// that was held, so a push-to-talk recording cannot be left running.
    fn bind(&mut self, id: &str, hotkey: Hotkey) -> Result<Option<HotkeyActionEvent>, HotkeyError> {
        if let Some((other, _)) = self
            .bindings
            .iter()
            .find(|(other, bound)| other.as_str() != id && bound.hotkey == hotkey)
        {
            return Err(HotkeyError::InUse {
                hotkey: hotkey.to_handy_string(),
                binding_id: other.clone(),
            });
        }
        if self.bindings.get(id).is_some_and(|b| b.hotkey == hotkey) {
            return Ok(None);
        }
        let released = self.unbind(id);
        self.bindings.insert(
            id.to_owned(),
            Binding {
                hotkey,
                pressed: false,
            },
        );
        Ok(released)
    }

    fn unbind(&mut self, id: &str) -> Option<HotkeyActionEvent> {
        self.bindings
            .remove(id)
            .filter(|binding| binding.pressed)
            .map(|_| HotkeyActionEvent {
                binding_id: id.to_owned(),
                pressed: false,
            })
    }

    fn suspend(&mut self) {
        if self.suspended == 0 {
            self.ignored_keys.clear();
        }
        self.suspended += 1;
    }

    fn resume(&mut self) {
        self.suspended = self.suspended.saturating_sub(1);
    }

    /// Applies one key event. Presses follow `handy-keys`' own rules: a binding fires once until it
    /// is released, a key release ends it, and a modifier release ends it when its modifiers no
    /// longer match. Releases are delivered while suspended, presses are not.
    fn process(&mut self, event: &KeyEvent) -> Vec<HotkeyActionEvent> {
        if let Some(key) = event.key {
            if !event.is_key_down {
                self.ignored_keys.remove(&key);
            } else if self.suspended > 0 {
                self.ignored_keys.insert(key);
            }
        }
        let may_press = self.suspended == 0
            && event
                .key
                .is_none_or(|key| !self.ignored_keys.contains(&key));

        let mut actions = Vec::new();
        for (id, binding) in &mut self.bindings {
            let matches = binding.hotkey.modifiers.matches(event.modifiers);
            let pressed = if event.is_key_down {
                binding.pressed || (may_press && matches && binding.hotkey.key == event.key)
            } else {
                binding.pressed
                    && !match event.key {
                        Some(_) => binding.hotkey.key == event.key,
                        None => !matches,
                    }
            };
            if pressed != binding.pressed {
                binding.pressed = pressed;
                actions.push(HotkeyActionEvent {
                    binding_id: id.clone(),
                    pressed,
                });
            }
        }
        actions
    }

    /// The hotkeys the focused application must not see.
    fn blocked(&self) -> HashSet<Hotkey> {
        if self.suspended > 0 {
            return HashSet::new();
        }
        self.bindings.values().map(|b| b.hotkey).collect()
    }
}

struct Shared {
    registry: Mutex<Registry>,
    /// Read by the keyboard hook for every key, so it is only ever held for a swap.
    blocked: BlockingHotkeys,
    backend: Mutex<HotkeyBackend>,
    events: async_channel::Sender<HotkeyActionEvent>,
    stopped: AtomicBool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn set_backend(&self, backend: HotkeyBackend) {
        *lock(&self.backend) = backend;
    }

    fn publish_blocked(&self, registry: &Registry) {
        let blocked = registry.blocked();
        *lock(&self.blocked) = blocked;
    }

    /// Never blocks: the channel is unbounded. Called with the registry locked, which keeps
    /// events in the order the state changed.
    fn emit(&self, event: HotkeyActionEvent) {
        log::debug!(
            "hotkey {} {}",
            event.binding_id,
            if event.pressed { "pressed" } else { "released" }
        );
        let _ = self.events.try_send(event);
    }

    fn resume(&self) {
        let mut registry = lock(&self.registry);
        registry.resume();
        self.publish_blocked(&registry);
    }
}

/// The application's global hotkeys. Keep one for the lifetime of the process.
pub struct HotkeyService {
    shared: Arc<Shared>,
    events: async_channel::Receiver<HotkeyActionEvent>,
}

impl HotkeyService {
    /// Starts listening to the keyboard.
    ///
    /// On macOS and Linux missing access is not an error: the returned service reports
    /// [`HotkeyBackend::Unavailable`] and can be retried. On Windows no permission is involved, so
    /// a failure is returned.
    pub fn start() -> Result<Self, HotkeyError> {
        let service = Self::without_backend();
        match service.retry_backend() {
            Ok(()) => Ok(service),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Err(err) => {
                log::warn!("{err}; only command-line triggers will work until access is granted");
                Ok(service)
            }
            #[cfg(not(any(target_os = "macos", target_os = "linux")))]
            Err(err) => Err(err),
        }
    }

    /// A service that never touches the keyboard: bindings are kept and validated, and only
    /// [`trigger_external`](Self::trigger_external) delivers events. For a desktop where the user
    /// turned global hotkeys off, and for tests.
    #[must_use]
    pub fn without_backend() -> Self {
        let (sender, events) = async_channel::unbounded();
        Self {
            shared: Arc::new(Shared {
                registry: Mutex::new(Registry::default()),
                blocked: BlockingHotkeys::default(),
                backend: Mutex::new(HotkeyBackend::Unavailable("not started".to_owned())),
                events: sender,
                stopped: AtomicBool::new(false),
            }),
            events,
        }
    }

    /// Opens the keyboard if it is not open yet, e.g. after the user granted access. The bindings
    /// registered so far apply at once.
    pub fn retry_backend(&self) -> Result<(), HotkeyError> {
        let mut backend = lock(&self.shared.backend);
        if !matches!(*backend, HotkeyBackend::Unavailable(_)) {
            return Ok(());
        }
        let opened = open_listener(&self.shared.blocked).and_then(|(listener, mode)| {
            let shared = Arc::clone(&self.shared);
            thread::Builder::new()
                .name("hotkeys".to_owned())
                .spawn(move || deliver_events(&listener, &shared))
                .map(|_| mode)
                .map_err(|err| err.to_string())
        });
        match opened {
            Ok(mode) => {
                log::info!("global hotkeys: {mode:?}");
                *backend = mode;
                Ok(())
            }
            Err(reason) => {
                *backend = HotkeyBackend::Unavailable(reason.clone());
                Err(HotkeyError::Backend(reason))
            }
        }
    }

    #[must_use]
    pub fn backend(&self) -> HotkeyBackend {
        lock(&self.shared.backend).clone()
    }

    /// Presses and releases, in order. Clones share one queue: each event reaches one receiver.
    #[must_use]
    pub fn events(&self) -> async_channel::Receiver<HotkeyActionEvent> {
        self.events.clone()
    }

    /// Binds `id` to `hotkey`, replacing its current one, and returns the canonical spelling to
    /// store. On an error the current binding stays in place.
    pub fn register(&self, id: &str, hotkey: &str) -> Result<String, HotkeyError> {
        let hotkey = parse_hotkey(hotkey)?;
        let mut registry = lock(&self.shared.registry);
        if let Some(released) = registry.bind(id, hotkey)? {
            self.shared.emit(released);
        }
        self.shared.publish_blocked(&registry);
        Ok(hotkey.to_handy_string())
    }

    /// [`register`](Self::register), where a blank `hotkey` leaves `id` unbound. Settings store an
    /// unassigned shortcut as an empty string.
    pub fn update(&self, id: &str, hotkey: &str) -> Result<Option<String>, HotkeyError> {
        if hotkey.trim().is_empty() {
            self.unregister(id);
            return Ok(None);
        }
        self.register(id, hotkey).map(Some)
    }

    /// Removes the binding, if there is one. A held hotkey is reported as released.
    pub fn unregister(&self, id: &str) {
        let mut registry = lock(&self.shared.registry);
        if let Some(released) = registry.unbind(id) {
            self.shared.emit(released);
        }
        self.shared.publish_blocked(&registry);
    }

    /// The registered bindings and their canonical hotkeys, sorted by identifier.
    #[must_use]
    pub fn bindings(&self) -> Vec<(String, String)> {
        lock(&self.shared.registry)
            .bindings
            .iter()
            .map(|(id, binding)| (id.clone(), binding.hotkey.to_handy_string()))
            .collect()
    }

    /// Turns every hotkey off until the guard is dropped, plus a short settle time.
    ///
    /// Hold it around GPUI's `window.activate()`, which injects an Alt press that would otherwise
    /// fire (or be swallowed by) an Alt-only hotkey, and while recording a new shortcut. A hotkey
    /// that is already held still reports its release. Guards nest.
    #[must_use = "hotkeys resume when the guard is dropped"]
    pub fn suspend_temporarily(&self) -> SuspendGuard {
        let mut registry = lock(&self.shared.registry);
        registry.suspend();
        self.shared.publish_blocked(&registry);
        SuspendGuard {
            shared: Some(Arc::clone(&self.shared)),
        }
    }

    /// Delivers an event for a trigger that is not the keyboard, such as a second launch with
    /// `--toggle`. Works with every backend and while suspended.
    pub fn trigger_external(&self, binding_id: &str, pressed: bool) {
        let _registry = lock(&self.shared.registry);
        self.shared.emit(HotkeyActionEvent {
            binding_id: binding_id.to_owned(),
            pressed,
        });
    }
}

impl Drop for HotkeyService {
    /// Hotkeys stop at once. The listener thread is blocked waiting for a key and cannot be woken
    /// from outside `handy-keys`, so it ends (and removes its hook) at the next one.
    fn drop(&mut self) {
        self.shared.stopped.store(true, Ordering::Release);
        let mut registry = lock(&self.shared.registry);
        registry.bindings.clear();
        self.shared.publish_blocked(&registry);
        self.shared.events.close();
    }
}

/// Keeps hotkeys off; see [`HotkeyService::suspend_temporarily`].
pub struct SuspendGuard {
    shared: Option<Arc<Shared>>,
}

impl SuspendGuard {
    /// Resumes at once instead of after the settle time, for when no key was injected.
    pub fn resume_now(mut self) {
        if let Some(shared) = self.shared.take() {
            shared.resume();
        }
    }
}

impl Drop for SuspendGuard {
    fn drop(&mut self) {
        let Some(shared) = self.shared.take() else {
            return;
        };
        let delayed = Arc::clone(&shared);
        let spawned = thread::Builder::new()
            .name("hotkey-resume".to_owned())
            .spawn(move || {
                thread::sleep(RESUME_SETTLE);
                delayed.resume();
            });
        if spawned.is_err() {
            shared.resume();
        }
    }
}

fn open_listener(blocked: &BlockingHotkeys) -> Result<(KeyboardListener, HotkeyBackend), String> {
    match KeyboardListener::new_with_blocking(Arc::clone(blocked)) {
        Ok(listener) => Ok((listener, HotkeyBackend::Blocking)),
        // Reading keys needs less access than swallowing them.
        #[cfg(target_os = "linux")]
        Err(blocking_err) => match KeyboardListener::new() {
            Ok(listener) => {
                log::warn!("hotkeys will also reach the focused application: {blocking_err}");
                Ok((listener, HotkeyBackend::PassThrough))
            }
            Err(err) => Err(err.to_string()),
        },
        #[cfg(not(target_os = "linux"))]
        Err(err) => Err(err.to_string()),
    }
}

fn deliver_events(listener: &KeyboardListener, shared: &Shared) {
    loop {
        let event = match listener.recv() {
            Ok(event) => event,
            Err(err) => {
                // `retry_backend` holds the backend lock until it has stored the mode, so this
                // cannot be overwritten by a start that is still finishing.
                log::error!("the keyboard listener stopped: {err}");
                shared.set_backend(HotkeyBackend::Unavailable(err.to_string()));
                return;
            }
        };
        if shared.stopped.load(Ordering::Acquire) {
            return;
        }
        let mut registry = lock(&shared.registry);
        for action in registry.process(&event) {
            shared.emit(action);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hotkey(raw: &str) -> Hotkey {
        parse_hotkey(raw).expect("valid hotkey")
    }

    fn registry(bindings: &[(&str, &str)]) -> Registry {
        let mut registry = Registry::default();
        for (id, raw) in bindings {
            registry.bind(id, hotkey(raw)).expect("bind");
        }
        registry
    }

    fn key(modifiers: Modifiers, key: Key, is_key_down: bool) -> KeyEvent {
        KeyEvent {
            modifiers,
            key: Some(key),
            is_key_down,
            changed_modifier: None,
        }
    }

    fn modifier(modifiers: Modifiers, changed: Modifiers, is_key_down: bool) -> KeyEvent {
        KeyEvent {
            modifiers,
            key: None,
            is_key_down,
            changed_modifier: Some(changed),
        }
    }

    fn action(binding_id: &str, pressed: bool) -> HotkeyActionEvent {
        HotkeyActionEvent {
            binding_id: binding_id.to_owned(),
            pressed,
        }
    }

    #[test]
    fn spellings_normalize_to_one() {
        let expected = normalize_hotkey("ctrl+space").expect("valid");
        for raw in ["Ctrl+Space", " control + SPACE ", "CTRL+space"] {
            assert_eq!(normalize_hotkey(raw).expect("valid"), expected, "{raw}");
        }
        assert_eq!(expected, "ctrl+space");
        assert_eq!(normalize_hotkey(&expected).expect("valid"), expected);
        assert_eq!(
            normalize_hotkey("shift+ctrl+k").expect("valid"),
            "ctrl+shift+k"
        );
    }

    #[test]
    fn unusable_shortcuts_are_rejected() {
        assert!(matches!(normalize_hotkey("  "), Err(HotkeyError::Empty)));
        assert!(matches!(
            normalize_hotkey("ctrl+a+b"),
            Err(HotkeyError::Invalid { .. })
        ));
        assert!(matches!(
            normalize_hotkey("ctrl+nosuchkey"),
            Err(HotkeyError::Invalid { .. })
        ));
        assert_eq!(
            normalize_hotkey("fn+f5").is_ok(),
            cfg!(target_os = "macos")
        );
    }

    #[test]
    fn a_press_fires_once_and_a_release_ends_it() {
        let mut registry = registry(&[("transcribe", "ctrl+space"), ("cancel", "escape")]);
        let down = key(Modifiers::CTRL_LEFT, Key::Space, true);

        assert_eq!(registry.process(&down), [action("transcribe", true)]);
        assert!(registry.process(&down).is_empty(), "auto-repeat");
        assert_eq!(
            registry.process(&key(Modifiers::CTRL_LEFT, Key::Space, false)),
            [action("transcribe", false)]
        );
        assert_eq!(
            registry.process(&key(Modifiers::empty(), Key::Escape, true)),
            [action("cancel", true)]
        );
    }

    #[test]
    fn letting_go_of_the_modifier_first_also_releases() {
        let mut registry = registry(&[("push_to_talk", "ctrl+space")]);
        registry.process(&key(Modifiers::CTRL_LEFT, Key::Space, true));
        assert_eq!(
            registry.process(&modifier(Modifiers::empty(), Modifiers::CTRL_LEFT, false)),
            [action("push_to_talk", false)]
        );
    }

    #[test]
    fn a_modifier_only_hotkey_survives_an_unrelated_modifier() {
        let mut registry = registry(&[("push_to_talk", "alt")]);
        let alt = Modifiers::OPT_LEFT;
        let both = alt | Modifiers::SHIFT_LEFT;

        assert_eq!(
            registry.process(&modifier(alt, alt, true)),
            [action("push_to_talk", true)]
        );
        assert!(
            registry
                .process(&modifier(both, Modifiers::SHIFT_LEFT, true))
                .is_empty()
        );
        assert!(
            registry
                .process(&modifier(alt, Modifiers::SHIFT_LEFT, false))
                .is_empty()
        );
        assert_eq!(
            registry.process(&modifier(Modifiers::empty(), alt, false)),
            [action("push_to_talk", false)]
        );
    }

    #[test]
    fn one_hotkey_cannot_serve_two_bindings() {
        let mut registry = registry(&[("transcribe", "ctrl+space")]);
        let err = registry
            .bind("live_mode", hotkey("Control+Space"))
            .expect_err("duplicate");
        assert!(
            matches!(err, HotkeyError::InUse { ref binding_id, .. } if binding_id == "transcribe")
        );
        assert!(
            registry.bind("transcribe", hotkey("ctrl+space")).is_ok(),
            "binding the same hotkey again is not a conflict"
        );
    }

    #[test]
    fn rebinding_a_held_hotkey_releases_it() {
        let mut registry = registry(&[("push_to_talk", "f8")]);
        registry.process(&key(Modifiers::empty(), Key::F8, true));
        assert_eq!(
            registry.bind("push_to_talk", hotkey("f9")).expect("bind"),
            Some(action("push_to_talk", false))
        );
        assert!(
            registry
                .process(&key(Modifiers::empty(), Key::F8, false))
                .is_empty()
        );
    }

    #[test]
    fn suspension_ignores_presses_but_not_releases() {
        let mut registry = registry(&[("push_to_talk", "f8"), ("transcribe", "alt")]);
        let alt = Modifiers::OPT_LEFT;
        registry.process(&key(Modifiers::empty(), Key::F8, true));

        registry.suspend();
        assert!(registry.blocked().is_empty(), "keys reach the application");
        assert!(registry.process(&modifier(alt, alt, true)).is_empty());
        assert!(
            registry
                .process(&modifier(Modifiers::empty(), alt, false))
                .is_empty()
        );
        assert_eq!(
            registry.process(&key(Modifiers::empty(), Key::F8, false)),
            [action("push_to_talk", false)]
        );

        registry.resume();
        assert_eq!(registry.blocked().len(), 2);
        assert_eq!(
            registry.process(&modifier(alt, alt, true)),
            [action("transcribe", true)]
        );
    }

    #[test]
    fn a_key_held_across_the_resume_does_not_fire() {
        let mut registry = registry(&[("transcribe", "f8")]);
        let down = key(Modifiers::empty(), Key::F8, true);
        registry.suspend();
        registry.process(&down);
        registry.resume();

        assert!(registry.process(&down).is_empty(), "auto-repeat");
        registry.process(&key(Modifiers::empty(), Key::F8, false));
        assert_eq!(registry.process(&down), [action("transcribe", true)]);
    }

    #[test]
    fn the_service_keeps_the_old_binding_when_the_new_one_is_invalid() {
        let service = HotkeyService::without_backend();
        assert_eq!(
            service.register(binding::TRANSCRIBE, "Ctrl+Space").ok(),
            Some("ctrl+space".to_owned())
        );
        assert!(service.register(binding::TRANSCRIBE, "ctrl+a+b").is_err());
        assert_eq!(
            service.bindings(),
            [("transcribe".to_owned(), "ctrl+space".to_owned())]
        );
        assert_eq!(lock(&service.shared.blocked).len(), 1);

        assert!(matches!(service.update(binding::TRANSCRIBE, ""), Ok(None)));
        assert!(service.bindings().is_empty());
        assert!(lock(&service.shared.blocked).is_empty());
    }

    #[test]
    fn nested_guards_resume_when_the_last_one_ends() {
        let service = HotkeyService::without_backend();
        service.register(binding::CANCEL, "escape").expect("bind");
        let blocked = || lock(&service.shared.blocked).len();

        let outer = service.suspend_temporarily();
        let inner = service.suspend_temporarily();
        inner.resume_now();
        assert_eq!(blocked(), 0);
        outer.resume_now();
        assert_eq!(blocked(), 1);
    }

    #[test]
    fn external_triggers_share_the_event_queue() {
        let service = HotkeyService::without_backend();
        let events = service.events();
        service.trigger_external(binding::TRANSCRIBE, true);
        assert_eq!(events.try_recv().ok(), Some(action("transcribe", true)));
        drop(service);
        assert!(events.is_closed());
    }
}
