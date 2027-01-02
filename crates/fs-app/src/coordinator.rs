//! The dictation lifecycle as a pure state machine.
//!
//! Every way of starting and stopping a recording (hotkeys, command-line
//! triggers, the door) goes through [`TranscriptionCoordinator`], so "is the
//! key still held, was that a tap or a hold, did a press arrive while the last
//! transcription was still running" is answered in one place.
//!
//! The machine has no thread and no clock of its own. The owner feeds it edges
//! with the instant they were *observed*, runs the [`Effect`] it returns, and
//! calls [`TranscriptionCoordinator::on_deadline`] when
//! [`TranscriptionCoordinator::next_deadline`] passes.

use std::time::{Duration, Instant};

use fs_settings::ActivationMode;
use log::debug;

/// Presses closer together than this are one press.
pub const DEBOUNCE: Duration = Duration::from_millis(30);
/// A key-up is held back this long so a synthesized auto-repeat press can
/// cancel it.
pub const RELEASE_GRACE: Duration = Duration::from_millis(50);

/// What a recording is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TakeKind {
    /// Plain dictation into the focused window.
    Dictate,
    /// Dictation rewritten by the selected post-processing prompt.
    PostProcess,
    /// Several speech models, merged.
    MultiStt,
    /// Dictation filed into the Recall vault instead of the focused window.
    Recall,
}

/// A long-running job that owns the microphone or the engine. Dictation and
/// these jobs exclude each other in both directions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExclusiveOwner {
    FileTranscription,
    LiveMode,
}

/// Why [`TranscriptionCoordinator::try_claim_exclusive`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ClaimError {
    #[error("a dictation is in progress")]
    Dictating,
    #[error("another job is running: {0:?}")]
    Owned(ExclusiveOwner),
}

/// Where the pipeline is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Idle,
    Recording(TakeKind),
    Processing(TakeKind),
}

/// One key edge or external trigger.
#[derive(Clone, Copy, Debug)]
pub struct InputEdge {
    pub kind: TakeKind,
    pub pressed: bool,
    pub mode: ActivationMode,
    /// `Both` mode: a press at least this long is push-to-talk.
    pub hold_threshold: Duration,
    /// Command-line, signal or door triggers. Every one is deliberate, so they
    /// are never debounced: dropping one desynchronizes toggle parity.
    pub external: bool,
}

impl InputEdge {
    /// A hotkey going down.
    #[must_use]
    pub fn press(kind: TakeKind, mode: ActivationMode, hold_threshold: Duration) -> Self {
        Self {
            kind,
            pressed: true,
            mode,
            hold_threshold,
            external: false,
        }
    }

    /// A hotkey coming up.
    #[must_use]
    pub fn release(kind: TakeKind, mode: ActivationMode, hold_threshold: Duration) -> Self {
        Self {
            pressed: false,
            ..Self::press(kind, mode, hold_threshold)
        }
    }

    /// A trigger that is not a physical key. Always a toggle.
    #[must_use]
    pub fn external(kind: TakeKind) -> Self {
        Self {
            external: true,
            ..Self::press(kind, ActivationMode::Toggle, Duration::ZERO)
        }
    }

    fn effective_hold_threshold(&self) -> Duration {
        match self.mode {
            ActivationMode::Both => self.hold_threshold,
            // Every release stops; toggle never defers a release at all.
            ActivationMode::Hold | ActivationMode::Toggle => Duration::ZERO,
        }
    }
}

/// What the owner must do next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Open the microphone. Report the outcome with
    /// [`TranscriptionCoordinator::on_start_result`].
    Start(TakeKind),
    /// Stop capture and run the pipeline, then call
    /// [`TranscriptionCoordinator::on_processing_finished`].
    Stop(TakeKind),
    /// Throw the recording away, or signal the running pipeline to abandon it.
    Cancel(TakeKind),
    /// A press was refused because another job owns the microphone.
    Refused(TakeKind, ExclusiveOwner),
}

#[derive(Clone, Copy)]
struct PendingRelease {
    kind: TakeKind,
    deadline: Instant,
    /// When the key really went up; the hold is measured to this instant.
    released_at: Instant,
    hold_threshold: Duration,
}

/// A press that arrived while the previous take was still being processed.
#[derive(Clone, Copy)]
struct PendingPress {
    kind: TakeKind,
    pressed_at: Instant,
    /// Will start as a locked (toggle or tap) session.
    locked: bool,
}

#[derive(Clone, Copy)]
struct Hold {
    pressed_at: Instant,
    /// The recording outlives the key: the next press stops it.
    locked: bool,
}

/// The state machine. See the module docs.
///
/// All three activation modes run through it. A recording starts on key-down in
/// every mode; what differs is how it ends: `Hold` stops on every release,
/// `Toggle` on the next press, `Both` on release after a long hold and on the
/// next press after a short tap.
pub struct TranscriptionCoordinator {
    stage: Stage,
    hold: Option<Hold>,
    last_press: Option<Instant>,
    pending_release: Option<PendingRelease>,
    pending_press: Option<PendingPress>,
    exclusive: Option<ExclusiveOwner>,
}

impl Default for TranscriptionCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl TranscriptionCoordinator {
    #[must_use]
    pub fn new() -> Self {
        Self {
            stage: Stage::Idle,
            hold: None,
            last_press: None,
            pending_release: None,
            pending_press: None,
            exclusive: None,
        }
    }

    #[must_use]
    pub fn stage(&self) -> Stage {
        self.stage
    }

    #[must_use]
    pub fn exclusive_owner(&self) -> Option<ExclusiveOwner> {
        self.exclusive
    }

    /// Returns `true` when either a dictation or an exclusive job is active.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.stage != Stage::Idle || self.exclusive.is_some()
    }

    /// Whether the current or queued session ignores releases.
    #[must_use]
    pub fn is_locked(&self) -> bool {
        self.hold.is_some_and(|h| h.locked) || self.pending_press.is_some_and(|p| p.locked)
    }

    /// When [`Self::on_deadline`] next has something to do.
    #[must_use]
    pub fn next_deadline(&self) -> Option<Instant> {
        self.pending_release.map(|p| p.deadline)
    }

    /// Claims the microphone and engine for a file job or Live Mode.
    ///
    /// # Errors
    /// While a dictation is recording or processing, or another job owns them.
    pub fn try_claim_exclusive(&mut self, owner: ExclusiveOwner) -> Result<(), ClaimError> {
        if let Some(current) = self.exclusive {
            return Err(ClaimError::Owned(current));
        }
        if self.stage != Stage::Idle {
            return Err(ClaimError::Dictating);
        }
        self.exclusive = Some(owner);
        Ok(())
    }

    /// Releases a claim. A claim held by someone else is left alone.
    pub fn release_exclusive(&mut self, owner: ExclusiveOwner) {
        if self.exclusive == Some(owner) {
            self.exclusive = None;
        }
    }

    /// Feeds one edge observed at `now`.
    pub fn on_input(&mut self, input: InputEdge, now: Instant) -> Option<Effect> {
        // A deadline that passed before this edge is resolved first. At most one
        // of the two can produce an effect.
        let early = self.on_deadline(now);
        let late = self.apply(input, now);
        early.or(late)
    }

    /// Resolves a deferred release whose grace window has elapsed.
    pub fn on_deadline(&mut self, now: Instant) -> Option<Effect> {
        let pending = self.pending_release?;
        if now < pending.deadline {
            return None;
        }
        self.pending_release = None;
        match self.stage {
            Stage::Recording(kind) if kind == pending.kind => {
                self.finish_hold(kind, pending.released_at, pending.hold_threshold)
            }
            Stage::Processing(_) => {
                self.finish_pending_hold(&pending);
                None
            }
            _ => None,
        }
    }

    /// The cancel hotkey or command.
    pub fn cancel(&mut self) -> Option<Effect> {
        self.pending_release = None;
        // The user asked for silence, not for a deferred recording.
        self.pending_press = None;
        match self.stage {
            Stage::Recording(kind) => {
                self.stage = Stage::Idle;
                self.hold = None;
                Some(Effect::Cancel(kind))
            }
            // The pipeline still has to report that it finished.
            Stage::Processing(kind) => Some(Effect::Cancel(kind)),
            Stage::Idle => None,
        }
    }

    /// The pipeline for the stopped take is done.
    pub fn on_processing_finished(&mut self) -> Option<Effect> {
        if !matches!(self.stage, Stage::Processing(_)) {
            return None;
        }
        self.stage = Stage::Idle;
        self.hold = None;
        let pending = self.pending_press.take()?;
        Some(self.begin_recording(pending.kind, pending.pressed_at, pending.locked))
    }

    /// Rolls back the optimistic transition when capture did not start.
    pub fn on_start_result(&mut self, kind: TakeKind, started: bool) {
        if !started && self.stage == Stage::Recording(kind) {
            self.stage = Stage::Idle;
            self.hold = None;
        }
    }

    /// Aborts a `Stage::Processing` state (for example when a take buffered
    /// while a model was loading is cancelled or the model fails to load) and
    /// returns cleanly to `Stage::Idle` without starting a queued press.
    pub fn abort_processing(&mut self) {
        if matches!(self.stage, Stage::Processing(_)) {
            self.stage = Stage::Idle;
            self.hold = None;
            self.pending_release = None;
            self.pending_press = None;
        }
    }

    fn apply(&mut self, input: InputEdge, now: Instant) -> Option<Effect> {
        let pending_release_kind = self.pending_release.map(|p| p.kind);
        let held_kind = match self.stage {
            Stage::Recording(kind) => Some(kind),
            Stage::Processing(_) => self.pending_press.map(|p| p.kind),
            Stage::Idle => None,
        };
        let hold_to_talk = input.mode != ActivationMode::Toggle && !self.is_locked();

        if hold_to_talk {
            if input.pressed && pending_release_kind == Some(input.kind) {
                // Auto-repeat: the key never really came up.
                self.pending_release = None;
                return None;
            }
            if !input.pressed && held_kind == Some(input.kind) && pending_release_kind.is_none() {
                self.pending_release = Some(PendingRelease {
                    kind: input.kind,
                    deadline: now + RELEASE_GRACE,
                    released_at: now,
                    hold_threshold: input.effective_hold_threshold(),
                });
                return None;
            }
        }

        if input.pressed && !input.external {
            if self
                .last_press
                .is_some_and(|t| now.saturating_duration_since(t) < DEBOUNCE)
            {
                debug!("Debounced press for {:?}", input.kind);
                return None;
            }
            self.last_press = Some(now);
        }

        if let Stage::Processing(_) = self.stage {
            self.remember_while_busy(input, now);
            return None;
        }

        if !input.pressed {
            // A release that was not deferred (one is already pending): resolve
            // it now rather than dropping it.
            if hold_to_talk && self.stage == Stage::Recording(input.kind) {
                return self.finish_hold(input.kind, now, input.effective_hold_threshold());
            }
            return None;
        }

        match self.stage {
            Stage::Idle => {
                if let Some(owner) = self.exclusive {
                    return Some(Effect::Refused(input.kind, owner));
                }
                let locked = input.mode == ActivationMode::Toggle;
                Some(self.begin_recording(input.kind, now, locked))
            }
            Stage::Recording(kind) if kind == input.kind => {
                // In toggle mode every press ends the recording, even one begun
                // under a hold mode before the setting changed.
                (self.is_locked() || input.mode == ActivationMode::Toggle)
                    .then(|| self.begin_processing(kind))
            }
            _ => None,
        }
    }

    /// Only one press can be remembered. It alternates remember / forget so
    /// toggle parity survives a busy window.
    fn remember_while_busy(&mut self, input: InputEdge, now: Instant) {
        if !input.pressed {
            return;
        }
        match self.pending_press {
            Some(pending) if pending.kind != input.kind => {}
            Some(pending) => {
                // A repeat of a key already down is ignored; anything else is a
                // second deliberate press and cancels the first.
                if input.mode == ActivationMode::Toggle || pending.locked {
                    self.pending_press = None;
                }
            }
            None => {
                self.pending_press = Some(PendingPress {
                    kind: input.kind,
                    pressed_at: now,
                    locked: input.mode == ActivationMode::Toggle,
                });
            }
        }
    }

    /// A press remembered while busy was released before the pipeline drained:
    /// a completed hold has nothing left to start, a tap starts locked.
    fn finish_pending_hold(&mut self, release: &PendingRelease) {
        let Some(pending) = self.pending_press.as_mut() else {
            return;
        };
        if pending.kind != release.kind {
            return;
        }
        let held = release
            .released_at
            .saturating_duration_since(pending.pressed_at);
        if held < release.hold_threshold {
            pending.locked = true;
        } else {
            self.pending_press = None;
        }
    }

    /// A hold of at least `threshold` stops; anything shorter was a tap.
    fn finish_hold(
        &mut self,
        kind: TakeKind,
        released_at: Instant,
        threshold: Duration,
    ) -> Option<Effect> {
        let held = self.hold.map_or(Duration::MAX, |h| {
            released_at.saturating_duration_since(h.pressed_at)
        });
        if held >= threshold {
            return Some(self.begin_processing(kind));
        }
        if let Some(hold) = &mut self.hold {
            hold.locked = true;
        }
        None
    }

    fn begin_recording(&mut self, kind: TakeKind, pressed_at: Instant, locked: bool) -> Effect {
        self.stage = Stage::Recording(kind);
        self.hold = Some(Hold { pressed_at, locked });
        Effect::Start(kind)
    }

    fn begin_processing(&mut self, kind: TakeKind) -> Effect {
        self.stage = Stage::Processing(kind);
        self.hold = None;
        Effect::Stop(kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIND: TakeKind = TakeKind::Dictate;
    const THRESHOLD: Duration = Duration::from_millis(300);

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn press(mode: ActivationMode) -> InputEdge {
        InputEdge::press(KIND, mode, THRESHOLD)
    }

    fn release(mode: ActivationMode) -> InputEdge {
        InputEdge::release(KIND, mode, THRESHOLD)
    }

    #[test]
    fn hold_mode_stops_when_the_release_grace_elapses() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        assert_eq!(
            c.on_input(press(ActivationMode::Hold), t0),
            Some(Effect::Start(KIND))
        );
        assert_eq!(c.on_input(release(ActivationMode::Hold), t0 + ms(40)), None);
        assert_eq!(c.on_deadline(t0 + ms(60)), None, "still inside the grace");
        assert_eq!(c.on_deadline(t0 + ms(90)), Some(Effect::Stop(KIND)));
        assert_eq!(c.stage(), Stage::Processing(KIND));
    }

    #[test]
    fn auto_repeat_pairs_do_not_stop_a_held_key() {
        let mut c = TranscriptionCoordinator::new();
        let mut clock = Instant::now();
        c.on_input(press(ActivationMode::Both), clock);
        for _ in 0..60 {
            clock += ms(5);
            assert_eq!(c.on_input(release(ActivationMode::Both), clock), None);
            clock += ms(5);
            assert_eq!(c.on_input(press(ActivationMode::Both), clock), None);
            assert_eq!(c.next_deadline(), None);
        }
        assert!(!c.is_locked(), "no tap may be classified mid-burst");
        c.on_input(release(ActivationMode::Both), clock + ms(5));
        assert_eq!(c.on_deadline(clock + ms(100)), Some(Effect::Stop(KIND)));
    }

    #[test]
    fn a_tap_locks_and_the_next_press_stops() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        c.on_input(press(ActivationMode::Both), t0);
        c.on_input(release(ActivationMode::Both), t0 + ms(120));
        assert_eq!(c.on_deadline(t0 + ms(200)), None);
        assert!(c.is_locked());
        assert_eq!(
            c.on_input(press(ActivationMode::Both), t0 + ms(5000)),
            Some(Effect::Stop(KIND))
        );
    }

    #[test]
    fn an_expired_release_is_resolved_before_the_next_edge() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        c.on_input(press(ActivationMode::Both), t0);
        c.on_input(release(ActivationMode::Both), t0 + ms(800));
        // The owner never called `on_deadline`; the next press still sees the stop.
        assert_eq!(
            c.on_input(press(ActivationMode::Both), t0 + ms(2000)),
            Some(Effect::Stop(KIND))
        );
    }

    #[test]
    fn toggle_ignores_releases() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        c.on_input(press(ActivationMode::Toggle), t0);
        assert_eq!(
            c.on_input(release(ActivationMode::Toggle), t0 + ms(100)),
            None
        );
        assert_eq!(c.next_deadline(), None);
        assert_eq!(
            c.on_input(press(ActivationMode::Toggle), t0 + ms(400)),
            Some(Effect::Stop(KIND))
        );
    }

    #[test]
    fn keys_are_debounced_and_external_triggers_are_not() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        c.on_input(press(ActivationMode::Toggle), t0);
        assert_eq!(c.on_input(press(ActivationMode::Toggle), t0 + ms(5)), None);
        assert_eq!(c.stage(), Stage::Recording(KIND));

        let mut c = TranscriptionCoordinator::new();
        c.on_input(InputEdge::external(KIND), t0);
        assert_eq!(
            c.on_input(InputEdge::external(KIND), t0 + ms(5)),
            Some(Effect::Stop(KIND))
        );
    }

    fn into_processing(c: &mut TranscriptionCoordinator, t0: Instant) {
        c.on_input(InputEdge::external(KIND), t0);
        c.on_input(InputEdge::external(KIND), t0 + ms(100));
        assert_eq!(c.stage(), Stage::Processing(KIND));
    }

    #[test]
    fn a_press_while_busy_starts_after_the_drain() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        into_processing(&mut c, t0);
        assert_eq!(c.on_input(InputEdge::external(KIND), t0 + ms(200)), None);
        assert_eq!(c.on_processing_finished(), Some(Effect::Start(KIND)));
    }

    #[test]
    fn two_presses_while_busy_net_to_nothing() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        into_processing(&mut c, t0);
        c.on_input(InputEdge::external(KIND), t0 + ms(200));
        c.on_input(InputEdge::external(KIND), t0 + ms(300));
        assert_eq!(c.on_processing_finished(), None);
        assert_eq!(c.stage(), Stage::Idle);
    }

    #[test]
    fn a_hold_completed_while_busy_starts_nothing() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        into_processing(&mut c, t0);
        c.on_input(press(ActivationMode::Both), t0 + ms(1000));
        c.on_input(release(ActivationMode::Both), t0 + ms(1600));
        c.on_deadline(t0 + ms(1700));
        assert_eq!(c.on_processing_finished(), None);
    }

    #[test]
    fn cancel_stops_recording_and_drops_a_queued_press() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        c.on_input(InputEdge::external(KIND), t0);
        assert_eq!(c.cancel(), Some(Effect::Cancel(KIND)));
        assert_eq!(c.stage(), Stage::Idle);

        into_processing(&mut c, t0 + ms(100));
        c.on_input(InputEdge::external(KIND), t0 + ms(400));
        assert_eq!(c.cancel(), Some(Effect::Cancel(KIND)));
        assert_eq!(c.stage(), Stage::Processing(KIND));
        assert_eq!(c.on_processing_finished(), None);
    }

    #[test]
    fn a_failed_start_rolls_back() {
        let mut c = TranscriptionCoordinator::new();
        c.on_input(InputEdge::external(KIND), Instant::now());
        c.on_start_result(KIND, false);
        assert_eq!(c.stage(), Stage::Idle);
    }

    #[test]
    fn dictation_and_exclusive_jobs_shut_each_other_out() {
        let mut c = TranscriptionCoordinator::new();
        let t0 = Instant::now();
        c.try_claim_exclusive(ExclusiveOwner::LiveMode).unwrap();
        assert_eq!(
            c.on_input(InputEdge::external(KIND), t0),
            Some(Effect::Refused(KIND, ExclusiveOwner::LiveMode))
        );
        assert_eq!(
            c.try_claim_exclusive(ExclusiveOwner::FileTranscription),
            Err(ClaimError::Owned(ExclusiveOwner::LiveMode))
        );
        // Releasing someone else's claim does nothing.
        c.release_exclusive(ExclusiveOwner::FileTranscription);
        assert_eq!(c.exclusive_owner(), Some(ExclusiveOwner::LiveMode));
        c.release_exclusive(ExclusiveOwner::LiveMode);

        c.on_input(InputEdge::external(KIND), t0 + ms(100));
        assert_eq!(
            c.try_claim_exclusive(ExclusiveOwner::FileTranscription),
            Err(ClaimError::Dictating)
        );
    }
}
