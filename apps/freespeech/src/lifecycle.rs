//! Which windows exist, as a state machine with no window calls in it.
//!
//! - [`WindowingState::Headless`]: no window at all, so GPUI draws nothing and
//!   the GPU is idle. The tray, hotkeys and door keep working.
//! - [`WindowingState::Warm`]: the recording overlay exists, hidden or shown,
//!   so the next reveal costs one native call.
//! - [`WindowingState::Active`]: the main window is open.
//!
//! The shell asks what to do, does it, and reports back. An unused overlay goes
//! away through one timer per hide, matched by generation, never through a poll.

use std::time::Duration;

use serde::Serialize;

/// How long a hidden overlay stays warm with nothing else open.
pub const OVERLAY_KEEP_WARM: Duration = Duration::from_secs(5 * 60);

/// The same for `--headless`, which trades a cold reveal for an idle GPU.
pub const OVERLAY_KEEP_WARM_HEADLESS: Duration = Duration::from_secs(2);

/// The windowing state, from the fewest windows to the most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowingState {
    #[default]
    Headless,
    Warm,
    Active,
}

/// The overlay window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverlaySlot {
    #[default]
    Absent,
    Opening,
    Hidden,
    Shown,
}

/// The windows and the rules about when one may go away.
#[derive(Debug, Default)]
pub struct Lifecycle {
    overlay: OverlaySlot,
    main_open: bool,
    pinned: bool,
    idle_generation: u64,
}

impl Lifecycle {
    pub fn state(&self) -> WindowingState {
        if self.main_open {
            WindowingState::Active
        } else if self.overlay == OverlaySlot::Absent {
            WindowingState::Headless
        } else {
            WindowingState::Warm
        }
    }

    pub fn overlay(&self) -> OverlaySlot {
        self.overlay
    }

    pub fn main_open(&self) -> bool {
        self.main_open
    }

    pub fn pinned(&self) -> bool {
        self.pinned
    }

    /// Returns `true` when the shell must open the overlay window now.
    pub fn request_overlay(&mut self) -> bool {
        let absent = self.overlay == OverlaySlot::Absent;
        if absent {
            self.overlay = OverlaySlot::Opening;
        }
        absent
    }

    /// The overlay window exists and is hidden.
    pub fn overlay_opened(&mut self) {
        self.overlay = OverlaySlot::Hidden;
    }

    /// The overlay window is gone, or never opened.
    pub fn overlay_closed(&mut self) {
        self.overlay = OverlaySlot::Absent;
        self.idle_generation += 1;
    }

    /// Any timer armed before this is stale: the overlay was used again.
    pub fn overlay_shown(&mut self) {
        self.overlay = OverlaySlot::Shown;
        self.idle_generation += 1;
    }

    pub fn overlay_hidden(&mut self) {
        if self.overlay == OverlaySlot::Shown {
            self.overlay = OverlaySlot::Hidden;
        }
    }

    pub fn set_main_open(&mut self, open: bool) {
        self.main_open = open;
        self.idle_generation += 1;
    }

    /// A pinned overlay stays on screen between recordings.
    pub fn set_pinned(&mut self, pinned: bool) {
        self.pinned = pinned;
        self.idle_generation += 1;
    }

    fn may_rest(&self) -> bool {
        self.overlay == OverlaySlot::Hidden && !self.pinned && !self.main_open
    }

    /// The generation for a new idle timer, or `None` while the overlay must
    /// stay. Arming again makes the previous timer stale.
    pub fn arm_idle(&mut self) -> Option<u64> {
        if !self.may_rest() {
            return None;
        }
        self.idle_generation += 1;
        Some(self.idle_generation)
    }

    /// Whether the timer armed with `generation` may close the overlay.
    pub fn idle_elapsed(&self, generation: u64) -> bool {
        self.may_rest() && generation == self.idle_generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warm() -> Lifecycle {
        let mut lifecycle = Lifecycle::default();
        assert!(lifecycle.request_overlay());
        lifecycle.overlay_opened();
        lifecycle
    }

    #[test]
    fn starts_headless_and_warms_up_once() {
        let mut lifecycle = Lifecycle::default();
        assert_eq!(lifecycle.state(), WindowingState::Headless);
        assert!(lifecycle.request_overlay());
        assert!(!lifecycle.request_overlay(), "one window, opened once");
        assert_eq!(lifecycle.state(), WindowingState::Warm);
        lifecycle.overlay_opened();
        assert_eq!(lifecycle.overlay(), OverlaySlot::Hidden);
    }

    #[test]
    fn the_main_window_makes_it_active_and_closing_it_returns_to_warm() {
        let mut lifecycle = warm();
        lifecycle.set_main_open(true);
        assert_eq!(lifecycle.state(), WindowingState::Active);
        lifecycle.set_main_open(false);
        assert_eq!(lifecycle.state(), WindowingState::Warm);
    }

    #[test]
    fn an_idle_overlay_rests_to_headless() {
        let mut lifecycle = warm();
        let generation = lifecycle.arm_idle().expect("a hidden overlay may rest");
        assert!(lifecycle.idle_elapsed(generation));
        lifecycle.overlay_closed();
        assert_eq!(lifecycle.state(), WindowingState::Headless);
        assert!(!lifecycle.idle_elapsed(generation), "it is already gone");
    }

    #[test]
    fn using_the_overlay_again_makes_the_timer_stale() {
        let mut lifecycle = warm();
        let first = lifecycle.arm_idle().expect("armed");
        lifecycle.overlay_shown();
        assert_eq!(lifecycle.arm_idle(), None, "a shown overlay never rests");
        lifecycle.overlay_hidden();
        assert!(!lifecycle.idle_elapsed(first));
        let second = lifecycle.arm_idle().expect("armed again");
        assert!(lifecycle.idle_elapsed(second));
    }

    #[test]
    fn a_pinned_overlay_or_an_open_main_window_keeps_it() {
        let mut lifecycle = warm();
        lifecycle.set_pinned(true);
        assert_eq!(lifecycle.arm_idle(), None);
        lifecycle.set_pinned(false);
        let generation = lifecycle.arm_idle().expect("armed");
        lifecycle.set_main_open(true);
        assert!(!lifecycle.idle_elapsed(generation));
        assert_eq!(lifecycle.arm_idle(), None);
    }

    #[test]
    fn a_failed_open_can_be_tried_again() {
        let mut lifecycle = Lifecycle::default();
        assert!(lifecycle.request_overlay());
        lifecycle.overlay_closed();
        assert_eq!(lifecycle.state(), WindowingState::Headless);
        assert!(lifecycle.request_overlay());
    }
}
