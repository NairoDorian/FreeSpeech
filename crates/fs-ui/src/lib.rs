//! The visual foundation: design tokens, the GPU-painted analyser, the recording overlay, the Live
//! FFT page and the Live Canvas.
//!
//! Views read audio through the lock-free triple buffers of `fs-audio` and call the host back
//! through [`ViewAction`]s; nothing here captures sound, runs a model or moves a window. Each view
//! polls once per frame while it is active and repaints only when something it shows has changed.

#![forbid(unsafe_code)]

pub mod brand;
pub mod live_canvas;
pub mod live_fft_view;
pub mod overlay_scope;
pub mod recording_overlay;
pub mod shell;
pub mod stream_reveal;
pub mod theme;
mod transcript_text;
pub mod value_ladder;
mod widgets;

#[cfg(all(test, feature = "ui-test"))]
mod ui_tests;

pub use brand::{BrandState, brand_lockup, brand_mark};
pub use live_canvas::LiveCanvasView;
pub use live_fft_view::{
    FftReader, LiveFftActions, LiveFftView, WaterfallRing, frequency_to_note, share_fft_reader,
};
pub use overlay_scope::{
    OverlayScopeConfig, ScopeMode, ScopeReader, overlay_scope, paint_overlay_scope, poll_scope,
    share_scope_reader,
};
pub use recording_overlay::{
    NoticeCard, OverlayActions, OverlayCard, OverlayOptions, OverlayPhase, RecordingOverlayView,
    RevealOptions, SlotStatus, SttSlot, format_speech_stats,
};
pub use stream_reveal::{StreamReveal, TokenSpan, classify_tokens};
pub use theme::{
    DEFAULT_MONO_FAMILY, LIBRON_FAMILY, TYPE_BODY, TYPE_CARD, TYPE_LABEL, TYPE_MICRO, TYPE_PAGE,
    ThemeTokens, Typefaces, UNAVAILABLE_OPACITY, apply_theme, apply_theme_with_appearance,
    clamp_ui_scale, register_fonts, scaled_rems,
};
pub use value_ladder::{LadderSpec, ValueLadder};
pub use widgets::ViewAction;
