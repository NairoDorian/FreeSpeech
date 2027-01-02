//! Compact-square AMOLED overlay view for the Phase 0 spike.
//!
//! Renders the 48-band meter via GPUI `canvas` + batched `window.paint_quad(fill(...))` (never a
//! large vector path), polls the lock-free [`MeterReader`] from `window.on_next_frame`, and calls
//! `cx.notify()` **only** when `ScopeFrame::seq` advances.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gpui_kit::{
    Bounds, ContentMask, Context, FontWeight, InteractiveElement as _, IntoElement,
    ParentElement as _, Pixels, Render, SharedString, StatefulInteractiveElement as _, Styled as _,
    Window, canvas, div, fill, point, px, rgb, size,
};

use crate::meter::{BAND_COUNT, MeterReader, ScopeFrame};

/// Logical width of the Phase 0 spike overlay pill.
pub const OVERLAY_LOGICAL_W: f32 = 340.0;
/// Logical height of the Phase 0 spike overlay pill.
pub const OVERLAY_LOGICAL_H: f32 = 54.0;

// Noodle compact-square AMOLED tokens paired with FreeSpeech's cyan accent.
pub const COLOR_GROUND: u32 = 0x00_00_00;
pub const COLOR_RAISED: u32 = 0x0b_0b_0c;
pub const COLOR_HAIRLINE: u32 = 0x2c_2c_30;
pub const COLOR_TEXT: u32 = 0xff_ff_ff;
pub const COLOR_TEXT_DIM: u32 = 0x9a_9a_a2;
pub const COLOR_ACCENT: u32 = 0x1f_e0_ff;
pub const COLOR_DANGER: u32 = 0xff_4d_5e;
/// Micro-chamfer corner radius (`1 px`) matching Noodle's square instrument chrome.
pub const CORNER_RADIUS: f32 = 1.0;

/// Phase 0 floating dictation overlay spike view.
pub struct OverlaySpikeView {
    reader: MeterReader,
    active: Arc<AtomicBool>,
    cancel_count: Arc<AtomicUsize>,
    notify_count: Arc<AtomicUsize>,
    uses_direct_composition: bool,
    text_scale_factor: f32,
    poll_armed: bool,
    status_label: SharedString,
}

impl OverlaySpikeView {
    /// Construct the overlay view and arm frame polling if initially active.
    pub fn new(
        reader: MeterReader,
        active: Arc<AtomicBool>,
        cancel_count: Arc<AtomicUsize>,
        notify_count: Arc<AtomicUsize>,
        uses_direct_composition: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut view = Self {
            reader,
            active,
            cancel_count,
            notify_count,
            uses_direct_composition,
            text_scale_factor: 1.0,
            poll_armed: false,
            status_label: "IDLE".into(),
        };
        if view.active.load(Ordering::Relaxed) {
            view.arm_poll(window, cx);
        }
        view
    }

    /// Update whether the host window is composited via DirectComposition (with swapchain alpha).
    pub fn set_uses_direct_composition(&mut self, value: bool, cx: &mut Context<Self>) {
        if self.uses_direct_composition != value {
            self.uses_direct_composition = value;
            cx.notify();
        }
    }

    /// Update the OS accessibility text scale multiplier propagated from `MonitorInfo`.
    pub fn set_text_scale(&mut self, scale: f32, cx: &mut Context<Self>) {
        let clamped = if scale.is_finite() {
            scale.clamp(1.0, 2.25)
        } else {
            1.0
        };
        if (self.text_scale_factor - clamped).abs() > 0.005 {
            self.text_scale_factor = clamped;
            cx.notify();
        }
    }

    /// Toggle active polling so a hidden overlay stops requesting vsync frames.
    pub fn set_active(&mut self, active: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.active.store(active, Ordering::Release);
        if active {
            self.status_label = "LIVE".into();
            self.arm_poll(window, cx);
        } else {
            self.status_label = "IDLE".into();
        }
        cx.notify();
    }

    /// Pull the latest meter frame once; calls `cx.notify()` only if `seq` strictly advanced.
    pub fn poll_once(&mut self, cx: &mut Context<Self>) -> bool {
        if self.reader.refresh() {
            self.notify_count.fetch_add(1, Ordering::Relaxed);
            cx.notify();
            true
        } else {
            false
        }
    }

    /// Frame callback driven by `window.on_next_frame`.
    pub fn poll_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.poll_armed = false;
        let _ = self.poll_once(cx);
        if self.active.load(Ordering::Acquire) {
            self.arm_poll(window, cx);
        }
    }

    fn arm_poll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.poll_armed {
            self.poll_armed = true;
            cx.on_next_frame(window, Self::poll_frame);
        }
    }

    /// Current meter snapshot held by this view.
    #[allow(dead_code)]
    pub fn current_frame(&self) -> &ScopeFrame {
        self.reader.current()
    }

    /// Whether the view is using the opaque non-DirectComposition fallback card.
    #[allow(dead_code)]
    pub fn uses_direct_composition(&self) -> bool {
        self.uses_direct_composition
    }
}

impl Render for OverlaySpikeView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let frame = *self.reader.current();
        let cancel_count = Arc::clone(&self.cancel_count);
        let dcomp = self.uses_direct_composition;
        let s = self.text_scale_factor;

        let card_bg = if dcomp {
            rgb(COLOR_GROUND).alpha(0.94)
        } else {
            // Non-DirectComposition fallback drops swapchain alpha (DXGI_ALPHA_MODE_IGNORE), so
            // render a 0-slack fully opaque card and let DWM round the HWND corners.
            rgb(COLOR_GROUND)
        };
        let card_radius = if dcomp { px(CORNER_RADIUS) } else { px(0.0) };
        let dot_color = if frame.vad_active {
            rgb(COLOR_ACCENT)
        } else {
            rgb(COLOR_TEXT_DIM)
        };
        let status_text = if dcomp {
            self.status_label.clone()
        } else {
            SharedString::from(format!("{}·OPAQUE", self.status_label))
        };

        div()
            .id("spike-overlay-root")
            .w_full()
            .h_full()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(10.0 * s))
            .px(px(10.0 * s))
            .py(px(6.0 * s))
            .bg(card_bg)
            .border_1()
            .border_color(rgb(COLOR_HAIRLINE))
            .rounded(card_radius)
            .text_color(rgb(COLOR_TEXT))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.0 * s))
                    .flex_shrink_0()
                    .child(
                        div()
                            .w(px(7.0 * s))
                            .h(px(7.0 * s))
                            .rounded(px(CORNER_RADIUS))
                            .bg(dot_color),
                    )
                    .child(
                        div()
                            .text_size(px(12.0 * s))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(COLOR_TEXT_DIM))
                            .child(status_text),
                    ),
            )
            .child(
                canvas(
                    |bounds, _, _| bounds,
                    move |bounds: Bounds<Pixels>, _, window: &mut Window, _| {
                        paint_meter_quads(bounds, &frame, window);
                    },
                )
                .flex_1()
                .h(px(30.0 * s)),
            )
            .child(
                div()
                    .id("spike-cancel")
                    .debug_selector(|| "spike-cancel".to_owned())
                    .flex_shrink_0()
                    .px(px(8.0 * s))
                    .py(px(4.0 * s))
                    .bg(rgb(COLOR_RAISED))
                    .border_1()
                    .border_color(rgb(COLOR_HAIRLINE))
                    .rounded(px(CORNER_RADIUS))
                    .cursor_pointer()
                    .hover(|s| {
                        s.border_color(rgb(COLOR_DANGER))
                            .text_color(rgb(COLOR_TEXT))
                    })
                    .text_size(px(12.0 * s))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(COLOR_TEXT_DIM))
                    .on_click(move |_, _, _| {
                        cancel_count.fetch_add(1, Ordering::Relaxed);
                    })
                    .child("Cancel"),
            )
    }
}

/// Paint all 48 meter bars with batched `window.paint_quad(fill(...))` calls.
fn paint_meter_quads(bounds: Bounds<Pixels>, frame: &ScopeFrame, window: &mut Window) {
    let total_w = f32::from(bounds.size.width).max(1.0);
    let total_h = f32::from(bounds.size.height).max(1.0);
    let origin_x = f32::from(bounds.origin.x);
    let origin_y = f32::from(bounds.origin.y);
    let center_y = origin_y + total_h * 0.5;

    let slot_w = total_w / (BAND_COUNT as f32);
    let gap = (slot_w * 0.28).clamp(0.5, 2.0);
    let bar_w = (slot_w - gap).max(1.0);
    let min_h = 2.0f32;

    let active_bar = rgb(COLOR_ACCENT);
    let idle_bar = rgb(COLOR_TEXT_DIM).alpha(0.45);
    let baseline = rgb(COLOR_HAIRLINE);

    window.with_content_mask(Some(ContentMask { bounds }), |window| {
        // Subtle 1px center baseline hairline.
        window.paint_quad(fill(
            Bounds::new(
                point(px(origin_x), px(center_y - 0.5)),
                size(px(total_w), px(1.0)),
            ),
            baseline,
        ));

        // 48 batched vertical bars centered vertically around the baseline.
        for (i, &level) in frame.bands.iter().enumerate() {
            let clamped = if level.is_finite() {
                level.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let bar_h = (clamped * total_h).max(min_h);
            let x = origin_x + (i as f32) * slot_w + gap * 0.5;
            let y = center_y - bar_h * 0.5;
            let color = if frame.vad_active && clamped > 0.08 {
                active_bar
            } else {
                idle_bar
            };
            window.paint_quad(fill(
                Bounds::new(point(px(x), px(y)), size(px(bar_w), px(bar_h))),
                color,
            ));
        }

        // Peak marker tick along the right edge when energy is non-zero.
        if frame.peak.is_finite() && frame.peak > 0.02 {
            let peak_h = (frame.peak.clamp(0.0, 1.0) * total_h).max(2.0);
            window.paint_quad(fill(
                Bounds::new(
                    point(px(origin_x + total_w - 2.0), px(center_y - peak_h * 0.5)),
                    size(px(2.0), px(peak_h)),
                ),
                if frame.vad_active {
                    rgb(COLOR_TEXT)
                } else {
                    idle_bar
                },
            ));
        }
    });
}

#[cfg(all(test, feature = "ui-test"))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use gpui_kit::{Modifiers, TestAppContext, point, px, size};

    use super::*;
    use crate::meter::{BAND_COUNT, ScopeFrame, meter_channel};

    #[gpui_kit::test]
    fn renders_cleanly_in_both_composition_modes(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (_writer, reader) = meter_channel();
        let active = Arc::new(AtomicBool::new(false));
        let cancel_count = Arc::new(AtomicUsize::new(0));
        let notify_count = Arc::new(AtomicUsize::new(0));

        let (view, cx) = cx.add_window_view(|window, cx| {
            OverlaySpikeView::new(reader, active, cancel_count, notify_count, true, window, cx)
        });
        cx.simulate_resize(size(px(OVERLAY_LOGICAL_W), px(OVERLAY_LOGICAL_H)));
        cx.run_until_parked();
        view.read_with(cx, |v, _| assert!(v.uses_direct_composition()));

        // Switch to the opaque non-DirectComposition fallback and re-render.
        view.update(cx, |v, cx| v.set_uses_direct_composition(false, cx));
        cx.run_until_parked();
        view.read_with(cx, |v, _| assert!(!v.uses_direct_composition()));
    }

    #[gpui_kit::test]
    fn notifies_only_when_seq_advances(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (mut writer, reader) = meter_channel();
        let active = Arc::new(AtomicBool::new(false));
        let cancel_count = Arc::new(AtomicUsize::new(0));
        let notify_count = Arc::new(AtomicUsize::new(0));
        let notifies = Arc::clone(&notify_count);

        let (view, cx) = cx.add_window_view(|window, cx| {
            OverlaySpikeView::new(reader, active, cancel_count, notifies, true, window, cx)
        });

        // No frame published -> zero notifies.
        let changed = view.update(cx, |v, cx| v.poll_once(cx));
        assert!(!changed);
        assert_eq!(notify_count.load(Ordering::Relaxed), 0);

        // Publish seq = 1 -> exactly one notify.
        writer.publish(&ScopeFrame {
            bands: [0.5; BAND_COUNT],
            peak: 0.7,
            vad_active: true,
            seq: 1,
        });
        let changed = view.update(cx, |v, cx| v.poll_once(cx));
        assert!(changed);
        assert_eq!(notify_count.load(Ordering::Relaxed), 1);
        cx.run_until_parked();

        // Poll again with no new publish -> still 1.
        let changed = view.update(cx, |v, cx| v.poll_once(cx));
        assert!(!changed);
        assert_eq!(notify_count.load(Ordering::Relaxed), 1);

        // Duplicate seq = 1 -> suppressed.
        writer.publish(&ScopeFrame {
            bands: [0.9; BAND_COUNT],
            peak: 0.9,
            vad_active: false,
            seq: 1,
        });
        let changed = view.update(cx, |v, cx| v.poll_once(cx));
        assert!(!changed);
        assert_eq!(notify_count.load(Ordering::Relaxed), 1);

        // Advance seq = 2 -> notifies becomes 2.
        writer.publish(&ScopeFrame {
            bands: [0.3; BAND_COUNT],
            peak: 0.4,
            vad_active: true,
            seq: 2,
        });
        let changed = view.update(cx, |v, cx| v.poll_once(cx));
        assert!(changed);
        assert_eq!(notify_count.load(Ordering::Relaxed), 2);
        view.read_with(cx, |v, _| assert_eq!(v.current_frame().seq, 2));
    }

    #[gpui_kit::test]
    fn cancel_button_increments_counter(cx: &mut TestAppContext) {
        cx.update(gpui_kit::init);
        let (_writer, reader) = meter_channel();
        let active = Arc::new(AtomicBool::new(false));
        let cancel_count = Arc::new(AtomicUsize::new(0));
        let notify_count = Arc::new(AtomicUsize::new(0));
        let cancels = Arc::clone(&cancel_count);

        let (_view, cx) = cx.add_window_view(|window, cx| {
            OverlaySpikeView::new(reader, active, cancels, notify_count, true, window, cx)
        });
        cx.simulate_resize(size(px(OVERLAY_LOGICAL_W), px(OVERLAY_LOGICAL_H)));
        cx.run_until_parked();

        if let Some(bounds) = cx.debug_bounds("spike-cancel") {
            let center = point(
                bounds.origin.x + bounds.size.width * 0.5,
                bounds.origin.y + bounds.size.height * 0.5,
            );
            cx.simulate_click(center, Modifiers::none());
            assert_eq!(cancel_count.load(Ordering::Relaxed), 1);
        } else if cfg!(debug_assertions) {
            panic!("debug_bounds(\"spike-cancel\") missing in debug build");
        }
    }
}
