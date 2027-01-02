//! Design tokens: one compact, sharp, obsidian-first palette and the kit theme derived from it.
//!
//! [`ThemeTokens`] is `Copy`, so a canvas paint closure captures it without allocating. Views read
//! tokens and never spell a colour by hand; [`apply_theme`] pushes the same values into the kit's
//! own [`Theme`] so stock components match.

use std::borrow::Cow;

use fs_settings::{
    CornerStyle, InterfaceSettings, Settings, Theme as ThemeChoice, TypographySettings,
    is_hex_color,
};
use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::{App, Hsla, Rems, Rgba, SharedString, px, rems, rgb, transparent_black};

/// Micro-chamfer corner radius, logical pixels.
pub const CHAMFER: f32 = 1.0;

/// Official embedded Libron family name.
pub const LIBRON_FAMILY: &str = "Libron";

/// Guaranteed monospaced fallback family when `typography.mono` is `"inherit"`.
#[cfg(target_os = "windows")]
pub const DEFAULT_MONO_FAMILY: &str = "Consolas";
#[cfg(target_os = "macos")]
pub const DEFAULT_MONO_FAMILY: &str = "Menlo";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub const DEFAULT_MONO_FAMILY: &str = "DejaVu Sans Mono";

/// Opacity for unavailable or disabled controls (matches Noodle's `UNAVAILABLE_OPACITY`).
pub const UNAVAILABLE_OPACITY: f32 = 0.45;

/// Semantic type ramp sizes in logical pixels at 1.0x UI scale (Noodle parity).
pub const TYPE_PAGE: f32 = 18.0;
pub const TYPE_CARD: f32 = 13.0;
pub const TYPE_BODY: f32 = 13.0;
pub const TYPE_LABEL: f32 = 11.0;
pub const TYPE_MICRO: f32 = 10.0;

const LIBRON_REGULAR: &[u8] = include_bytes!("../assets/fonts/libron/Libron-Regular.ttf");
const LIBRON_BOLD: &[u8] = include_bytes!("../assets/fonts/libron/Libron-Bold.ttf");
const LIBRON_ITALIC: &[u8] = include_bytes!("../assets/fonts/libron/Libron-Italic.ttf");
const LIBRON_BOLD_ITALIC: &[u8] = include_bytes!("../assets/fonts/libron/Libron-BoldItalic.ttf");

/// Registers the four embedded official Libron v0.31 TTF faces with this `App`'s text system.
///
/// Called per `App` (after `gpui_kit::init`) so both the desktop binary and headless tests load
/// the bundled fonts cleanly.
pub fn register_fonts(cx: &App) {
    let faces = vec![
        Cow::Borrowed(LIBRON_REGULAR),
        Cow::Borrowed(LIBRON_BOLD),
        Cow::Borrowed(LIBRON_ITALIC),
        Cow::Borrowed(LIBRON_BOLD_ITALIC),
    ];
    if let Err(err) = cx.text_system().add_fonts(faces) {
        log::warn!("failed to register embedded {LIBRON_FAMILY} fonts: {err}");
    }
}

/// Converts a logical pixel size at 1.0x scale into [`Rems`] so `Theme::font_size` scales it.
#[must_use]
pub fn scaled_rems(px_at_1x: f32) -> Rems {
    rems(px_at_1x / 16.0)
}

/// Clamps the persisted UI scale into the supported range (`0.75..=1.6`), defaulting to `1.0`
/// for non-finite values.
#[must_use]
pub fn clamp_ui_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(0.75, 1.6)
    } else {
        1.0
    }
}

/// Compact spacing scale, logical pixels.
pub mod space {
    pub const XS: f32 = 2.0;
    pub const S: f32 = 4.0;
    pub const M: f32 = 6.0;
    pub const L: f32 = 10.0;
    pub const XL: f32 = 14.0;
}

/// Typography scale, logical pixels.
pub mod text_size {
    /// Axis ticks and slot metadata.
    pub const MICRO: f32 = 10.0;
    /// Badges, chips and buttons.
    pub const LABEL: f32 = 11.0;
    /// Body copy.
    pub const BODY: f32 = 12.0;
    /// Card titles.
    pub const TITLE: f32 = 13.0;
    /// Live transcript in the overlay.
    pub const TRANSCRIPT: f32 = 15.0;
    /// Live Canvas default.
    pub const DISPLAY: f32 = 34.0;
}

/// The palette every view paints with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThemeTokens {
    pub is_dark: bool,
    pub ground: Rgba,
    pub raised: Rgba,
    pub panel: Rgba,
    pub hairline: Rgba,
    pub text: Rgba,
    pub dim: Rgba,
    pub accent: Rgba,
    /// Hover and active-row highlight, distinct from selection [`Self::accent`].
    pub highlight: Rgba,
    pub danger: Rgba,
    pub warning: Rgba,
    pub ok: Rgba,
    /// Corner radius in logical pixels: `0.0` (sharp, the default) or [`CHAMFER`].
    pub radius: f32,
}

impl Default for ThemeTokens {
    fn default() -> Self {
        Self::amoled()
    }
}

impl ThemeTokens {
    /// **Obsidian Precision**, the default dark palette: cool slate surfaces, ice ink and an
    /// electric-cyan accent whose hover highlight is a lighter cyan ice.
    #[must_use]
    pub fn amoled() -> Self {
        Self {
            is_dark: true,
            ground: rgb(0x0b_0e_11),
            raised: rgb(0x09_0c_0f),
            panel: rgb(0x10_15_1c),
            hairline: rgb(0x1f_2b_36),
            text: rgb(0xe6_f1_f3),
            dim: rgb(0x8a_9f_ab),
            accent: rgb(0x1f_e0_ff),
            highlight: rgb(0x38_e8_ff),
            danger: rgb(0xff_4d_5e),
            warning: rgb(0xf0_b8_4c),
            ok: rgb(0x2e_e0_8a),
            radius: 0.0,
        }
    }

    /// **Technical Paper**, the light palette: white cards on cool paper, with the accent,
    /// highlight and status colours deepened so they stay readable as text on every surface.
    #[must_use]
    pub fn light() -> Self {
        Self {
            is_dark: false,
            ground: rgb(0xf2_f4_f5),
            raised: rgb(0xe8_ec_ef),
            panel: rgb(0xff_ff_ff),
            hairline: rgb(0xa6_b5_bf),
            text: rgb(0x10_14_18),
            dim: rgb(0x46_58_63),
            accent: rgb(0x00_6b_80),
            highlight: rgb(0x07_58_6b),
            danger: rgb(0xc4_1e_33),
            warning: rgb(0x86_5c_00),
            ok: rgb(0x0e_72_4a),
            radius: 0.0,
        }
    }

    /// Resolves the user's theme, corner style and colour overrides. `system_is_dark` is only
    /// consulted for the "follow the system" theme. Invalid overrides are ignored.
    #[must_use]
    pub fn for_interface(interface: &InterfaceSettings, system_is_dark: bool) -> Self {
        let is_dark = match interface.theme {
            ThemeChoice::Dark => true,
            ThemeChoice::Light => false,
            ThemeChoice::System => system_is_dark,
        };
        let mut tokens = if is_dark {
            Self::amoled()
        } else {
            Self::light()
        };
        tokens.radius = match interface.corner_style {
            CornerStyle::Square => CHAMFER,
            CornerStyle::Sharp => 0.0,
        };
        for (key, slot) in [
            ("ground", &mut tokens.ground),
            ("raised", &mut tokens.raised),
            ("field", &mut tokens.panel),
            ("line", &mut tokens.hairline),
            ("text", &mut tokens.text),
            ("text_dim", &mut tokens.dim),
            ("accent", &mut tokens.accent),
            ("highlight", &mut tokens.highlight),
            ("notice", &mut tokens.warning),
            ("danger", &mut tokens.danger),
        ] {
            if let Some(color) = interface.colors.get(key).and_then(|v| parse_hex_color(v)) {
                *slot = color;
            }
        }
        tokens
    }

    /// Soft 0.28-alpha glow around hovered interactive elements (Noodle `hover_glow`).
    #[must_use]
    pub fn hover_glow(&self) -> Hsla {
        self.highlight.alpha(0.28).into()
    }

    /// Subtle 0.22-alpha tint behind a highlighted/selected row (Noodle `selection_row`).
    #[must_use]
    pub fn selection_row(&self) -> Hsla {
        self.highlight.alpha(0.22).into()
    }

    /// Black or white, whichever reads better on the accent.
    #[must_use]
    pub fn on_accent(&self) -> Rgba {
        readable_on(self.accent)
    }

    /// The trace colour: accent while speech is detected, dim otherwise.
    #[must_use]
    pub fn voice(&self, is_speaking: bool) -> Rgba {
        if is_speaking { self.accent } else { self.dim }
    }
}

/// Font families resolved from the settings (`inherit` follows the interface font).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Typefaces {
    pub ui: SharedString,
    pub menus: SharedString,
    pub overlay: SharedString,
    pub transcript: SharedString,
    pub mono: SharedString,
}

impl Typefaces {
    #[must_use]
    pub fn from_settings(typography: &TypographySettings) -> Self {
        let resolve = |family: &str| {
            let family = if family == "inherit" {
                typography.ui.as_str()
            } else {
                family
            };
            SharedString::from(family.to_owned())
        };
        Self {
            ui: resolve(&typography.ui),
            menus: resolve(&typography.menus),
            overlay: resolve(&typography.overlay),
            transcript: resolve(&typography.transcript),
            mono: if typography.mono == "inherit" {
                SharedString::from(DEFAULT_MONO_FAMILY)
            } else {
                SharedString::from(typography.mono.clone())
            },
        }
    }
}

impl Default for Typefaces {
    fn default() -> Self {
        Self::from_settings(&TypographySettings::default())
    }
}

/// Parses `#rrggbb`.
#[must_use]
pub fn parse_hex_color(value: &str) -> Option<Rgba> {
    if !is_hex_color(value) {
        return None;
    }
    u32::from_str_radix(&value[1..], 16).ok().map(rgb)
}

/// `a` blended towards `b` by `t` (`0.0..=1.0`), fully opaque.
#[must_use]
pub fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    Rgba {
        r: a.r + (b.r - a.r) * t,
        g: a.g + (b.g - a.g) * t,
        b: a.b + (b.b - a.b) * t,
        a: 1.0,
    }
}

/// WCAG contrast ratio of two opaque colours (`1.0..=21.0`).
#[must_use]
pub fn contrast_ratio(a: Rgba, b: Rgba) -> f32 {
    let (la, lb) = (luminance(a), luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

fn luminance(c: Rgba) -> f32 {
    let linear = |v: f32| {
        if v <= 0.040_45 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(c.r) + 0.7152 * linear(c.g) + 0.0722 * linear(c.b)
}

fn readable_on(ground: Rgba) -> Rgba {
    let (black, white) = (rgb(0x00_00_00), rgb(0xff_ff_ff));
    if contrast_ratio(black, ground) >= contrast_ratio(white, ground) {
        black
    } else {
        white
    }
}

/// Applies the user's theme to the kit and returns the tokens the views should use.
///
/// "Follow the system" resolves to dark here; a host that knows the OS appearance calls
/// [`apply_theme_with_appearance`] instead.
pub fn apply_theme(settings: &Settings, cx: &mut App) -> ThemeTokens {
    apply_theme_with_appearance(settings, true, cx)
}

/// [`apply_theme`] with the OS appearance supplied by the host.
pub fn apply_theme_with_appearance(
    settings: &Settings,
    system_is_dark: bool,
    cx: &mut App,
) -> ThemeTokens {
    let tokens = ThemeTokens::for_interface(&settings.interface, system_is_dark);
    let mode = if tokens.is_dark {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };
    // The mode resets the whole palette, so it goes first and the tokens land on top.
    Theme::change(mode, None, cx);
    let faces = Typefaces::from_settings(&settings.typography);
    let has_own_mono = settings.typography.mono != "inherit";
    let ui_scale = clamp_ui_scale(settings.interface.scale);
    Theme::update(cx, |theme| {
        write_kit_theme(theme, &tokens);
        theme.font_family = faces.ui.clone();
        theme.font_size = px(16.0 * ui_scale);
        theme.mono_font_size = px(13.0 * ui_scale);
        if has_own_mono {
            theme.mono_font_family = faces.mono.clone();
        } else if theme.mono_font_family.is_empty() || theme.mono_font_family == faces.ui {
            theme.mono_font_family = SharedString::from(DEFAULT_MONO_FAMILY);
        }
    });
    tokens
}

fn write_kit_theme(theme: &mut Theme, tokens: &ThemeTokens) {
    let hsla = |color: Rgba| -> Hsla { color.into() };
    let ground = hsla(tokens.ground);
    let raised = hsla(tokens.raised);
    let panel = hsla(tokens.panel);
    let hairline = hsla(tokens.hairline);
    let text = hsla(tokens.text);
    let dim = hsla(tokens.dim);
    let accent = hsla(tokens.accent);
    let accent_hover = hsla(mix(tokens.accent, tokens.text, 0.15));
    let accent_active = hsla(mix(tokens.accent, tokens.ground, 0.20));
    let on_accent = hsla(tokens.on_accent());
    let danger = hsla(tokens.danger);
    let danger_hover = hsla(mix(tokens.danger, tokens.text, 0.15));
    let danger_active = hsla(mix(tokens.danger, tokens.ground, 0.20));
    let on_danger = hsla(readable_on(tokens.danger));
    let hover = hsla(mix(tokens.panel, tokens.accent, 0.16));
    let pressed = hsla(mix(tokens.panel, tokens.accent, 0.28));

    theme.radius = px(tokens.radius);
    theme.radius_lg = px(tokens.radius);
    theme.shadow = false;

    let c = &mut theme.colors;
    c.background = ground;
    c.foreground = text;
    c.border = hairline;
    c.input = hairline;
    c.ring = accent;
    c.caret = accent;
    c.window_border = hairline;

    c.accent = hover;
    c.accent_foreground = text;
    c.selection = hsla(tokens.accent.alpha(0.30));
    c.drag_border = accent;
    c.drop_target = tokens.hover_glow();
    c.muted = panel;
    c.muted_foreground = dim;

    c.primary = accent;
    c.primary_hover = accent_hover;
    c.primary_active = accent_active;
    c.primary_foreground = on_accent;
    c.secondary = panel;
    c.secondary_hover = hover;
    c.secondary_active = pressed;
    c.secondary_foreground = text;

    c.button = panel;
    c.button_hover = hover;
    c.button_active = pressed;
    c.button_foreground = text;
    c.button_primary = accent;
    c.button_primary_hover = accent_hover;
    c.button_primary_active = accent_active;
    c.button_primary_foreground = on_accent;
    c.button_secondary = panel;
    c.button_secondary_hover = hover;
    c.button_secondary_active = pressed;
    c.button_secondary_foreground = text;
    c.button_danger = danger;
    c.button_danger_hover = danger_hover;
    c.button_danger_active = danger_active;
    c.button_danger_foreground = on_danger;

    c.danger = danger;
    c.danger_hover = danger_hover;
    c.danger_active = danger_active;
    c.danger_foreground = on_danger;
    c.info = accent;
    c.info_hover = accent_hover;
    c.info_active = accent_active;
    c.info_foreground = on_accent;
    c.link = accent;
    c.link_hover = accent_hover;
    c.link_active = accent_active;

    c.popover = panel;
    c.popover_foreground = text;
    c.group_box = raised;
    c.group_box_foreground = text;
    c.accordion = raised;
    c.skeleton = panel;

    c.list = ground;
    c.list_even = raised;
    c.list_head = panel;
    c.list_hover = hsla(mix(tokens.panel, tokens.highlight, 0.14));
    c.list_active = hsla(mix(tokens.panel, tokens.highlight, 0.22));
    c.list_active_border = accent;
    c.list_highlight_foreground = accent;

    c.sidebar = raised;
    c.sidebar_foreground = text;
    c.sidebar_border = hairline;
    c.sidebar_accent = hover;
    c.sidebar_accent_foreground = text;
    c.sidebar_primary = accent;
    c.sidebar_primary_foreground = on_accent;

    c.table = ground;
    c.table_even = raised;
    c.table_head = panel;
    c.table_head_foreground = dim;
    c.table_foot = panel;
    c.table_foot_foreground = dim;
    c.table_hover = hover;
    c.table_active = hover;
    c.table_active_border = accent;
    c.table_row_border = hairline;

    c.tab = transparent_black();
    c.tab_foreground = dim;
    c.tab_active = panel;
    c.tab_active_foreground = text;
    c.tab_bar = ground;
    c.tab_bar_segmented = raised;

    c.title_bar = raised;
    c.title_bar_border = hairline;
    c.status_bar = raised;
    c.status_bar_border = hairline;

    c.slider_bar = accent;
    c.slider_thumb = text;
    c.progress_bar = accent;
    c.switch = hairline;
    c.switch_thumb = text;
    c.scrollbar = transparent_black();
    c.scrollbar_thumb = hsla(tokens.dim.alpha(0.35));
    c.scrollbar_thumb_hover = hsla(tokens.dim.alpha(0.60));
    c.overlay = hsla(rgb(0x00_00_00).alpha(0.60));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overrides_land_on_their_token_and_bad_ones_are_ignored() {
        let mut interface = InterfaceSettings::default();
        interface
            .colors
            .insert("accent".to_owned(), "#ff8800".to_owned());
        interface
            .colors
            .insert("ground".to_owned(), "black".to_owned());
        let tokens = ThemeTokens::for_interface(&interface, true);
        assert_eq!(tokens.accent, rgb(0xff_88_00));
        assert_eq!(tokens.ground, ThemeTokens::amoled().ground);
    }

    #[test]
    fn corner_style_and_system_theme_are_followed() {
        let interface = InterfaceSettings {
            theme: ThemeChoice::System,
            corner_style: CornerStyle::Sharp,
            ..InterfaceSettings::default()
        };
        let dark = ThemeTokens::for_interface(&interface, true);
        let light = ThemeTokens::for_interface(&interface, false);
        assert!(dark.is_dark && !light.is_dark);
        assert_eq!(dark.radius, 0.0);
        assert_eq!(light.ground, ThemeTokens::light().ground);
    }

    #[test]
    fn both_palettes_keep_text_readable() {
        for tokens in [ThemeTokens::amoled(), ThemeTokens::light()] {
            for color in [
                tokens.text,
                tokens.dim,
                tokens.accent,
                tokens.highlight,
                tokens.danger,
                tokens.warning,
                tokens.ok,
            ] {
                for ground in [tokens.ground, tokens.raised, tokens.panel] {
                    let ratio = contrast_ratio(color, ground);
                    assert!(ratio >= 4.5, "{color:?} on {ground:?} is {ratio}");
                }
            }
            assert!(contrast_ratio(tokens.on_accent(), tokens.accent) >= 4.5);
        }
    }

    #[test]
    fn the_cyan_family_never_drifts_into_violet() {
        for tokens in [ThemeTokens::amoled(), ThemeTokens::light()] {
            for color in [tokens.accent, tokens.highlight] {
                assert!(
                    color.g > color.r && color.b > color.r,
                    "{color:?} is not cyan"
                );
            }
            assert_eq!(tokens.radius, 0.0, "corners are sharp by default");
        }
    }

    #[test]
    fn mix_is_bounded_and_survives_nan() {
        let (a, b) = (rgb(0x00_00_00), rgb(0xff_ff_ff));
        assert_eq!(mix(a, b, 0.0), a);
        assert_eq!(mix(a, b, 7.0), b);
        assert_eq!(mix(a, b, f32::NAN), a);
    }

    #[test]
    fn inherit_follows_the_interface_font() {
        let typography = TypographySettings {
            ui: "Inter".to_owned(),
            mono: "Consolas".to_owned(),
            ..TypographySettings::default()
        };
        let faces = Typefaces::from_settings(&typography);
        assert_eq!(faces.overlay, SharedString::from("Inter"));
        assert_eq!(faces.mono, SharedString::from("Consolas"));
    }

    #[test]
    fn inherit_mono_stays_monospaced() {
        let typography = TypographySettings::default();
        let faces = Typefaces::from_settings(&typography);
        assert_eq!(faces.mono, SharedString::from(DEFAULT_MONO_FAMILY));
        assert_ne!(faces.mono, faces.ui);
    }

    #[test]
    fn noodle_tokens_and_scale_helpers_behave_as_documented() {
        for tokens in [ThemeTokens::amoled(), ThemeTokens::light()] {
            assert_ne!(tokens.highlight, tokens.accent);
            assert!((tokens.hover_glow().a - 0.28).abs() < 1e-4);
            assert!((tokens.selection_row().a - 0.22).abs() < 1e-4);
        }
        assert!((UNAVAILABLE_OPACITY - 0.45).abs() < 1e-4);
        assert_eq!(scaled_rems(16.0), rems(1.0));
        assert_eq!(scaled_rems(12.0), rems(0.75));
        assert_eq!(clamp_ui_scale(0.1), 0.75);
        assert_eq!(clamp_ui_scale(3.0), 1.6);
        assert_eq!(clamp_ui_scale(f32::NAN), 1.0);
        assert!(contrast_ratio(ThemeTokens::light().hairline, ThemeTokens::light().ground) >= 1.8);
    }
}
