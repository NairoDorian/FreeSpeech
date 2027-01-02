---
name: FreeSpeech
description: Precision real-time speech interface and tactile acoustic terminal
colors:
  dark-background: "#0b0e11"
  dark-raised: "#090c0f"
  dark-panel: "#10151c"
  dark-hairline: "#1f2b36"
  dark-text: "#e6f1f3"
  dark-dim: "#8a9fab"
  dark-accent: "#1fe0ff"
  dark-highlight: "#38e8ff"
  dark-danger: "#ff4d5e"
  dark-warning: "#f0b84c"
  dark-ok: "#2ee08a"
  light-background: "#f2f4f5"
  light-raised: "#e8ecef"
  light-panel: "#ffffff"
  light-hairline: "#a6b5bf"
  light-text: "#101418"
  light-dim: "#465863"
  light-accent: "#006b80"
  light-highlight: "#07586b"
  light-danger: "#c41e33"
  light-warning: "#865c00"
  light-ok: "#0e724a"
  epure-background: "#000000"
typography:
  page:
    fontFamily: "Libron (interface role; user-selectable)"
    fontSize: "18px"
    fontWeight: 600
  title:
    fontFamily: "Libron"
    fontSize: "13px"
    fontWeight: 600
  body:
    fontFamily: "Libron"
    fontSize: "13px"
    fontWeight: 400
  label:
    fontFamily: "Libron"
    fontSize: "11px"
    fontWeight: 600
  micro:
    fontFamily: "Code and numbers role"
    fontSize: "10px"
    fontWeight: 400
rounded:
  default: "0px"
  square-corner-style: "1px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
components:
  button-primary:
    backgroundColor: "{colors.dark-accent}"
    textColor: "black or white, whichever reads better on the accent"
    rounded: "{rounded.default}"
    height: "28px"
  button-default:
    backgroundColor: "{colors.dark-raised}"
    textColor: "{colors.dark-text}"
    rounded: "{rounded.default}"
    height: "28px"
---

# Design System: FreeSpeech

## Overview

### Creative North Star: The Precision Acoustic Terminal

FreeSpeech is an acoustic instrument and real-time transcription engine built with the aesthetic discipline of laboratory equipment and terminal interfaces. It rejects decorative SaaS fluff (bubbly cards, large corner radii, diffuse shadows, gradient text) and commits to:

- **Obsidian and technical paper**: a near-black ground (`#0b0e11`) with cold off-white text, or an off-white paper ground (`#f2f4f5`) with dark ink.
- **One signal colour**: electric cyan (`#1fe0ff`) means live, active or selected. There is **no purple or violet** anywhere.
- **Sharp edges**: zero corner radius by default.
- **Dense and restrained**: 1px hairlines separate layers.
- **Two presences**: a dense configuration shell for tuning, and a full-bleed **Épuré Live Canvas** on pure black (`#000000`) for dictation.

The native desktop shell lives in `crates/fs-ui/` (GPUI). The tokens are `ThemeTokens` in `crates/fs-ui/src/theme.rs`; this document describes them, and the code is the source of truth.

---

## Brand: the Resonant Acoustic Frame

One emblem for the window icon, the tray, the sidebar lockup and the exported assets. Two implementations draw the same design and must change together:

- `crates/fs-ui/src/brand.rs`: `brand_mark` / `brand_lockup`, GPUI vector geometry.
- `xtask/src/icons.rs`: `cargo xtask icons`, the rasteriser behind the `.ico` and PNG files.

**Anatomy:** an obsidian square plate (`#0b0e11`, in both themes), a hairline border, four L-shaped aperture brackets at the corners, and an acoustic crest of vertical bars in an asymmetric harmonic profile.

**Optical simplification:** five bars at 24px and above; three bolder bars below 24px, so small renderings stay sharp.

**Live state tints:**

| State                                        | Tint                                                                                                  |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Idle                                         | electric cyan                                                                                         |
| Recording                                    | signal crimson                                                                                        |
| Transcribing                                 | precision amber                                                                                       |
| Warning (unresolved error or warning notice) | precision amber; the tray's idle-warning icon keeps cyan bars and adds amber brackets and a badge dot |

The sidebar lockup is the emblem, the product name (read from `fs_core::identity`, never typed) and a short state word: `READY`, `REC`, `SYNC` or `WARN`, so the state never rests on colour alone. Collapsed, only the emblem shows.

---

## Colors

Two palettes, chosen by the theme setting (Dark, Light or System). Users may override individual tokens; the values below are the shipped defaults.

| Token       | Obsidian Dark | Technical Paper Light | Role                                   |
| ----------- | ------------- | --------------------- | -------------------------------------- |
| `ground`    | `#0b0e11`     | `#f2f4f5`             | window background                      |
| `raised`    | `#090c0f`     | `#e8ecef`             | sidebar, top bar, resting buttons      |
| `panel`     | `#10151c`     | `#ffffff`             | cards and fields                       |
| `hairline`  | `#1f2b36`     | `#a6b5bf`             | 1px boundaries                         |
| `text`      | `#e6f1f3`     | `#101418`             | primary text                           |
| `dim`       | `#8a9fab`     | `#465863`             | secondary text, resting icons          |
| `accent`    | `#1fe0ff`     | `#006b80`             | live, active, selected, telemetry      |
| `highlight` | `#38e8ff`     | `#07586b`             | hover glow and selection tint          |
| `danger`    | `#ff4d5e`     | `#c41e33`             | recording, faults, destructive actions |
| `warning`   | `#f0b84c`     | `#865c00`             | transcribing, notices, high VRAM       |
| `ok`        | `#2ee08a`     | `#0e724a`             | healthy, ready                         |

The light accent and status colours are deepened so they stay readable as text on `ground`, `raised` and `panel`. Theme tests in `theme.rs` hold both palettes to that.

**Épuré Live Canvas:** ground is `#000000` whatever the theme, and the canvas takes the dark palette: white committed text (`#e6f1f3`) and a cyan tentative tail (`#1fe0ff`).

**Web frontend** (`src/`, the Tauri app): it keeps its own CSS variables in `src/styles/theme.css` (light accent `#0c8fa3`, `--color-background-ui` `#0e94a8`). The table above is the native shell's.

---

## Typography

- **Interface and prose:** bundled Libron v0.31 by default. Menus, overlay, transcript and code/numbers are independent roles that follow the interface font unless overridden (see `docs/TYPOGRAPHY.md`).
- **Telemetry:** latency, VRAM, timings, key caps and other numbers use the code and numbers role.
- **Scale** (logical pixels at 1×, scaled by the UI scale setting): page title 18, card title 13, body 13, label 11, micro 10.
- **Weight:** regular for body, semibold for titles and buttons, bold for the top-bar title and the Live Canvas button.

---

## Layout

### Shell

- **Collapsible sidebar, 220px or 56px.** From top to bottom:
  1. **Brand lockup** and the collapse toggle.
  2. **LIVE CANVAS** button: the one prominent action, with a 1px cyan border, a faint cyan wash and bold uppercase. A dot pulses while Live Mode is running. It opens the full-bleed canvas.
  3. **Eight workspaces** (`Ctrl+1..8`). The active one has a 2px cyan left edge and a faint wash.
  4. **Hardware telemetry strip:** active model, active microphone, and a VRAM readout with a 3px meter (cyan, amber from 85%) when the host reports VRAM.
- Collapsed, every entry becomes an icon with a tooltip; nothing is removed.
- **Top bar, 48px:** the workspace icon and title (no kicker), a "Search commands…" button with its `Ctrl+K` cap, the newest notice when there is one, and the Dictate / Stop button. The search button never clips; the notice is what truncates.
- **Status bar, 24px**, with its popovers.
- **Pages:** one centred column, at most 920px wide.

### Épuré Live Canvas

The sidebar, top bar and status bar are gone. What remains:

- A circular FFT with the waveform inside it, centred on pure black.
- Large committed text with the cyan tentative tail.
- A collapsed **TELEMETRY** drawer at the bottom holding scope mode, scope opacity, type size, Multi-STT slots, Start/Stop, Copy and Clear.
- An **Exit Live Canvas** button with an `Esc` cap, top right. `Esc` leaves.

### Recording overlay

A floating HUD anchored to a screen edge, tightly sized, with the analyser and the recording state.

---

## Elevation & Depth

- **Flat and layered.** No blurred drop shadows.
- **Hairline separation:** every boundary is 1px.
- **Tonal layering:** depth comes from `raised`, `ground` and `panel`.

---

## Shapes

- **Zero radius** by default (`CornerStyle::Sharp`). The optional `Square` corner style softens corners by 1px.
- Status dots, meters and the brand mark are rectangles.

---

## Components

- **Buttons** (28px high, 11px semibold):
  - **Primary:** solid accent fill; black or white text, whichever reads better.
  - **Default:** `raised` fill, hairline border; the border takes the action's tone on hover.
  - **Ghost:** no fill or border until hovered.
  - **Danger:** faint red fill, red border and text.
- **Microphone controls** say what the microphone is doing. The Live FFT page opens nothing on navigation: it shows "Microphone closed" and a **Start listening** button, and leaving the page closes the microphone.
- **Meters:** flat track, solid fill, no rounded caps.
- **Scopes:** circular FFT, waveform trace and bar spectrum, repainted only for a new frame or change.
- **Motion:** it reports state (a live dot, a caret, words settling from cyan into the text colour). Nothing moves for decoration.

---

## Do's and Don'ts

### Do

- **DO** take colours from `ThemeTokens`, never from a literal in a view (the brand plate and the épuré black are the exceptions).
- **DO** set numbers, timings and key caps in the code and numbers font.
- **DO** pair a colour state with a word or an icon.
- **DO** read the product name from `fs_core::identity` (web: `src/lib/appIdentity.ts`).

### Don't

- **DON'T** use purple, violet or a second accent hue.
- **DON'T** add soft shadows, blur, gradients on text or rounded pills.
- **DON'T** clutter the Épuré canvas: a new control goes in the telemetry drawer.
- **DON'T** open the microphone because a page was visited.
