//! `cargo xtask icons` — pure-Rust 8×8 supersampled rasterizer for FreeSpeech's
//! **Resonant Acoustic Frame** emblem.
//!
//! Generates every binary icon asset from one analytical geometry definition (zero external
//! image crates or ImageMagick required):
//! - `apps/freespeech/assets/icon.ico` (16, 24, 32, 48, 64, 128, 256 px PNG-in-ICO)
//! - `crates/fs-platform/assets/tray/tray_color_{idle,recording,transcribing}.png` (32×32)
//! - `crates/fs-platform/assets/tray/tray_dark_idle_warning.png` (32×32)
//! - `src-tauri/icons/{32x32,64x64,128x128,128x128@2x,icon,StoreLogo,Square*Logo}.png`
//! - `src-tauri/icons/icon.ico`

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

/// Visual tone for a generated emblem variant.
#[derive(Clone, Copy, Debug)]
enum Variant {
    Idle,
    Recording,
    Transcribing,
    Warning,
}

#[derive(Clone, Copy)]
struct Rgba8([u8; 4]);

impl Rgba8 {
    const fn hex(rgb: u32, a: u8) -> Self {
        Self([
            ((rgb >> 16) & 0xff) as u8,
            ((rgb >> 8) & 0xff) as u8,
            (rgb & 0xff) as u8,
            a,
        ])
    }
}

struct Palette {
    plate: Rgba8,
    plate_inner: Rgba8,
    hairline: Rgba8,
    bracket: Rgba8,
    bar_peak: Rgba8,
    bar_mid: Rgba8,
    bar_outer: Rgba8,
    warning_dot: Option<Rgba8>,
}

fn palette_for(variant: Variant) -> Palette {
    let plate = Rgba8::hex(0x0b0e11, 255);
    let plate_inner = Rgba8::hex(0x10151c, 255);
    match variant {
        Variant::Idle => Palette {
            plate,
            plate_inner,
            hairline: Rgba8::hex(0x1f2b36, 255),
            bracket: Rgba8::hex(0x1fe0ff, 255),
            bar_peak: Rgba8::hex(0x7af0ff, 255),
            bar_mid: Rgba8::hex(0x1fe0ff, 255),
            bar_outer: Rgba8::hex(0x0e94a8, 255),
            warning_dot: None,
        },
        Variant::Recording => Palette {
            plate,
            plate_inner: Rgba8::hex(0x1a0e12, 255),
            hairline: Rgba8::hex(0x521d26, 255),
            bracket: Rgba8::hex(0xff4d5e, 255),
            bar_peak: Rgba8::hex(0xff8e99, 255),
            bar_mid: Rgba8::hex(0xff4d5e, 255),
            bar_outer: Rgba8::hex(0xb82436, 255),
            warning_dot: None,
        },
        Variant::Transcribing => Palette {
            plate,
            plate_inner: Rgba8::hex(0x19150d, 255),
            hairline: Rgba8::hex(0x52401a, 255),
            bracket: Rgba8::hex(0xf0b84c, 255),
            bar_peak: Rgba8::hex(0xffdc8a, 255),
            bar_mid: Rgba8::hex(0xf0b84c, 255),
            bar_outer: Rgba8::hex(0xa87a1e, 255),
            warning_dot: None,
        },
        Variant::Warning => Palette {
            plate,
            plate_inner,
            hairline: Rgba8::hex(0x52401a, 255),
            bracket: Rgba8::hex(0xf0b84c, 255),
            bar_peak: Rgba8::hex(0x7af0ff, 255),
            bar_mid: Rgba8::hex(0x1fe0ff, 255),
            bar_outer: Rgba8::hex(0x0e94a8, 255),
            warning_dot: Some(Rgba8::hex(0xf0b84c, 255)),
        },
    }
}

/// Evaluates the Resonant Acoustic Frame emblem at normalized coordinates `u, v in [0.0, 1.0]`
/// for an output image of `size` pixels.
fn sample(u: f32, v: f32, size: u32, p: &Palette) -> Rgba8 {
    // Outer margin so icons breathe cleanly in OS taskbars and trays.
    let pad = if size <= 32 { 0.04 } else { 0.06 };
    let lo = pad;
    let hi = 1.0 - pad;
    if u < lo || u > hi || v < lo || v > hi {
        return Rgba8([0, 0, 0, 0]);
    }

    // Subtle 45-degree corner chamfer on the outer silhouette (architectural, not pill-rounded).
    let chamfer = 0.055;
    let dx = (u - lo).min(hi - u);
    let dy = (v - lo).min(hi - v);
    if dx + dy < chamfer {
        return Rgba8([0, 0, 0, 0]);
    }

    // Warning badge dot in top-right quadrant for `tray_dark_idle_warning.png`.
    if let Some(warn) = p.warning_dot {
        let wx = u - 0.80;
        let wy = v - 0.20;
        let dist2 = wx * wx + wy * wy;
        if dist2 <= 0.145 * 0.145 {
            if dist2 <= 0.11 * 0.11 {
                return warn;
            }
            return p.plate;
        }
    }

    // Four precision aperture corner brackets (L-shaped oscilloscope marks).
    let bracket_len = if size <= 24 { 0.27 } else { 0.23 };
    let bracket_thick = if size <= 24 { 0.085 } else { 0.055 };
    let in_bracket_h = dy < bracket_thick && dx < bracket_len;
    let in_bracket_v = dx < bracket_thick && dy < bracket_len;
    if in_bracket_h || in_bracket_v {
        return p.bracket;
    }

    // Crisp 1px-equivalent outer architectural hairline connecting the brackets.
    let border_w = (1.5 / size as f32).max(0.014);
    if dx < border_w || dy < border_w {
        return p.hairline;
    }

    // Resonant acoustic frequency bars (5 bars at >= 24px, optically simplified to 3 below 24px).
    let center_y = 0.5;
    let max_half_h = if size <= 24 { 0.29 } else { 0.275 };
    if size >= 24 {
        let bars: [(f32, f32, Rgba8); 5] = [
            (0.245, 0.36, p.bar_outer),
            (0.372, 0.72, p.bar_mid),
            (0.500, 1.00, p.bar_peak),
            (0.628, 0.64, p.bar_mid),
            (0.755, 0.32, p.bar_outer),
        ];
        let half_w = 0.041;
        for (cx, ratio, color) in bars {
            let half_h = max_half_h * ratio;
            if (u - cx).abs() <= half_w && (v - center_y).abs() <= half_h {
                return color;
            }
        }
    } else {
        let bars: [(f32, f32, Rgba8); 3] = [
            (0.30, 0.56, p.bar_mid),
            (0.50, 1.00, p.bar_peak),
            (0.70, 0.56, p.bar_mid),
        ];
        let half_w = 0.068;
        for (cx, ratio, color) in bars {
            let half_h = max_half_h * ratio;
            if (u - cx).abs() <= half_w && (v - center_y).abs() <= half_h {
                return color;
            }
        }
    }

    // Subtle interior recessed plate gradient (obsidian -> deep slate center).
    let dist_center = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
    if dist_center < 0.34 {
        p.plate_inner
    } else {
        p.plate
    }
}

/// Renders an `size x size` RGBA8 bitmap with 8×8 supersampled anti-aliasing (64 samples/px).
fn rasterize(size: u32, variant: Variant) -> Vec<u8> {
    let p = palette_for(variant);
    let ss: u32 = 8;
    let total_samples = (ss * ss) as f32;
    let inv_size = 1.0 / (size as f32);
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        for x in 0..size {
            let mut r_acc = 0.0_f32;
            let mut g_acc = 0.0_f32;
            let mut b_acc = 0.0_f32;
            let mut a_acc = 0.0_f32;

            for sy in 0..ss {
                let v = (y as f32 + (sy as f32 + 0.5) / ss as f32) * inv_size;
                for sx in 0..ss {
                    let u = (x as f32 + (sx as f32 + 0.5) / ss as f32) * inv_size;
                    let c = sample(u, v, size, &p).0;
                    let a = f32::from(c[3]) / 255.0;
                    r_acc += f32::from(c[0]) * a;
                    g_acc += f32::from(c[1]) * a;
                    b_acc += f32::from(c[2]) * a;
                    a_acc += a;
                }
            }

            let alpha = a_acc / total_samples;
            if a_acc > 1e-4 {
                rgba.push((r_acc / a_acc).round().clamp(0.0, 255.0) as u8);
                rgba.push((g_acc / a_acc).round().clamp(0.0, 255.0) as u8);
                rgba.push((b_acc / a_acc).round().clamp(0.0, 255.0) as u8);
                rgba.push((alpha * 255.0).round().clamp(0.0, 255.0) as u8);
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    rgba
}

/* ───────────────────── Pure-Rust PNG & ICO encoders ───────────────────── */

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

/// Wraps raw scanlines in a standards-compliant zlib stream using uncompressed DEFLATE blocks.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    out.push(0x78);
    out.push(0x01);
    let mut offset = 0;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let is_final = offset + len >= raw.len();
        out.push(u8::from(is_final));
        let len16 = len as u16;
        let nlen16 = !len16;
        out.extend_from_slice(&len16.to_le_bytes());
        out.extend_from_slice(&nlen16.to_le_bytes());
        out.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (width * 4) as usize;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // Filter type 0 (None)
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace

    let idat = zlib_stored(&raw);
    let mut png = Vec::with_capacity(64 + idat.len());
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(&mut png, b"IDAT", &idat);
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}

/// Encodes a multi-resolution Windows `.ico` with embedded PNG frames.
fn encode_ico(frames: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let count = frames.len() as u16;
    let header_len = 6 + frames.len() * 16;
    let total_data: usize = frames.iter().map(|(_, png)| png.len()).sum();
    let mut ico = Vec::with_capacity(header_len + total_data);

    // ICONDIR header
    ico.extend_from_slice(&0_u16.to_le_bytes()); // reserved
    ico.extend_from_slice(&1_u16.to_le_bytes()); // type = ICO
    ico.extend_from_slice(&count.to_le_bytes());

    let mut offset = header_len as u32;
    for (size, png) in frames {
        let dim = if *size >= 256 { 0_u8 } else { *size as u8 };
        ico.push(dim); // width
        ico.push(dim); // height
        ico.push(0); // palette
        ico.push(0); // reserved
        ico.extend_from_slice(&1_u16.to_le_bytes()); // color planes
        ico.extend_from_slice(&32_u16.to_le_bytes()); // bits per pixel
        ico.extend_from_slice(&(png.len() as u32).to_le_bytes());
        ico.extend_from_slice(&offset.to_le_bytes());
        offset += png.len() as u32;
    }
    for (_, png) in frames {
        ico.extend_from_slice(png);
    }
    ico
}

fn write_asset(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("cannot create directory {}", parent.display()))?;
    }
    fs::write(path, bytes).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(())
}

/// Regenerates all FreeSpeech window, tray, and legacy Tauri icons.
pub fn run() -> Result<()> {
    let ico_sizes = [16_u32, 24, 32, 48, 64, 128, 256];
    let ico_frames: Vec<(u32, Vec<u8>)> = ico_sizes
        .iter()
        .map(|&s| (s, encode_png(s, s, &rasterize(s, Variant::Idle))))
        .collect();
    let ico_bytes = encode_ico(&ico_frames);

    write_asset(Path::new("apps/freespeech/assets/icon.ico"), &ico_bytes)?;
    write_asset(Path::new("src-tauri/icons/icon.ico"), &ico_bytes)?;

    // System tray icons (32×32 for crisp Windows 100%-200% DPI scaling).
    let tray_specs = [
        (
            "crates/fs-platform/assets/tray/tray_color_idle.png",
            Variant::Idle,
        ),
        (
            "crates/fs-platform/assets/tray/tray_color_recording.png",
            Variant::Recording,
        ),
        (
            "crates/fs-platform/assets/tray/tray_color_transcribing.png",
            Variant::Transcribing,
        ),
        (
            "crates/fs-platform/assets/tray/tray_dark_idle_warning.png",
            Variant::Warning,
        ),
    ];
    for (rel, variant) in tray_specs {
        let png = encode_png(32, 32, &rasterize(32, variant));
        write_asset(Path::new(rel), &png)?;
    }

    // Legacy Tauri PNGs (kept in sync with the new Resonant Acoustic Frame identity).
    let tauri_pngs: [(&str, u32); 15] = [
        ("src-tauri/icons/32x32.png", 32),
        ("src-tauri/icons/64x64.png", 64),
        ("src-tauri/icons/128x128.png", 128),
        ("src-tauri/icons/128x128@2x.png", 256),
        ("src-tauri/icons/icon.png", 512),
        ("src-tauri/icons/StoreLogo.png", 50),
        ("src-tauri/icons/Square30x30Logo.png", 30),
        ("src-tauri/icons/Square44x44Logo.png", 44),
        ("src-tauri/icons/Square71x71Logo.png", 71),
        ("src-tauri/icons/Square89x89Logo.png", 89),
        ("src-tauri/icons/Square107x107Logo.png", 107),
        ("src-tauri/icons/Square142x142Logo.png", 142),
        ("src-tauri/icons/Square150x150Logo.png", 150),
        ("src-tauri/icons/Square284x284Logo.png", 284),
        ("src-tauri/icons/Square310x310Logo.png", 310),
    ];
    for (rel, size) in tauri_pngs {
        let png = encode_png(size, size, &rasterize(size, Variant::Idle));
        write_asset(Path::new(rel), &png)?;
    }

    eprintln!(
        "icons: generated apps/freespeech/assets/icon.ico ({} sizes), 4 tray PNGs, and 15 Tauri PNGs + icon.ico",
        ico_sizes.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_png_and_ico_headers_are_valid() {
        let png16 = encode_png(16, 16, &rasterize(16, Variant::Idle));
        assert_eq!(&png16[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let png32 = encode_png(32, 32, &rasterize(32, Variant::Recording));
        assert_eq!(&png32[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let ico = encode_ico(&[(16, png16), (32, png32)]);
        assert_eq!(&ico[..6], &[0, 0, 1, 0, 2, 0]);
    }
}
