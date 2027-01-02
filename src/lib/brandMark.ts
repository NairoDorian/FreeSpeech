/**
 * The application's **Resonant Acoustic Frame** mark, as geometry.
 *
 * Mirrors `crates/fs-ui/src/brand.rs` and `xtask/src/icons.rs` so the GPUI app,
 * system tray, Windows ICO, and legacy webview share one unmistakable brand mark:
 * four architectural corner aperture brackets enclosing resonant vertical acoustic
 * frequency bars (5 bars at >= 24 px, optically simplified to 3 bold bars below
 * 24 px).
 */

/** The coordinate space every constant below is expressed in. */
export const GRID = 96;

/** Sizes at or above this use the mark exactly as drawn. */
export const OPTICAL_MIN_SIZE = 48;

/** Below this the 5-bar harmonic crest simplifies to 3 bold high-contrast bars. */
export const SLASH_MIN_SIZE = 24;

/**
 * Stroke widths are in grid units; scales up slightly at small render sizes so
 * aperture lines and acoustic bars stay crisp down to 16 px.
 */
export function strokeScaleFor(size: number): number {
  if (size >= OPTICAL_MIN_SIZE) return 1;
  if (size >= 32) return 1.12;
  if (size >= SLASH_MIN_SIZE) return 1.28;
  return 1.45;
}

/** Whether a rendering at `size` pixels uses the full 5-bar crest. */
export function slashFor(size: number): boolean {
  return size >= SLASH_MIN_SIZE;
}

/** Outer architectural corner-aperture frame path (4 L-shaped registration brackets). */
export const BADGE_PATH =
  "M 10 30 V 10 H 30 M 66 10 H 86 V 30 M 86 66 V 86 H 66 M 30 86 H 10 V 66";

/** Five-bar resonant acoustic crest for sizes >= 24 px. */
export const ZERO_PATH =
  "M 24 38 V 58 M 36 28 V 68 M 48 19 V 77 M 60 30 V 66 M 72 39 V 57";

/** Simplified three-bar high-contrast crest for tiny (< 24 px) renderings. */
export const SLASH_PATH = "M 30 33 V 63 M 48 20 V 76 M 66 33 V 63";

/** One stroked stroke of the mark. */
export interface BrandStroke {
  /** Stable id — also the `<For>` key. */
  id: "badge" | "zero" | "slash";
  d: string;
  /** Stroke width in grid units, before {@link strokeScaleFor}. */
  width: number;
}

/**
 * Every stroke of the mark, in draw order, for a rendering at `size` pixels.
 */
export function brandStrokes(size: number): BrandStroke[] {
  const scale = strokeScaleFor(size);
  if (slashFor(size)) {
    return [
      { id: "badge", d: BADGE_PATH, width: 6.5 * scale },
      { id: "zero", d: ZERO_PATH, width: 6.5 * scale },
    ];
  }
  return [
    { id: "badge", d: BADGE_PATH, width: 7.5 * scale },
    { id: "slash", d: SLASH_PATH, width: 8.5 * scale },
  ];
}
