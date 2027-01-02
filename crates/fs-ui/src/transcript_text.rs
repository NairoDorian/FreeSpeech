//! A wrapped transcript painted on a canvas: coloured spans, a dotted underline under doubted
//! words, and the newest lines kept in sight.
//!
//! GPUI underlines are solid or wavy, and its text elements do not say where a word landed, so the
//! dots need a layout of our own. Words are shaped once per text, width and size and kept in a
//! [`TranscriptLayout`]; a repaint caused by the scope reuses them. Each word is shaped whole, so
//! a colour seam inside it keeps its ligatures, and a line holding right-to-left words is put in
//! visual order.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use gpui_kit::{
    App, Bounds, ContentMask, Font, IntoElement, Pixels, Rgba, ShapedLine, SharedString, Styled,
    TextAlign, TextRun, Window, canvas, point, px,
};

use crate::overlay_scope::{Area, paint_rect};
use crate::stream_reveal::{floor_boundary, is_unspaced_script};

/// Longest tail that is laid out: a transcript of an hour costs what one of a minute does.
const MAX_LAID_OUT_BYTES: usize = 6_000;
/// The tail's start moves by this much at a time, so the lines do not reflow on every word.
const TAIL_STEP_BYTES: usize = 2_000;

/// A text, its colours and its doubts.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TranscriptContent {
    pub(crate) text: String,
    /// The colour outside every span.
    pub(crate) base: Rgba,
    /// Byte ranges with a colour of their own; a later one wins.
    pub(crate) spans: Vec<(Range<usize>, Rgba)>,
    /// Byte ranges whose words are underlined with dots.
    pub(crate) doubts: Vec<Range<usize>>,
}

impl TranscriptContent {
    pub(crate) fn new(text: String, base: Rgba) -> Self {
        Self {
            text,
            base,
            spans: Vec::new(),
            doubts: Vec::new(),
        }
    }

    /// Lengths and colours that cover `range`, cut where a span begins or ends.
    fn pieces(&self, range: &Range<usize>) -> Vec<(usize, Rgba)> {
        let mut pieces = Vec::with_capacity(1);
        let mut at = range.start;
        while at < range.end {
            let color = self
                .spans
                .iter()
                .rev()
                .find(|(span, _)| span.contains(&at))
                .map_or(self.base, |(_, color)| *color);
            let next = self
                .spans
                .iter()
                .flat_map(|(span, _)| [span.start, span.end])
                .map(|edge| floor_boundary(&self.text, edge))
                .filter(|edge| *edge > at)
                .min()
                .unwrap_or(range.end)
                .min(range.end);
            pieces.push((next - at, color));
            at = next;
        }
        pieces
    }

    fn is_doubted(&self, range: &Range<usize>) -> bool {
        self.doubts
            .iter()
            .any(|doubt| doubt.start < range.end && range.start < doubt.end)
    }
}

/// Size, leading and the colour of the doubt dots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TranscriptStyle {
    pub(crate) size: f32,
    pub(crate) leading: f32,
    pub(crate) doubt: Rgba,
    /// A text shorter than the view stands in its middle instead of at its top.
    pub(crate) is_centred: bool,
}

struct PlacedWord {
    line: ShapedLine,
    x: f32,
    width: f32,
    row: usize,
    is_doubted: bool,
}

/// The shaped words of the last content painted.
#[derive(Default)]
pub(crate) struct TranscriptLayout {
    made_for: Option<(Rc<TranscriptContent>, f32, f32)>,
    words: Vec<PlacedWord>,
    rows: usize,
}

impl TranscriptLayout {
    fn update(&mut self, content: &Rc<TranscriptContent>, width: f32, size: f32, window: &Window) {
        let is_current = self.made_for.as_ref().is_some_and(|(of, w, s)| {
            Rc::ptr_eq(of, content) && (w - width).abs() < 0.5 && (s - size).abs() < 0.01
        });
        if is_current {
            return;
        }
        let font = window.text_style().font();
        let space = f32::from(shape(" ", vec![(1, content.base)], &font, size, window).width());
        let text = content.text.as_str();
        let start = tail_start(text);
        let mut rows = Rows::new(width, is_right_to_left(&text[start..]).unwrap_or(false));
        for unit in units(&text[start..]) {
            for _ in 0..unit.newlines.min(2) {
                rows.end_row();
            }
            let range = start + unit.range.start..start + unit.range.end;
            let is_doubted = content.is_doubted(&range);
            let mut gap = unit.spaces as f32 * space;
            let line = shape(
                &text[range.clone()],
                content.pieces(&range),
                &font,
                size,
                window,
            );
            if f32::from(line.width()) <= width {
                rows.place(line, gap, is_right_to_left(&text[range]), is_doubted);
                continue;
            }
            // Wider than the view: broken between its characters.
            for cluster in clusters(&text[range.clone()]) {
                let part = range.start + cluster.start..range.start + cluster.end;
                let line = shape(
                    &text[part.clone()],
                    content.pieces(&part),
                    &font,
                    size,
                    window,
                );
                rows.place(line, gap, is_right_to_left(&text[part]), is_doubted);
                gap = 0.0;
            }
        }
        (self.words, self.rows) = rows.finish();
        self.made_for = Some((Rc::clone(content), width, size));
    }
}

/// One line of `text`, coloured piece by piece; the pieces cover it.
pub(crate) fn shape(
    text: &str,
    pieces: Vec<(usize, Rgba)>,
    font: &Font,
    size: f32,
    window: &Window,
) -> ShapedLine {
    let runs: Vec<TextRun> = pieces
        .into_iter()
        .map(|(len, color)| TextRun {
            len,
            font: font.clone(),
            color: color.into(),
            background_color: None,
            underline: None,
            strikethrough: None,
        })
        .collect();
    window
        .text_system()
        .shape_line(SharedString::from(text.to_owned()), px(size), &runs, None)
}

/// Words going onto lines of a fixed width.
struct Rows {
    width: f32,
    is_rtl: bool,
    x: f32,
    row: usize,
    row_start: usize,
    words: Vec<PlacedWord>,
    gaps: Vec<f32>,
    directions: Vec<Option<bool>>,
}

impl Rows {
    fn new(width: f32, is_rtl: bool) -> Self {
        Self {
            width,
            is_rtl,
            x: 0.0,
            row: 0,
            row_start: 0,
            words: Vec::new(),
            gaps: Vec::new(),
            directions: Vec::new(),
        }
    }

    fn place(&mut self, line: ShapedLine, gap: f32, direction: Option<bool>, is_doubted: bool) {
        let width = f32::from(line.width());
        let mut gap = gap;
        if self.words.len() > self.row_start && self.x + gap + width > self.width {
            self.end_row();
        }
        if self.words.len() == self.row_start {
            gap = 0.0;
        }
        self.words.push(PlacedWord {
            line,
            x: self.x + gap,
            width,
            row: self.row,
            is_doubted,
        });
        self.gaps.push(gap);
        self.directions.push(direction);
        self.x += gap + width;
    }

    fn end_row(&mut self) {
        self.put_row_in_visual_order();
        self.x = 0.0;
        self.row += 1;
        self.row_start = self.words.len();
    }

    fn put_row_in_visual_order(&mut self) {
        let directions = &self.directions[self.row_start..];
        if !self.is_rtl && !directions.contains(&Some(true)) {
            return;
        }
        let mut x = if self.is_rtl {
            (self.width - self.x).max(0.0)
        } else {
            0.0
        };
        let mut previous: Option<usize> = None;
        for index in visual_order(directions, self.is_rtl) {
            if let Some(previous) = previous {
                x += self.gaps[self.row_start + index.max(previous)];
            }
            let word = &mut self.words[self.row_start + index];
            word.x = x;
            x += word.width;
            previous = Some(index);
        }
    }

    fn finish(mut self) -> (Vec<PlacedWord>, usize) {
        self.put_row_in_visual_order();
        let rows = if self.words.is_empty() {
            0
        } else {
            self.row + 1
        };
        (self.words, rows)
    }
}

/* ───────────────────────── Pure text rules ───────────────────────── */

/// What is shaped and placed as one: a word, or one character of an unspaced script, with the
/// space and the line breaks in front of it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Unit {
    range: Range<usize>,
    spaces: usize,
    newlines: usize,
}

fn units(text: &str) -> Vec<Unit> {
    let mut units: Vec<Unit> = Vec::new();
    let (mut spaces, mut newlines) = (0, 0);
    // Whether the last unit may still grow, and whether it ends in an unspaced script.
    let (mut is_open, mut ends_unspaced) = (false, false);
    for (at, c) in text.char_indices() {
        if c.is_whitespace() {
            is_open = false;
            if c == '\n' {
                newlines += 1;
                spaces = 0;
            } else {
                spaces += 1;
            }
            continue;
        }
        let is_unspaced = is_unspaced_script(c);
        // A mark or a full stop never begins a line of its own.
        let may_break = (is_unspaced || ends_unspaced) && !stays_with_previous(c);
        let end = at + c.len_utf8();
        match units.last_mut() {
            Some(unit) if is_open && !may_break => unit.range.end = end,
            _ => {
                units.push(Unit {
                    range: at..end,
                    spaces,
                    newlines,
                });
                (spaces, newlines) = (0, 0);
            }
        }
        is_open = true;
        ends_unspaced = is_unspaced || (ends_unspaced && stays_with_previous(c));
    }
    units
}

/// Combining marks, joiners and closing CJK punctuation.
fn stays_with_previous(c: char) -> bool {
    matches!(u32::from(c),
        0x0300..=0x036f
        | 0x0591..=0x05c7
        | 0x0610..=0x061a
        | 0x064b..=0x065f
        | 0x093a..=0x094f
        | 0x0e31
        | 0x0e34..=0x0e3a
        | 0x0e47..=0x0e4e
        | 0x1ab0..=0x1aff
        | 0x200d
        | 0x20d0..=0x20ff
        | 0x3001..=0x3002
        | 0x3009..=0x3011
        | 0x3099..=0x309a
        | 0x30fc
        | 0xfe00..=0xfe0f
        | 0xff01
        | 0xff09
        | 0xff0c
        | 0xff0e
        | 0xff1a..=0xff1f
        | 0x1_f3fb..=0x1_f3ff)
}

/// `word` cut between its characters, marks kept on what they modify.
fn clusters(word: &str) -> Vec<Range<usize>> {
    let mut clusters: Vec<Range<usize>> = Vec::new();
    let mut is_joined = false;
    for (at, c) in word.char_indices() {
        let end = at + c.len_utf8();
        match clusters.last_mut() {
            Some(last) if is_joined || stays_with_previous(c) => last.end = end,
            _ => clusters.push(at..end),
        }
        is_joined = c == '\u{200d}';
    }
    clusters
}

/// The direction of the first letter that has one.
fn is_right_to_left(text: &str) -> Option<bool> {
    text.chars().find_map(|c| match u32::from(c) {
        0x0590..=0x08ff | 0xfb1d..=0xfdff | 0xfe70..=0xfefc => Some(true),
        _ if c.is_alphabetic() => Some(false),
        _ => None,
    })
}

/// The order, from the left, in which the words of one line stand. Words against the line's own
/// direction keep their order within each stretch; one without a direction (a number, a dash)
/// follows the word before it.
fn visual_order(directions: &[Option<bool>], is_rtl: bool) -> Vec<usize> {
    let mut stretches: Vec<(bool, Vec<usize>)> = Vec::new();
    let mut current = is_rtl;
    for (index, direction) in directions.iter().enumerate() {
        current = direction.unwrap_or(current);
        match stretches.last_mut() {
            Some((of, stretch)) if *of == current => stretch.push(index),
            _ => stretches.push((current, vec![index])),
        }
    }
    if is_rtl {
        stretches.reverse();
    }
    stretches
        .into_iter()
        .flat_map(|(is_rtl, mut stretch)| {
            if is_rtl {
                stretch.reverse();
            }
            stretch
        })
        .collect()
}

/// Where the part of `text` that is laid out begins: a word's start.
fn tail_start(text: &str) -> usize {
    let Some(over) = text.len().checked_sub(MAX_LAID_OUT_BYTES) else {
        return 0;
    };
    let wanted = over.div_ceil(TAIL_STEP_BYTES) * TAIL_STEP_BYTES;
    let from = floor_boundary(text, wanted);
    text[from..]
        .find(char::is_whitespace)
        .map_or(from, |space| from + space)
}

/* ───────────────────────── Painting ───────────────────────── */

/// The canvas that paints `content`. Size it with the usual style methods; the font is the one the
/// element inherits.
pub(crate) fn transcript_canvas(
    content: Rc<TranscriptContent>,
    layout: Rc<RefCell<TranscriptLayout>>,
    style: TranscriptStyle,
) -> impl IntoElement + Styled {
    canvas(
        |_, _: &mut Window, _: &mut App| {},
        move |bounds: Bounds<Pixels>, (), window: &mut Window, cx: &mut App| {
            let area = Area::of(bounds);
            if !area.is_visible() {
                return;
            }
            let mut layout = layout.borrow_mut();
            layout.update(&content, area.w, style.size, window);
            paint_transcript(bounds, &layout, style, window, cx);
        },
    )
}

fn paint_transcript(
    bounds: Bounds<Pixels>,
    layout: &TranscriptLayout,
    style: TranscriptStyle,
    window: &mut Window,
    cx: &mut App,
) {
    let area = Area::of(bounds);
    let height = layout.rows as f32 * style.leading;
    let top = if height > area.h {
        // The newest line stays at the bottom.
        area.bottom() - height
    } else if style.is_centred {
        area.y + (area.h - height) * 0.5
    } else {
        area.y
    };
    let dot = (style.size / 12.0).max(1.0);
    window.with_content_mask(Some(ContentMask { bounds }), |window| {
        for word in &layout.words {
            let y = top + word.row as f32 * style.leading;
            if y + style.leading < area.y || y > area.bottom() {
                continue;
            }
            let x = area.x + word.x;
            let painted = word.line.paint(
                point(px(x), px(y)),
                px(style.leading),
                TextAlign::Left,
                None,
                window,
                cx,
            );
            if let Err(error) = painted {
                log::debug!("a word of the transcript was not painted: {error}");
            }
            if word.is_doubted {
                let y = y + (style.leading + style.size) * 0.5 + dot;
                let dots = (word.width / (dot * 3.0)).ceil().max(1.0) as usize;
                for index in 0..dots {
                    let x = x + index as f32 * dot * 3.0;
                    paint_rect(
                        window,
                        Area {
                            x,
                            y,
                            w: dot,
                            h: dot,
                        },
                        style.doubt,
                    );
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use gpui_kit::rgb;

    use super::*;

    fn words(text: &str) -> Vec<&str> {
        units(text)
            .into_iter()
            .map(|unit| &text[unit.range])
            .collect()
    }

    #[test]
    fn words_keep_the_space_and_the_breaks_in_front_of_them() {
        let text = "one  two\n\nthree";
        assert_eq!(words(text), ["one", "two", "three"]);
        let units = units(text);
        assert_eq!((units[1].spaces, units[1].newlines), (2, 0));
        assert_eq!((units[2].spaces, units[2].newlines), (0, 2));
        assert!(words(" \n ").is_empty());
    }

    #[test]
    fn unspaced_scripts_break_anywhere_but_before_their_punctuation() {
        assert_eq!(words("今天，ok天"), ["今", "天，", "ok", "天"]);
    }

    #[test]
    fn clusters_keep_marks_and_joined_emoji_whole() {
        let text = "e\u{301}a👩\u{200d}💻";
        let parts: Vec<&str> = clusters(text)
            .into_iter()
            .map(|range| &text[range])
            .collect();
        assert_eq!(parts, ["e\u{301}", "a", "👩\u{200d}💻"]);
    }

    #[test]
    fn a_seam_inside_a_word_cuts_its_colours_and_not_the_word() {
        let (white, dim) = (rgb(0xff_ff_ff), rgb(0x88_88_88));
        let mut content = TranscriptContent::new("turn left".to_owned(), dim);
        content.spans.push((0..7, white));
        assert_eq!(content.pieces(&(5..9)), [(2, white), (2, dim)]);
        assert_eq!(content.pieces(&(0..4)), [(4, white)]);
        content.spans.push((5..9, dim));
        assert_eq!(content.pieces(&(5..9)).len(), 2);
        assert!(content.pieces(&(5..9)).iter().all(|(_, c)| *c == dim));
    }

    #[test]
    fn a_word_is_doubted_when_any_part_of_it_is() {
        let mut content = TranscriptContent::new("a transcribe b".to_owned(), rgb(0));
        content.doubts.push(4..6);
        assert!(content.is_doubted(&(2..12)));
        assert!(!content.is_doubted(&(0..1)));
        assert!(!content.is_doubted(&(6..8)));
    }

    #[test]
    fn a_line_of_two_directions_is_in_visual_order() {
        let (ltr, rtl) = (Some(false), Some(true));
        assert_eq!(visual_order(&[ltr, ltr, None], false), [0, 1, 2]);
        assert_eq!(visual_order(&[rtl, rtl, rtl], true), [2, 1, 0]);
        assert_eq!(visual_order(&[rtl, ltr, ltr, rtl], true), [3, 1, 2, 0]);
        assert_eq!(visual_order(&[ltr, rtl, rtl, ltr], false), [0, 2, 1, 3]);
        assert!(visual_order(&[], true).is_empty());
        assert_eq!(is_right_to_left("12 שלום"), Some(true));
        assert_eq!(is_right_to_left("12 hello"), Some(false));
        assert_eq!(is_right_to_left("12"), None);
    }

    #[test]
    fn only_the_tail_of_a_long_text_is_laid_out() {
        assert_eq!(tail_start("short"), 0);
        let long = "word ".repeat(5_000);
        let start = tail_start(&long);
        assert!(long.len() - start <= MAX_LAID_OUT_BYTES);
        assert!(long[start..].starts_with(' '));
        // A few more words do not move it.
        let longer = format!("{long}and more");
        assert_eq!(tail_start(&longer[..longer.len() - 4]), start);
        // Nowhere to break, and every byte inside a character.
        let solid = "天".repeat(5_000);
        assert!(solid.is_char_boundary(tail_start(&solid)));
    }
}
