//! Pure text post-filters for transcription output.
//!
//! Includes:
//! - Two-tier filler word removal (universal + language-gated) with sentence
//!   capital restoration and stutter collapse.
//! - Fuzzy custom-word correction (Levenshtein + Soundex + 1..=3 n-grams).
//! - Vocabulary-echo hallucination guard (`echoes_vocabulary`).
//! - Chinese Simplified / Traditional script normalization via `ferrous-opencc`.

use ferrous_opencc::{OpenCC, config::BuiltinConfig};
use log::{error, info};
use natural::phonetics::soundex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::{LazyLock, OnceLock};
use strsim::levenshtein;

/// Desired output script for Chinese transcriptions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChineseScript {
    /// Keep whatever script the model produced.
    #[default]
    AsTranscribed,
    Simplified,
    /// Traditional, Taiwan forms. Also accepts legacy `traditional`.
    #[serde(alias = "traditional")]
    TraditionalTw,
    /// Traditional, Hong Kong standard forms.
    TraditionalHk,
}

/// Spoken Chinese variety; selects the Simplified tables, which differ for Cantonese.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChineseVariety {
    Mandarin,
    Cantonese,
}

impl ChineseVariety {
    /// Maps an output language code (`zh`, `zh-CN`, `yue`, …) to a Chinese
    /// variety. Any other language returns `None` and is never converted.
    #[must_use]
    pub fn from_language(language: &str) -> Option<Self> {
        let base = language.split(&['-', '_'][..]).next()?.to_ascii_lowercase();
        match base.as_str() {
            "zh" => Some(Self::Mandarin),
            "yue" => Some(Self::Cantonese),
            _ => None,
        }
    }
}

/// Evidence for the language of the text being cleaned.
///
/// This intentionally describes the transcription output, not the app's UI
/// language. Unknown output languages fail closed: language-gated filler
/// removal is skipped rather than applying a language profile speculatively.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputLanguageEvidence {
    UserSelected(String),
    ModelConstrained(String),
    /// The transcription model itself identified the language (audio-based LID).
    ModelDetected(String),
    /// Detected from the transcribed text with high confidence.
    TextDetected(String),
    TranslatedToEnglish,
    Unknown,
}

impl OutputLanguageEvidence {
    /// Returns the resolved BCP-47 / ISO language code, if known.
    #[must_use]
    pub fn language(&self) -> Option<&str> {
        match self {
            Self::UserSelected(language)
            | Self::ModelConstrained(language)
            | Self::ModelDetected(language)
            | Self::TextDetected(language) => Some(language),
            Self::TranslatedToEnglish => Some("en"),
            Self::Unknown => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Custom words fuzzy matching
// ---------------------------------------------------------------------------

fn build_ngram(words: &[&str]) -> String {
    words
        .iter()
        .map(|w| build_match_key(w))
        .collect::<Vec<_>>()
        .concat()
}

fn build_match_key(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

struct CustomWordMatchKey {
    word_index: usize,
    key: String,
}

fn build_custom_word_match_keys(word: &str, word_index: usize) -> Vec<CustomWordMatchKey> {
    let primary_key = build_match_key(word);
    let mut keys = Vec::with_capacity(2);

    // The fallback matcher is intentionally limited to ASCII terms. Its
    // whitespace tokenization and Soundex scoring are not suitable for CJK
    // scripts. Unicode custom words remain available to models that accept
    // them as native decode prompts; they are simply skipped by this fallback.
    if is_supported_fuzzy_key(&primary_key) {
        keys.push(CustomWordMatchKey {
            word_index,
            key: primary_key.clone(),
        });
    }

    if word.contains('&') {
        let expanded_key = build_match_key(&word.replace('&', " and "));
        if is_supported_fuzzy_key(&expanded_key) && expanded_key != primary_key {
            keys.push(CustomWordMatchKey {
                word_index,
                key: expanded_key,
            });
        }
    }

    keys
}

fn is_supported_fuzzy_key(key: &str) -> bool {
    !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric())
}

fn supports_soundex(key: &str) -> bool {
    !key.is_empty() && key.chars().all(|c| c.is_ascii_alphabetic())
}

fn find_best_match<'a>(
    candidate: &str,
    custom_words: &'a [String],
    custom_word_match_keys: &[CustomWordMatchKey],
    threshold: f64,
) -> Option<(&'a String, f64)> {
    if !is_supported_fuzzy_key(candidate) || candidate.chars().count() > 50 {
        return None;
    }

    let mut best_match: Option<&String> = None;
    let mut best_score = f64::MAX;

    for custom_word_key in custom_word_match_keys {
        let candidate_len = candidate.chars().count();
        let custom_word_len = custom_word_key.key.chars().count();
        let len_diff = candidate_len.abs_diff(custom_word_len) as f64;
        let max_len = candidate_len.max(custom_word_len) as f64;
        let max_allowed_diff = (max_len * 0.25).max(2.0);
        if len_diff > max_allowed_diff {
            continue;
        }

        let levenshtein_dist = levenshtein(candidate, &custom_word_key.key);
        let levenshtein_score = if max_len > 0.0 {
            levenshtein_dist as f64 / max_len
        } else {
            1.0
        };

        let phonetic_match = supports_soundex(candidate)
            && supports_soundex(&custom_word_key.key)
            && soundex(candidate, &custom_word_key.key);

        let combined_score = if phonetic_match {
            levenshtein_score * 0.3
        } else {
            levenshtein_score
        };

        if combined_score < threshold && combined_score < best_score {
            best_match = Some(&custom_words[custom_word_key.word_index]);
            best_score = combined_score;
        }
    }

    best_match.map(|m| (m, best_score))
}

/// Applies custom word corrections to transcribed text using fuzzy matching
/// (Levenshtein distance, Soundex phonetic boost, and 1..=3 word n-grams).
#[must_use]
pub fn apply_custom_words(text: &str, custom_words: &[String], threshold: f64) -> String {
    if custom_words.is_empty() {
        return text.to_string();
    }

    let custom_word_match_keys: Vec<CustomWordMatchKey> = custom_words
        .iter()
        .enumerate()
        .flat_map(|(index, word)| build_custom_word_match_keys(word, index))
        .collect();

    let words: Vec<&str> = text.split_whitespace().collect();
    let mut result = Vec::new();
    let mut i = 0;

    while i < words.len() {
        let mut best_match: Option<(usize, &String, f64)> = None;

        for n in (1..=3).rev() {
            if i + n > words.len() {
                continue;
            }

            let ngram_words = &words[i..i + n];
            if ngram_words[..n.saturating_sub(1)]
                .iter()
                .any(|word| !extract_punctuation(word).1.is_empty())
            {
                continue;
            }
            let ngram = build_ngram(ngram_words);

            if let Some((replacement, score)) =
                find_best_match(&ngram, custom_words, &custom_word_match_keys, threshold)
            {
                let is_better = best_match
                    .as_ref()
                    .is_none_or(|(_, _, best_score)| score < *best_score);
                if is_better {
                    best_match = Some((n, replacement, score));
                }
            }
        }

        if let Some((n, replacement, _)) = best_match {
            let ngram_words = &words[i..i + n];
            let (prefix, _) = extract_punctuation(ngram_words[0]);
            let (_, suffix) = extract_punctuation(ngram_words[n - 1]);
            let corrected = preserve_case_pattern(ngram_words[0], replacement);

            result.push(format!("{prefix}{corrected}{suffix}"));
            i += n;
        } else {
            result.push(words[i].to_string());
            i += 1;
        }
    }

    result.join(" ")
}

fn preserve_case_pattern(original: &str, replacement: &str) -> String {
    if original.chars().all(char::is_uppercase) {
        replacement.to_uppercase()
    } else if original.chars().next().is_some_and(char::is_uppercase) {
        let mut chars: Vec<char> = replacement.chars().collect();
        if let Some(first_char) = chars.first_mut() {
            *first_char = first_char.to_uppercase().next().unwrap_or(*first_char);
        }
        chars.into_iter().collect()
    } else {
        replacement.to_string()
    }
}

fn extract_punctuation(word: &str) -> (&str, &str) {
    let prefix_end = word
        .char_indices()
        .find(|(_, c)| c.is_alphanumeric())
        .map_or(word.len(), |(index, _)| index);
    let suffix_start = word
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_alphanumeric())
        .map_or(0, |(index, c)| index + c.len_utf8());

    let prefix = if prefix_end > 0 {
        &word[..prefix_end]
    } else {
        ""
    };
    let suffix = if suffix_start < word.len() {
        &word[suffix_start..]
    } else {
        ""
    };

    (prefix, suffix)
}

// ---------------------------------------------------------------------------
// Filler removal & normalization
// ---------------------------------------------------------------------------

const UNIVERSAL_FILLER_WORDS: &[&str] = &[
    "uh", "uhm", "umm", "uhh", "uhhh", "ehh", "ehm", "ahm", "hmm", "hm", "mmm", "хм", "ммм",
];

fn gated_filler_words_for_language(lang: &str) -> &'static [&'static str] {
    let base_lang = lang.split(&['-', '_'][..]).next().unwrap_or(lang);

    match base_lang {
        "en" => &["um", "ah", "eh"],
        "de" => &["äh", "ähm"],
        "fr" => &["euh"],
        _ => &[],
    }
}

static MULTI_SPACE_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s{2,}").expect("valid multi-space regex"));

fn collapse_stutters(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return text.to_string();
    }

    let mut result: Vec<&str> = Vec::new();
    let mut i = 0;

    while i < words.len() {
        let word = words[i];
        let word_lower = word.to_lowercase();

        if word_lower.chars().all(char::is_alphabetic) {
            let mut count = 1;
            while i + count < words.len() && words[i + count].to_lowercase() == word_lower {
                count += 1;
            }

            if count >= 3 {
                result.push(word);
                i += count;
            } else {
                result.push(word);
                i += 1;
            }
        } else {
            result.push(word);
            i += 1;
        }
    }

    result.join(" ")
}

/// Removes filler words from transcription output when enabled.
///
/// Built-in removal is two-tiered: universal fillers apply regardless of
/// language evidence, while language-gated fillers require matching language
/// evidence. A `Some(words)` override replaces both tiers (`Some(vec![])`
/// disables removal).
#[must_use]
pub fn remove_filler_words(
    text: &str,
    language: &OutputLanguageEvidence,
    custom_filler_words: &Option<Vec<String>>,
    enabled: bool,
) -> String {
    if !enabled {
        return text.to_string();
    }

    let patterns: Vec<Regex> = match custom_filler_words {
        Some(words) => words
            .iter()
            .filter_map(|word| Regex::new(&format!(r"(?i)\b{}\b[,.]?", regex::escape(word))).ok())
            .collect(),
        None => UNIVERSAL_FILLER_WORDS
            .iter()
            .chain(
                language
                    .language()
                    .map(gated_filler_words_for_language)
                    .unwrap_or_default(),
            )
            .map(|word| {
                Regex::new(&format!(r"(?i)\b{}\b[,.]?", regex::escape(word)))
                    .expect("valid builtin filler regex")
            })
            .collect(),
    };

    let mut filtered = text.to_string();
    for pattern in &patterns {
        filtered = remove_filler_matches(&filtered, pattern);
    }

    filtered
}

fn opens_sentence(kept: &str) -> bool {
    kept.trim_end()
        .chars()
        .next_back()
        .is_none_or(|c| matches!(c, '.' | '!' | '?' | '…'))
}

fn push_restoring_capital(kept: &mut String, segment: &str, capital_owed: &mut bool) {
    if *capital_owed
        && let Some((index, first)) = segment.char_indices().find(|(_, c)| c.is_alphanumeric())
    {
        *capital_owed = false;
        kept.push_str(&segment[..index]);
        kept.extend(first.to_uppercase());
        kept.push_str(&segment[index + first.len_utf8()..]);
        return;
    }
    kept.push_str(segment);
}

fn remove_filler_matches(text: &str, pattern: &Regex) -> String {
    let mut kept = String::with_capacity(text.len());
    let mut resume = 0;
    let mut capital_owed = false;

    for filler in pattern.find_iter(text) {
        let before = text[..filler.start()].chars().next_back();
        let after = text[filler.end()..].chars().next();
        if before == Some('-') || after == Some('-') {
            continue;
        }
        push_restoring_capital(&mut kept, &text[resume..filler.start()], &mut capital_owed);
        let capitalized = filler.as_str().starts_with(char::is_uppercase);
        capital_owed |= capitalized && opens_sentence(&kept);
        resume = filler.end();
    }
    push_restoring_capital(&mut kept, &text[resume..], &mut capital_owed);

    kept
}

/// Applies non-filler transcription cleanup (stutter collapse and whitespace normalization).
#[must_use]
pub fn normalize_transcription_output(text: &str) -> String {
    let mut normalized = collapse_stutters(text);
    normalized = MULTI_SPACE_PATTERN
        .replace_all(&normalized, " ")
        .to_string();
    normalized.trim().to_string()
}

// ---------------------------------------------------------------------------
// Vocabulary echo hallucination guard
// ---------------------------------------------------------------------------

/// Returns `true` when `text` is merely the custom-word prompt read back instead
/// of real speech: three or more vocabulary terms in list order covering at
/// least three quarters of the spoken tokens.
#[must_use]
pub fn echoes_vocabulary(text: &str, vocabulary: &[String]) -> bool {
    let words = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .map(str::to_lowercase)
            .collect()
    };
    let said = words(text);
    let (mut at, mut found, mut covered) = (0, 0, 0);
    for term in vocabulary.iter().map(|term| words(term)) {
        if term.is_empty() || at >= said.len() {
            continue;
        }
        if let Some(offset) = said[at..]
            .windows(term.len())
            .position(|window| window == term.as_slice())
        {
            at += offset + term.len();
            found += 1;
            covered += term.len();
        }
    }
    found >= 3 && covered * 4 >= said.len() * 3
}

/// Returns `text`, or an empty string when [`echoes_vocabulary`] flags it as a
/// vocabulary-prompt echo hallucination.
#[must_use]
pub fn drop_vocabulary_echo(text: String, vocabulary: &[String]) -> String {
    if echoes_vocabulary(&text, vocabulary) {
        info!("The model returned the custom words, not speech; dropping them");
        String::new()
    } else {
        text
    }
}

// ---------------------------------------------------------------------------
// Chinese Simplified / Traditional script normalization (ferrous-opencc)
// ---------------------------------------------------------------------------

fn is_han(c: char) -> bool {
    matches!(c,
        '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{3134F}')
}

fn is_kana(c: char) -> bool {
    matches!(c,
        '\u{3040}'..='\u{309F}'
        | '\u{30A0}'..='\u{30FA}'
        | '\u{30FC}'..='\u{30FF}'
        | '\u{31F0}'..='\u{31FF}'
        | '\u{FF66}'..='\u{FF9F}')
}

fn writes_han_natively(language: &str) -> bool {
    let base = language.split(&['-', '_'][..]).next().unwrap_or("");
    base.eq_ignore_ascii_case("ja") || base.eq_ignore_ascii_case("ko")
}

/// Determines the Chinese variety to convert `text` as, or `None` when the text
/// must be left untouched (no Han characters, contains kana, or Japanese/Korean).
#[must_use]
pub fn chinese_variety_for_text(
    text: &str,
    output_language: &OutputLanguageEvidence,
) -> Option<ChineseVariety> {
    let language = output_language.language();
    if language.is_some_and(writes_han_natively)
        || !text.chars().any(is_han)
        || text.chars().any(is_kana)
    {
        return None;
    }
    Some(
        language
            .and_then(ChineseVariety::from_language)
            .unwrap_or(ChineseVariety::Mandarin),
    )
}

/// Maps a BCP-47 locale tag to its default [`ChineseScript`], or `None` for
/// non-Chinese locales.
#[must_use]
pub fn chinese_script_for_locale(locale: &str) -> Option<ChineseScript> {
    let normalized = locale.to_lowercase().replace('_', "-");
    let subtags: Vec<_> = normalized.split('-').collect();
    let has = |subtag: &str| subtags.contains(&subtag);
    let hong_kong = has("hk") || has("mo");

    let script = match subtags.first().copied() {
        Some("zh") if has("hans") => ChineseScript::Simplified,
        Some("zh") if hong_kong => ChineseScript::TraditionalHk,
        Some("zh") if has("hant") || has("tw") => ChineseScript::TraditionalTw,
        Some("zh") => ChineseScript::Simplified,
        Some("yue") if has("hans") => ChineseScript::Simplified,
        Some("yue") if has("tw") => ChineseScript::TraditionalTw,
        Some("yue") => ChineseScript::TraditionalHk,
        _ => return None,
    };
    Some(script)
}

fn opencc_config(variety: ChineseVariety, script: ChineseScript) -> Option<BuiltinConfig> {
    match (variety, script) {
        (_, ChineseScript::AsTranscribed) => None,
        (ChineseVariety::Mandarin, ChineseScript::Simplified) => Some(BuiltinConfig::Tw2sp),
        (ChineseVariety::Cantonese, ChineseScript::Simplified) => Some(BuiltinConfig::Hk2s),
        (_, ChineseScript::TraditionalTw) => Some(BuiltinConfig::S2tw),
        (_, ChineseScript::TraditionalHk) => Some(BuiltinConfig::S2hk),
    }
}

fn converter(variety: ChineseVariety, script: ChineseScript) -> Option<&'static OpenCC> {
    static TW2SP: OnceLock<Option<OpenCC>> = OnceLock::new();
    static HK2S: OnceLock<Option<OpenCC>> = OnceLock::new();
    static S2TW: OnceLock<Option<OpenCC>> = OnceLock::new();
    static S2HK: OnceLock<Option<OpenCC>> = OnceLock::new();

    let config = opencc_config(variety, script)?;
    let cell = match config {
        BuiltinConfig::Tw2sp => &TW2SP,
        BuiltinConfig::Hk2s => &HK2S,
        BuiltinConfig::S2tw => &S2TW,
        _ => &S2HK,
    };

    cell.get_or_init(|| match OpenCC::from_config(config) {
        Ok(converter) => Some(converter),
        Err(e) => {
            error!("Failed to initialize OpenCC converter: {e}. Keeping the original script.");
            None
        }
    })
    .as_ref()
}

/// Converts `text` into `script` when `text` is Chinese and conversion is enabled;
/// returns `None` when `text` should be left unchanged.
#[must_use]
pub fn apply_chinese_script(
    text: &str,
    output_language: &OutputLanguageEvidence,
    script: ChineseScript,
) -> Option<String> {
    if script == ChineseScript::AsTranscribed {
        return None;
    }
    let variety = chinese_variety_for_text(text, output_language)?;
    Some(convert_chinese_script(text, variety, script))
}

/// Rewrites `text` into `script`. Fails open if OpenCC cannot be initialized.
#[must_use]
pub fn convert_chinese_script(
    text: &str,
    variety: ChineseVariety,
    script: ChineseScript,
) -> String {
    match converter(variety, script) {
        Some(converter) => converter.convert(text),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter_output(text: &str, lang: &str) -> String {
        let evidence = OutputLanguageEvidence::UserSelected(lang.to_owned());
        let removed = remove_filler_words(text, &evidence, &None, true);
        normalize_transcription_output(&removed)
    }

    #[test]
    fn filler_removal_respects_language_tiers_and_sentence_capitals() {
        assert_eq!(
            filter_output("Um, so I think we should ship it.", "en"),
            "So I think we should ship it."
        );
        assert_eq!(
            filter_output("That works. Um, let me check.", "en"),
            "That works. Let me check."
        );
        // Portuguese "um" is preserved; universal "uh" is removed.
        assert_eq!(filter_output("uh um gato bonito", "pt"), "um gato bonito");
        // Millimetre unit is preserved.
        assert_eq!(
            filter_output("the screw is 5 mm long", "en"),
            "the screw is 5 mm long"
        );
        // Unknown evidence removes universal fillers but keeps gated ones.
        let unknown = remove_filler_words(
            "uhh bueno hmm creo que um ha llegado",
            &OutputLanguageEvidence::Unknown,
            &None,
            true,
        );
        assert_eq!(
            normalize_transcription_output(&unknown),
            "bueno creo que um ha llegado"
        );
    }

    #[test]
    fn stutter_collapse_and_custom_words() {
        assert_eq!(
            normalize_transcription_output("I I I I think so so so so"),
            "I think so"
        );
        assert_eq!(
            normalize_transcription_output("no no is fine"),
            "no no is fine"
        );
        assert_eq!(
            apply_custom_words(
                "il cui nome è Charge B, che permette",
                &["ChargeBee".into()],
                0.5
            ),
            "il cui nome è ChargeBee, che permette"
        );
        assert_eq!(
            apply_custom_words("send it to R and D for review", &["R&D".into()], 0.18),
            "send it to R&D for review"
        );
        assert_eq!(
            apply_custom_words("「Nemo。」", &["NeMo".into()], 0.5),
            "「NeMo。」"
        );
        assert_eq!(
            apply_custom_words("你好。", &["你号".into()], 1.0),
            "你好。"
        );
    }

    #[test]
    fn echoes_vocabulary_guards_against_prompt_hallucination() {
        let words: Vec<String> = [
            "Zerotier",
            "Qwen",
            "VRAM",
            "Claude",
            "Opus",
            "Codex",
            "GPT-6.1 Sol",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        for echo in [
            "Zerotier Qwen VRAM Claude Opus Codex GPT-6.1 Sol.",
            "Claude Opus Codex GPT-6.1 Sol",
            "Ich bin ein Zerotier Qwen VRAM Claude Opus Codex GPT-6.1 Sol",
        ] {
            assert!(echoes_vocabulary(echo, &words), "should flag: {echo}");
            assert_eq!(drop_vocabulary_echo(echo.to_owned(), &words), "");
        }

        for speech in [
            "",
            "Okay.",
            "I asked Claude to compare Opus and Codex on my Zerotier setup.",
            "Claude Opus",
            "Codex, Opus, Claude",
        ] {
            assert!(
                !echoes_vocabulary(speech, &words),
                "false positive: {speech}"
            );
            assert_eq!(drop_vocabulary_echo(speech.to_owned(), &words), speech);
        }
        assert!(!echoes_vocabulary("Zerotier Qwen VRAM", &[]));
    }

    #[test]
    fn chinese_script_conversion_and_language_detection() {
        let unknown = OutputLanguageEvidence::Unknown;
        assert_eq!(chinese_variety_for_text("学校に行きます", &unknown), None);
        assert_eq!(
            chinese_variety_for_text(
                "東京大学",
                &OutputLanguageEvidence::ModelDetected("ja".into())
            ),
            None
        );
        assert_eq!(
            chinese_variety_for_text(
                "佢哋喺度",
                &OutputLanguageEvidence::ModelDetected("yue".into())
            ),
            Some(ChineseVariety::Cantonese)
        );
        assert_eq!(
            convert_chinese_script(
                "里面",
                ChineseVariety::Cantonese,
                ChineseScript::TraditionalHk
            ),
            "裏面"
        );
        assert_eq!(
            chinese_script_for_locale("zh-TW"),
            Some(ChineseScript::TraditionalTw)
        );
        assert_eq!(
            chinese_script_for_locale("zh-HK"),
            Some(ChineseScript::TraditionalHk)
        );
        assert_eq!(
            chinese_script_for_locale("zh-CN"),
            Some(ChineseScript::Simplified)
        );
        assert_eq!(chinese_script_for_locale("en-US"), None);
    }
}
