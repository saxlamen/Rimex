//! Interactive IME Keystroke State Machine (Xiaohe, Zhuyin, Quanpin + Mixed-English 3 Tricks).

use std::collections::HashSet;

use crate::boshiamy::segment_boshiamy_best;
use crate::decoder::{DecodeWithPrefixes, RollingContextSession};
use crate::english::{apply_auto_space_en, apply_pangu_internal, EnglishEngine};
use crate::memory::FastMemory;
use crate::schemes::{
    is_valid_quanpin_stream, parse_zhuyin_stream_with_options, segment_quanpin_with_spans,
    InputScheme,
};
use crate::shuangpin::is_valid_xiaohe;

pub const KEY_BACKSPACE: u32 = 0xFF08;
pub const KEY_TAB: u32 = 0xFF09;
pub const KEY_RETURN: u32 = 0xFF0D;
pub const KEY_ESCAPE: u32 = 0xFF1B;
pub const KEY_UP: u32 = 0xFF52;
pub const KEY_DOWN: u32 = 0xFF54;
pub const KEY_PAGE_UP: u32 = 0xFF55;
pub const KEY_PAGE_DOWN: u32 = 0xFF56;
pub const KEY_SHIFT_L: u32 = 0xFFE1;
pub const KEY_SHIFT_R: u32 = 0xFFE2;

// Explicit full-width punctuation keys (so Zhuyin `,` `.` `/` `;` remain distinct from `，。？；：`).
pub const KEY_ZH_COMMA: u32 = 0xFF80;
pub const KEY_ZH_PERIOD: u32 = 0xFF81;
pub const KEY_ZH_QUESTION: u32 = 0xFF82;
pub const KEY_ZH_BANG: u32 = 0xFF83;
pub const KEY_ZH_SEMI: u32 = 0xFF84;
pub const KEY_ZH_COLON: u32 = 0xFF85;

pub const MOD_SHIFT: u32 = 1 << 0;
pub const MOD_CTRL: u32 = 1 << 1;
pub const MOD_ALT: u32 = 1 << 2;

#[derive(Debug, Clone)]
pub struct SessionCandidate {
    pub text: String,
    pub score: f32,
    pub is_rare_fallback: bool,
    pub is_english: bool,
    /// True for interleaved Chinese+English+Chinese full-stream candidates:
    /// they commit as a final segment (never progressive-lock) and their
    /// `consumed_keys` may exceed the even-length boundary (odd trailing).
    pub is_mixed: bool,
    pub consumed_keys: usize,
    pub consumed_xiaohe: String,
}

#[derive(Debug, Clone)]
pub struct SessionContext {
    pub preedit: String,
    pub raw_keys: String,
    pub caret_pos: usize,
    pub page: usize,
    pub page_size: usize,
    pub total_candidates: usize,
    pub highlighted: usize,
    pub candidates: Vec<(String, bool)>, // (text, is_rare_fallback)
}

#[derive(Debug, Clone)]
pub struct SessionStatus {
    pub ascii_mode: bool,
    pub composing: bool,
    pub context_len: usize,
    pub incognito: bool,
    pub typo_tolerance: bool,
    pub scheme: InputScheme,
    pub selecting_candidates: bool,
    pub auto_space_en: bool,
    pub zhuyin_tone_fuzzy: bool,
}

pub struct ImeSession {
    pub rolling: RollingContextSession,
    pub memory: FastMemory,
    pub beam_size: usize,
    pub page_size: usize,
    pub typo_tolerance: bool,
    pub ascii_mode: bool,
    pub scheme: InputScheme,
    pub auto_space_en: bool,
    pub zhuyin_tone_fuzzy: bool,
    pub selecting_candidates: bool,
    raw_keys: String,
    locked_segments: Vec<(String, String, String)>, // (raw_slice, xiaohe_slice, chosen_text)
    candidates: Vec<SessionCandidate>,
    single_char_start_idx: usize,
    page: usize,
    highlighted: usize,
    pending_commit: Option<String>,
    last_committed_char: Option<char>,
}

impl ImeSession {
    pub fn new(rolling: RollingContextSession, memory: FastMemory, beam_size: usize) -> Self {
        Self {
            rolling,
            memory,
            beam_size,
            page_size: 5,
            typo_tolerance: false,
            ascii_mode: false,
            scheme: InputScheme::Xiaohe,
            auto_space_en: true,
            zhuyin_tone_fuzzy: true,
            selecting_candidates: false,
            raw_keys: String::new(),
            locked_segments: Vec::new(),
            candidates: Vec::new(),
            single_char_start_idx: 0,
            page: 0,
            highlighted: 0,
            pending_commit: None,
            last_committed_char: None,
        }
    }

    pub fn set_scheme(&mut self, scheme: InputScheme) {
        if self.scheme != scheme {
            self.clear_composition();
            self.scheme = scheme;
        }
    }

    pub fn is_composing(&self) -> bool {
        !self.raw_keys.is_empty() || !self.locked_segments.is_empty()
    }

    fn locked_text(&self) -> String {
        let mut out = String::new();
        for (_, _, t) in &self.locked_segments {
            out.push_str(t);
        }
        out
    }

    fn locked_xiaohe(&self) -> String {
        let mut out = String::new();
        for (_, x, _) in &self.locked_segments {
            out.push_str(x);
        }
        out
    }

    fn locked_raw(&self) -> String {
        let mut out = String::new();
        for (r, _, _) in &self.locked_segments {
            out.push_str(r);
        }
        out
    }

    pub fn clear_composition(&mut self) {
        self.raw_keys.clear();
        self.locked_segments.clear();
        self.candidates.clear();
        self.single_char_start_idx = 0;
        self.page = 0;
        self.highlighted = 0;
        self.selecting_candidates = false;
    }

    pub fn take_commit(&mut self) -> Option<String> {
        self.pending_commit.take()
    }

    pub fn set_surrounding_text(&mut self, text: &str) -> Result<(), String> {
        self.clear_composition();
        self.rolling.clear()?;
        self.last_committed_char = text.chars().last();
        if !text.is_empty() {
            self.rolling.commit(text)?;
        }
        Ok(())
    }

    pub fn reset_context(&mut self) -> Result<(), String> {
        self.clear_composition();
        self.last_committed_char = None;
        self.rolling.clear()
    }

    pub fn set_incognito(&mut self, incognito: bool) {
        self.memory.incognito = incognito;
    }

    pub fn get_status(&self) -> SessionStatus {
        SessionStatus {
            ascii_mode: self.ascii_mode,
            composing: self.is_composing(),
            context_len: self.rolling.context_len(),
            incognito: self.memory.incognito,
            typo_tolerance: self.typo_tolerance,
            scheme: self.scheme,
            selecting_candidates: self.selecting_candidates,
            auto_space_en: self.auto_space_en,
            zhuyin_tone_fuzzy: self.zhuyin_tone_fuzzy,
        }
    }

    fn zhuyin_display_and_pending(&self) -> (String, String) {
        let (spans, pending) = parse_zhuyin_stream_with_options(
            &self.raw_keys,
            self.zhuyin_tone_fuzzy,
            self.zhuyin_tone_fuzzy,
        );
        let mut s = String::new();
        for (syl, _) in spans {
            s.push_str(&syl.display);
        }
        s.push_str(&pending);
        (s, pending)
    }

    pub fn get_context(&self) -> SessionContext {
        let start = self.page * self.page_size;
        let end = (start + self.page_size).min(self.candidates.len());
        let page_cands = if start < end {
            self.candidates[start..end]
                .iter()
                .map(|c| (c.text.clone(), c.is_rare_fallback))
                .collect()
        } else {
            Vec::new()
        };

        let locked_t = self.locked_text();
        let mut preedit = locked_t.clone();
        let display_raw = match self.scheme {
            InputScheme::Zhuyin => {
                let (bopo_disp, pending) = self.zhuyin_display_and_pending();
                if let Some(top) = self.candidates.first() {
                    preedit.push_str(&top.text);
                }
                if !pending.is_empty() {
                    preedit.push_str(&pending);
                }
                if locked_t.is_empty() {
                    bopo_disp
                } else if bopo_disp.is_empty() {
                    locked_t
                } else {
                    format!("{locked_t}·{bopo_disp}")
                }
            }
            InputScheme::Xiaohe => {
                let complete_pairs = (self.raw_keys.len() / 2) * 2;
                if let Some(top) = self.candidates.first() {
                    if top.is_english {
                        preedit.push_str(&top.text);
                    } else if complete_pairs >= 2 {
                        preedit.push_str(&top.text);
                        if complete_pairs < self.raw_keys.len() {
                            preedit.push_str(&self.raw_keys[complete_pairs..]);
                        }
                    } else {
                        preedit.push_str(&self.raw_keys);
                    }
                } else {
                    preedit.push_str(&self.raw_keys);
                }
                if locked_t.is_empty() {
                    self.raw_keys.clone()
                } else if self.raw_keys.is_empty() {
                    locked_t
                } else {
                    format!("{locked_t}·{}", self.raw_keys)
                }
            }
            InputScheme::Quanpin => {
                let (spans, rem) = segment_quanpin_with_spans(&self.raw_keys);
                if let Some(top) = self.candidates.first() {
                    if top.is_english {
                        preedit.push_str(&top.text);
                    } else if !spans.is_empty() {
                        preedit.push_str(&top.text);
                        if !rem.is_empty() {
                            preedit.push_str(&rem);
                        }
                    } else {
                        preedit.push_str(&self.raw_keys);
                    }
                } else {
                    preedit.push_str(&self.raw_keys);
                }
                if locked_t.is_empty() {
                    self.raw_keys.clone()
                } else if self.raw_keys.is_empty() {
                    locked_t
                } else {
                    format!("{locked_t}·{}", self.raw_keys)
                }
            }
            InputScheme::Boshiamy => {
                let (codes, _ends, rem) = match &self.rolling.decoder.boshiamy {
                    Some(idx) => segment_boshiamy_best(&self.raw_keys, idx),
                    None => (Vec::new(), Vec::new(), self.raw_keys.clone()),
                };
                if let Some(top) = self.candidates.first() {
                    if top.is_english {
                        preedit.push_str(&top.text);
                    } else if !codes.is_empty() {
                        preedit.push_str(&top.text);
                        if !rem.is_empty() {
                            preedit.push_str(&rem);
                        }
                    } else {
                        preedit.push_str(&self.raw_keys);
                    }
                } else {
                    preedit.push_str(&self.raw_keys);
                }
                if locked_t.is_empty() {
                    self.raw_keys.clone()
                } else if self.raw_keys.is_empty() {
                    locked_t
                } else {
                    format!("{locked_t}·{}", self.raw_keys)
                }
            }
        };

        SessionContext {
            caret_pos: preedit.chars().count(),
            preedit,
            raw_keys: display_raw,
            page: self.page,
            page_size: self.page_size,
            total_candidates: self.candidates.len(),
            highlighted: self.highlighted,
            candidates: page_cands,
        }
    }

    fn codes_to_xiaohe_str(codes: &[[u8; 2]]) -> String {
        let mut s = String::with_capacity(codes.len() * 2);
        for c in codes {
            s.push(c[0] as char);
            s.push(c[1] as char);
        }
        s
    }

    /// Cumulative key strings: `cumulative_keys(["sa", "nvnf"])` ->
    /// `["sa", "sanvnf"]` (used as FastMemory keys and prefix consumed keys).
    fn cumulative_keys(parts: &[String]) -> Vec<String> {
        let mut out = Vec::with_capacity(parts.len());
        let mut acc = String::new();
        for part in parts {
            acc.push_str(part);
            out.push(acc.clone());
        }
        out
    }

    /// Assemble session candidates from pre-built per-position candidate
    /// lists. `prefix_keys[k]` is the key string covering the first `k + 1`
    /// positions (the FastMemory key and `consumed_xiaohe` for prefix
    /// candidates); `rare_code` enables the Xiaohe rare-Hanzi fallback.
    fn assemble_position_candidates(
        &mut self,
        positions: &[Vec<(usize, f32)>],
        syl_end_bytes: &[usize],
        prefix_keys: &[String],
        include_extra_english: bool,
        rare_code: Option<[u8; 2]>,
    ) {
        let n_pos = positions.len();
        if n_pos == 0 {
            self.candidates.clear();
            self.single_char_start_idx = 0;
            self.page = 0;
            self.highlighted = 0;
            return;
        }
        self.rolling.decoder.tone_fuzzy =
            self.zhuyin_tone_fuzzy && self.scheme == InputScheme::Zhuyin;
        let locked_txt = self.locked_text();
        let top_k = if n_pos == 1 { usize::MAX } else { 5 };
        let memory_key = prefix_keys.last().map_or("", String::as_str);

        let decoded = self
            .rolling
            .decode_positions_progressive_with_locked(
                &locked_txt,
                positions,
                memory_key,
                rare_code,
                self.beam_size,
                top_k,
                true,
                n_pos >= 2,
                Some(&self.memory),
            )
            .unwrap_or_default();

        let full_consumed = syl_end_bytes[n_pos - 1];
        let full_xiaohe = prefix_keys.last().cloned().unwrap_or_default();

        let mut assembled: Vec<SessionCandidate> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        // 1. Full remaining Chinese candidates
        for c in decoded.full {
            if seen.insert(c.text.clone()) {
                assembled.push(SessionCandidate {
                    text: c.text,
                    score: c.score,
                    is_rare_fallback: c.is_rare_fallback,
                    is_english: false,
                    is_mixed: false,
                    consumed_keys: full_consumed,
                    consumed_xiaohe: full_xiaohe.clone(),
                });
            }
        }

        // 2. Optional exact mixed-English collision candidate (placed cleanly after Chinese #1-#5)
        if include_extra_english {
            let en_cands = self
                .rolling
                .decoder
                .assets
                .english
                .suggest_english(&self.raw_keys, true, 1);
            for ec in en_cands {
                if seen.insert(ec.text.clone()) {
                    assembled.push(SessionCandidate {
                        text: ec.text,
                        score: -100.0 + (ec.freq as f32) * 0.0001,
                        is_rare_fallback: false,
                        is_english: true,
                        is_mixed: false,
                        consumed_keys: self.raw_keys.len(),
                        consumed_xiaohe: String::new(),
                    });
                }
            }
        }

        // 3. Prefix candidates for the first k positions (k = 2..=n-1),
        //    top-3 each: a wrong middle syllable can be fixed by picking a
        //    corrected prefix, which locks those syllables and re-decodes
        //    the rest with the locked text as context.
        for (idx, group) in decoded.prefixes.into_iter().enumerate() {
            let k = idx + 2;
            let consumed = syl_end_bytes[k - 1];
            let key = prefix_keys[k - 1].clone();
            for c in group {
                if seen.insert(c.text.clone()) {
                    assembled.push(SessionCandidate {
                        text: c.text,
                        score: c.score,
                        is_rare_fallback: c.is_rare_fallback,
                        is_english: false,
                        is_mixed: false,
                        consumed_keys: consumed,
                        consumed_xiaohe: key.clone(),
                    });
                }
            }
        }

        // 4. If >= 2 syllables remain, append ALL 1st-syllable single-char candidates + rare Hanzi
        if n_pos >= 2 {
            self.single_char_start_idx = assembled.len();
            let p1_consumed = syl_end_bytes[0];
            let p1_xiaohe = prefix_keys[0].clone();
            for c in decoded.prefix1 {
                if seen.insert(c.text.clone()) {
                    assembled.push(SessionCandidate {
                        text: c.text,
                        score: c.score,
                        is_rare_fallback: c.is_rare_fallback,
                        is_english: false,
                        is_mixed: false,
                        consumed_keys: p1_consumed,
                        consumed_xiaohe: p1_xiaohe.clone(),
                    });
                }
            }
        } else {
            self.single_char_start_idx = 0;
        }

        self.candidates = assembled;
        self.page = 0;
        self.highlighted = 0;
    }

    /// Build candidates for an interleaved Chinese + English + Chinese stream:
    /// decode the prefix, then the suffix with the prefix + English as rolling
    /// context, and emit the combined sentence as the top candidate followed by
    /// prefix-only alternatives for progressive prefix selection.
    fn assemble_mixed_candidates(
        &mut self,
        pre_codes: &[[u8; 2]],
        en_text: &str,
        suf_codes: &[[u8; 2]],
        consumed_keys: usize,
    ) {
        let locked_txt = self.locked_text();
        let typo = self.typo_tolerance && self.scheme != InputScheme::Zhuyin;

        // 1. Decode the Chinese prefix against the current locked context.
        let pre_decoded: DecodeWithPrefixes = if pre_codes.is_empty() {
            DecodeWithPrefixes::default()
        } else {
            self.rolling
                .decode_syllables_progressive_with_locked(
                    &locked_txt,
                    pre_codes,
                    None,
                    self.beam_size,
                    5,
                    typo,
                    true,
                    pre_codes.len() >= 2,
                    Some(&self.memory),
                )
                .unwrap_or_default()
        };
        let (t1, s1) = pre_decoded
            .full
            .first()
            .map(|c| (c.text.clone(), c.score))
            .unwrap_or_default();

        // 2. Decode the Chinese suffix with prefix + English as rolling context.
        let mut locked2 = locked_txt.clone();
        locked2.push_str(&t1);
        locked2.push_str(en_text);
        let suf_decoded: DecodeWithPrefixes = if suf_codes.is_empty() {
            DecodeWithPrefixes::default()
        } else {
            self.rolling
                .decode_syllables_progressive_with_locked(
                    &locked2,
                    suf_codes,
                    None,
                    self.beam_size,
                    5,
                    typo,
                    true,
                    suf_codes.len() >= 2,
                    Some(&self.memory),
                )
                .unwrap_or_default()
        };
        let (t2, s2) = suf_decoded
            .full
            .first()
            .map(|c| (c.text.clone(), c.score))
            .unwrap_or_default();

        // 3. Assemble: interleaved full sentence first, then prefix-only options.
        let pre_xiaohe = Self::codes_to_xiaohe_str(pre_codes);
        let suf_xiaohe = Self::codes_to_xiaohe_str(suf_codes);
        let mut full_text = String::new();
        full_text.push_str(&t1);
        full_text.push_str(en_text);
        full_text.push_str(&t2);

        let mut assembled: Vec<SessionCandidate> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        assembled.push(SessionCandidate {
            text: full_text.clone(),
            score: s1 + s2,
            is_rare_fallback: false,
            is_english: false,
            is_mixed: true,
            consumed_keys,
            consumed_xiaohe: format!("{pre_xiaohe}{suf_xiaohe}"),
        });
        seen.insert(full_text);

        if !pre_codes.is_empty() {
            let p_consumed = pre_codes.len() * 2;
            for c in pre_decoded.full.iter().take(5) {
                if seen.insert(c.text.clone()) {
                    assembled.push(SessionCandidate {
                        text: c.text.clone(),
                        score: c.score,
                        is_rare_fallback: c.is_rare_fallback,
                        is_english: false,
                        is_mixed: false,
                        consumed_keys: p_consumed,
                        consumed_xiaohe: pre_xiaohe.clone(),
                    });
                }
            }
        }

        let n_cands = assembled.len();
        self.candidates = assembled;
        self.single_char_start_idx = n_cands;
        self.page = 0;
        self.highlighted = 0;
    }

    fn set_english_only_candidates(&mut self) {
        let en_cands = self
            .rolling
            .decoder
            .assets
            .english
            .suggest_english(&self.raw_keys, false, 5);
        self.candidates = en_cands
            .into_iter()
            .enumerate()
            .map(|(idx, ec)| SessionCandidate {
                text: ec.text,
                score: (ec.freq as f32) - (idx as f32) * 0.01,
                is_rare_fallback: false,
                is_english: true,
                is_mixed: false,
                consumed_keys: self.raw_keys.len(),
                consumed_xiaohe: String::new(),
            })
            .collect();
        self.single_char_start_idx = 0;
        self.page = 0;
        self.highlighted = 0;
    }

    fn refresh_candidates(&mut self) {
        if self.raw_keys.is_empty() {
            self.candidates.clear();
            self.single_char_start_idx = 0;
            self.page = 0;
            self.highlighted = 0;
            self.selecting_candidates = false;
            return;
        }

        match self.scheme {
            InputScheme::Xiaohe => {
                let len = self.raw_keys.len();
                let even_len = (len / 2) * 2;
                let mut syls = Vec::with_capacity(even_len / 2);
                let mut ends = Vec::with_capacity(even_len / 2);
                let mut all_valid = true;
                for (i, chunk) in self.raw_keys.as_bytes()[..even_len].chunks_exact(2).enumerate() {
                    let code = [chunk[0].to_ascii_lowercase(), chunk[1].to_ascii_lowercase()];
                    if !is_valid_xiaohe(code) {
                        all_valid = false;
                    }
                    syls.push(code);
                    ends.push((i + 1) * 2);
                }

                // Trick 2: illegal Xiaohe syllable stream — first try to resolve it as an
                // interleaved Chinese + English + Chinese stream (e.g. "jbtmkeyiys"
                // + "rustdesk" + "ldyrdrcczoma"), otherwise fall back to English-only.
                if !all_valid && !self.typo_tolerance {
                    if let Some((pre_codes, en_text, suf_codes, consumed_keys)) =
                        find_interleaved_split(
                            &self.raw_keys,
                            InputScheme::Xiaohe,
                            &self.rolling.decoder.assets.english,
                        )
                    {
                        self.assemble_mixed_candidates(&pre_codes, &en_text, &suf_codes, consumed_keys);
                        return;
                    }
                    if self.locked_segments.is_empty() {
                        self.set_english_only_candidates();
                        return;
                    }
                }

                if syls.is_empty() {
                    self.candidates.clear();
                    self.single_char_start_idx = 0;
                    self.page = 0;
                    self.highlighted = 0;
                    return;
                }

                let include_extra_en = all_valid && len >= 2 && self.locked_segments.is_empty();
                let typo = self.typo_tolerance;
                let positions = self
                    .rolling
                    .decoder
                    .positions_for_syllables(&syls, None, typo);
                let prefix_keys = Self::cumulative_keys(
                    &syls.iter().map(|c| Self::codes_to_xiaohe_str(&[*c])).collect::<Vec<_>>(),
                );
                self.assemble_position_candidates(
                    &positions,
                    &ends,
                    &prefix_keys,
                    include_extra_en,
                    syls.first().copied(),
                );
            }
            InputScheme::Quanpin => {
                let valid = is_valid_quanpin_stream(&self.raw_keys);
                if !valid {
                    // Interleaved Chinese + English + Chinese resolution (Quanpin variant).
                    if let Some((pre_codes, en_text, suf_codes, consumed_keys)) =
                        find_interleaved_split(
                            &self.raw_keys,
                            InputScheme::Quanpin,
                            &self.rolling.decoder.assets.english,
                        )
                    {
                        self.assemble_mixed_candidates(&pre_codes, &en_text, &suf_codes, consumed_keys);
                        return;
                    }
                    if self.locked_segments.is_empty() {
                        self.set_english_only_candidates();
                        return;
                    }
                }
                let (spans, rem) = segment_quanpin_with_spans(&self.raw_keys);
                if spans.is_empty() {
                    self.candidates.clear();
                    self.single_char_start_idx = 0;
                    self.page = 0;
                    self.highlighted = 0;
                    return;
                }
                let syls: Vec<[u8; 2]> = spans.iter().map(|&(c, _)| c).collect();
                let ends: Vec<usize> = spans.iter().map(|&(_, e)| e).collect();
                let include_extra_en = rem.is_empty()
                    && self.raw_keys.len() >= 2
                    && self.locked_segments.is_empty();
                let typo = self.typo_tolerance;
                let positions = self
                    .rolling
                    .decoder
                    .positions_for_syllables(&syls, None, typo);
                let prefix_keys = Self::cumulative_keys(
                    &syls.iter().map(|c| Self::codes_to_xiaohe_str(&[*c])).collect::<Vec<_>>(),
                );
                self.assemble_position_candidates(
                    &positions,
                    &ends,
                    &prefix_keys,
                    include_extra_en,
                    syls.first().copied(),
                );
            }
            InputScheme::Zhuyin => {
                let (spans, _pending) = parse_zhuyin_stream_with_options(
                    &self.raw_keys,
                    self.zhuyin_tone_fuzzy,
                    self.zhuyin_tone_fuzzy,
                );
                if spans.is_empty() {
                    self.candidates.clear();
                    self.single_char_start_idx = 0;
                    self.page = 0;
                    self.highlighted = 0;
                    return;
                }
                let syls: Vec<[u8; 2]> = spans.iter().map(|(s, _)| s.code).collect();
                let tones: Vec<u8> = spans.iter().map(|(s, _)| s.tone).collect();
                let ends: Vec<usize> = spans.iter().map(|&(_, e)| e).collect();
                let positions = self
                    .rolling
                    .decoder
                    .positions_for_syllables(&syls, Some(&tones), false);
                let prefix_keys = Self::cumulative_keys(
                    &syls.iter().map(|c| Self::codes_to_xiaohe_str(&[*c])).collect::<Vec<_>>(),
                );
                self.assemble_position_candidates(
                    &positions,
                    &ends,
                    &prefix_keys,
                    false,
                    syls.first().copied(),
                );
            }
            InputScheme::Boshiamy => {
                let Some(idx) = self.rolling.decoder.boshiamy.clone() else {
                    // No golden-core table loaded: Boshiamy stays inert.
                    self.candidates.clear();
                    self.single_char_start_idx = 0;
                    self.page = 0;
                    self.highlighted = 0;
                    return;
                };
                let keys = self.raw_keys.to_ascii_lowercase();
                let (codes, ends, rem) = segment_boshiamy_best(&keys, &idx);
                if codes.is_empty() {
                    // Pending incomplete code (a prefix) waits for more keys;
                    // anything else falls back to English (like Xiaohe).
                    if !idx.is_valid_prefix(&keys) && keys.len() >= 2 && self.locked_segments.is_empty() {
                        self.set_english_only_candidates();
                    } else {
                        self.candidates.clear();
                    }
                    self.single_char_start_idx = 0;
                    self.page = 0;
                    self.highlighted = 0;
                    return;
                }
                let positions = self.rolling.decoder.positions_for_boshiamy(&codes);
                if positions.iter().any(|p| p.is_empty()) {
                    self.candidates.clear();
                    self.single_char_start_idx = 0;
                    self.page = 0;
                    self.highlighted = 0;
                    return;
                }
                let prefix_keys = Self::cumulative_keys(&codes);
                let include_extra_en = rem.is_empty()
                    && self.raw_keys.len() >= 2
                    && self.locked_segments.is_empty();
                self.assemble_position_candidates(
                    &positions,
                    &ends,
                    &prefix_keys,
                    include_extra_en,
                    None,
                );
            }
        }
    }

    fn finalize_commit(&mut self, raw_text: String) {
        let formatted = if self.auto_space_en {
            // Pangu spacing: internal CJK<->Latin boundaries first, then the
            // boundary against the previously committed character.
            let internal = apply_pangu_internal(&raw_text);
            apply_auto_space_en(self.last_committed_char, &internal)
        } else {
            raw_text
        };
        if let Some(last) = formatted.chars().last() {
            self.last_committed_char = Some(last);
        }
        let _ = self.rolling.commit(&formatted);
        self.pending_commit = Some(formatted);
        self.clear_composition();
    }

    fn completed_byte_end_and_pending(&self) -> (usize, String) {
        match self.scheme {
            InputScheme::Xiaohe => {
                let even_len = (self.raw_keys.len() / 2) * 2;
                (even_len, self.raw_keys[even_len..].to_string())
            }
            InputScheme::Quanpin => {
                let (_, rem) = segment_quanpin_with_spans(&self.raw_keys);
                let end = self.raw_keys.len().saturating_sub(rem.len());
                (end, rem)
            }
            InputScheme::Zhuyin => {
                let (spans, pending) = parse_zhuyin_stream_with_options(
                    &self.raw_keys,
                    self.zhuyin_tone_fuzzy,
                    self.zhuyin_tone_fuzzy,
                );
                let end = spans.last().map(|&(_, e)| e).unwrap_or(0);
                (end, pending)
            }
            InputScheme::Boshiamy => match &self.rolling.decoder.boshiamy {
                Some(idx) => {
                    let (_codes, ends, rem) = segment_boshiamy_best(&self.raw_keys, idx);
                    (ends.last().copied().unwrap_or(0), rem)
                }
                None => (0, self.raw_keys.clone()),
            },
        }
    }

    fn commit_candidate_at(&mut self, abs_idx: usize, trailing: &str) -> bool {
        let Some(cand) = self.candidates.get(abs_idx).cloned() else {
            return false;
        };

        // English candidate commits raw_keys cleanly as one unit.
        if cand.is_english {
            let mut full = self.locked_text();
            full.push_str(&cand.text);
            full.push_str(trailing);
            self.finalize_commit(full);
            return true;
        }

        let (completed_end, pending_tail) = self.completed_byte_end_and_pending();

        // Progressive prefix selection: lock segment and re-decode remaining keys!
        // (Interleaved mixed candidates are final segments, never locked.)
        if (cand.consumed_keys < completed_end && !cand.is_mixed)
            || (self.scheme == InputScheme::Zhuyin && !pending_tail.is_empty())
        {
            let lock_end = cand.consumed_keys.min(self.raw_keys.len());
            let locked_raw_slice = self.raw_keys[..lock_end].to_string();
            self.locked_segments
                .push((locked_raw_slice, cand.consumed_xiaohe, cand.text));
            self.raw_keys = self.raw_keys[lock_end..].to_string();
            let keep_sel = self.scheme == InputScheme::Zhuyin && !self.raw_keys.is_empty();
            self.refresh_candidates();
            self.selecting_candidates = keep_sel && !self.candidates.is_empty();
            return true;
        }

        // Final segment selected: assemble locked_segments + final choice + optional tail + trailing
        let mut full_xiaohe = self.locked_xiaohe();
        full_xiaohe.push_str(&cand.consumed_xiaohe);

        let mut full_text = self.locked_text();
        full_text.push_str(&cand.text);

        // Auto-learn multi-step progressive selections OR corrections (#2-#5)
        if (!self.locked_segments.is_empty() || abs_idx > 0)
            && completed_end == self.raw_keys.len()
            && full_xiaohe.len() >= 2
        {
            self.memory.record(&full_xiaohe, &full_text);
        }

        // Append whatever this candidate did not consume (e.g. an odd trailing
        // key left pending after a full or interleaved coverage).
        let tail_start = cand.consumed_keys.min(self.raw_keys.len());
        if tail_start < self.raw_keys.len() && self.scheme != InputScheme::Zhuyin {
            full_text.push_str(&self.raw_keys[tail_start..]);
        }
        full_text.push_str(trailing);

        self.finalize_commit(full_text);
        true
    }

    fn raw_full_keys(&self) -> String {
        let mut out = self.locked_raw();
        out.push_str(&self.raw_keys);
        out
    }

    fn is_zhuyin_char(ch: char) -> bool {
        matches!(
            ch.to_ascii_lowercase(),
            'a'..='z' | '0'..='9' | ',' | '.' | '/' | ';' | '-'
        )
    }

    fn map_explicit_zh_punct(key: u32) -> Option<&'static str> {
        match key {
            KEY_ZH_COMMA => Some("，"),
            KEY_ZH_PERIOD => Some("。"),
            KEY_ZH_QUESTION => Some("？"),
            KEY_ZH_BANG => Some("！"),
            KEY_ZH_SEMI => Some("；"),
            KEY_ZH_COLON => Some("："),
            _ => None,
        }
    }

    fn map_zh_punct(ch: u8) -> Option<&'static str> {
        match ch {
            b',' => Some("，"),
            b'.' => Some("。"),
            b'?' => Some("？"),
            b'!' => Some("！"),
            b';' => Some("；"),
            b':' => Some("："),
            _ => None,
        }
    }

    /// Process one key event; returns `true` if consumed by the IME.
    pub fn process_key(&mut self, key: u32, modifiers: u32) -> bool {
        if (modifiers & (MOD_CTRL | MOD_ALT)) != 0 {
            return false;
        }

        if key == KEY_SHIFT_L || key == KEY_SHIFT_R {
            self.ascii_mode = !self.ascii_mode;
            if self.ascii_mode && self.is_composing() {
                let raw = self.raw_full_keys();
                self.finalize_commit(raw);
            }
            return true;
        }

        if self.ascii_mode {
            return false;
        }

        // Backspace: pop raw key, or unlock previous locked segment smoothly
        if key == KEY_BACKSPACE || key == 0x08 {
            if !self.raw_keys.is_empty() {
                self.raw_keys.pop();
                self.selecting_candidates = false;
                self.refresh_candidates();
                return true;
            }
            if let Some((prev_raw, _, _)) = self.locked_segments.pop() {
                self.raw_keys = prev_raw;
                self.selecting_candidates = false;
                self.refresh_candidates();
                return true;
            }
            return false;
        }

        // Tab while composing: jump straight to single-char selection page
        if key == KEY_TAB {
            if !self.is_composing() || self.candidates.is_empty() {
                return false;
            }
            let target_page = self.single_char_start_idx / self.page_size;
            self.page = target_page;
            self.highlighted = 0;
            if self.scheme == InputScheme::Zhuyin {
                self.selecting_candidates = true;
            }
            return true;
        }

        // Escape
        if key == KEY_ESCAPE || key == 0x1B {
            if !self.is_composing() {
                return false;
            }
            if self.scheme == InputScheme::Zhuyin && self.selecting_candidates {
                self.selecting_candidates = false;
                return true;
            }
            self.clear_composition();
            return true;
        }

        // Up / Down arrows
        if key == KEY_DOWN {
            if !self.is_composing() || self.candidates.is_empty() {
                return false;
            }
            if self.scheme == InputScheme::Zhuyin && !self.selecting_candidates {
                self.selecting_candidates = true;
                return true;
            }
            let max_page = self.candidates.len().saturating_sub(1) / self.page_size;
            if self.page < max_page {
                self.page += 1;
                self.highlighted = 0;
            }
            return true;
        }
        if key == KEY_UP {
            if !self.is_composing() || self.candidates.is_empty() {
                return false;
            }
            if self.scheme == InputScheme::Zhuyin {
                if !self.selecting_candidates {
                    return false;
                }
                if self.page == 0 {
                    self.selecting_candidates = false;
                    return true;
                }
            }
            if self.page > 0 {
                self.page -= 1;
                self.highlighted = 0;
            }
            return true;
        }

        // PageUp / PageDown (note: '-' is a Zhuyin key when not selecting_candidates!)
        let allow_dash_paging = self.scheme != InputScheme::Zhuyin || self.selecting_candidates;
        if key == KEY_PAGE_UP
            || (self.is_composing()
                && ((allow_dash_paging && key == b'-' as u32) || key == b'[' as u32))
        {
            if !self.is_composing() {
                return false;
            }
            if self.page > 0 {
                self.page -= 1;
                self.highlighted = 0;
            }
            return true;
        }
        if key == KEY_PAGE_DOWN
            || (self.is_composing() && (key == b'=' as u32 || key == b']' as u32))
        {
            if !self.is_composing() {
                return false;
            }
            let max_page = self.candidates.len().saturating_sub(1) / self.page_size;
            if self.page < max_page {
                self.page += 1;
                self.highlighted = 0;
            }
            return true;
        }

        // Return / Enter
        if key == KEY_RETURN || key == 0x0D || key == 0x0A {
            if !self.is_composing() {
                return false;
            }
            if (modifiers & MOD_SHIFT) != 0 {
                let raw = self.raw_full_keys();
                self.finalize_commit(raw);
                return true;
            }
            let abs_idx = self.page * self.page_size + self.highlighted;
            if !self.commit_candidate_at(abs_idx, "") {
                let fallback = if !self.locked_segments.is_empty() {
                    let mut s = self.locked_text();
                    s.push_str(&self.raw_keys);
                    s
                } else {
                    self.raw_keys.clone()
                };
                self.finalize_commit(fallback);
            }
            return true;
        }

        // Space
        if key == b' ' as u32 {
            if !self.is_composing() {
                return false;
            }
            if self.scheme == InputScheme::Zhuyin {
                let (_spans, pending) = parse_zhuyin_stream_with_options(
                    &self.raw_keys,
                    self.zhuyin_tone_fuzzy,
                    false,
                );
                if !pending.is_empty() {
                    self.raw_keys.push(' ');
                    self.selecting_candidates = false;
                    self.refresh_candidates();
                    return true;
                }
            }
            let abs_idx = self.page * self.page_size + self.highlighted;
            if !self.commit_candidate_at(abs_idx, "") {
                let fallback = if !self.locked_segments.is_empty() {
                    let mut s = self.locked_text();
                    s.push_str(&self.raw_keys);
                    s
                } else {
                    self.raw_keys.clone()
                };
                self.finalize_commit(fallback);
            }
            return true;
        }

        // Explicit Chinese punctuation (from Shift+comma etc. in Zhuyin)
        if let Some(zh_p) = Self::map_explicit_zh_punct(key) {
            if self.is_composing() {
                let abs_idx = self.page * self.page_size + self.highlighted;
                if !self.commit_candidate_at(abs_idx, zh_p) {
                    let mut fallback = self.locked_text();
                    fallback.push_str(&self.raw_keys);
                    fallback.push_str(zh_p);
                    self.finalize_commit(fallback);
                }
            } else {
                self.finalize_commit(zh_p.to_string());
            }
            return true;
        }

        // Digit selection 1..=5: active in Xiaohe/Quanpin, AND in Zhuyin ONLY when selecting_candidates == true!
        let digits_select = self.scheme != InputScheme::Zhuyin || self.selecting_candidates;
        if self.is_composing() && digits_select && (b'1' as u32..=b'5' as u32).contains(&key) {
            let slot = (key - b'1' as u32) as usize;
            let abs_idx = self.page * self.page_size + slot;
            if self.commit_candidate_at(abs_idx, "") {
                return true;
            }
        }

        // Scheme-specific syllable key input
        match self.scheme {
            InputScheme::Zhuyin => {
                if let Some(ch) = char::from_u32(key) {
                    if Self::is_zhuyin_char(ch) {
                        self.selecting_candidates = false;
                        self.raw_keys.push(ch.to_ascii_lowercase());
                        self.refresh_candidates();
                        return true;
                    }
                }
            }
            InputScheme::Xiaohe => {
                if (b'a' as u32..=b'z' as u32).contains(&key) {
                    let ch = (key as u8) as char;
                    self.raw_keys.push(ch);
                    self.refresh_candidates();
                    return true;
                }
            }
            InputScheme::Quanpin => {
                if (b'a' as u32..=b'z' as u32).contains(&key) || (self.is_composing() && key == b'\'' as u32) {
                    let ch = (key as u8) as char;
                    self.raw_keys.push(ch);
                    self.refresh_candidates();
                    return true;
                }
            }
            InputScheme::Boshiamy => {
                if (b'a' as u32..=b'z' as u32).contains(&key) {
                    let ch = (key as u8) as char;
                    self.raw_keys.push(ch);
                    self.refresh_candidates();
                    return true;
                }
            }
        }

        // Standard Chinese punctuation in Xiaohe / Quanpin (or Shifted ?, !, : in Zhuyin)
        if key <= 0x7F {
            if let Some(zh_p) = Self::map_zh_punct(key as u8) {
                if self.is_composing() {
                    let abs_idx = self.page * self.page_size + self.highlighted;
                    if !self.commit_candidate_at(abs_idx, zh_p) {
                        let mut fallback = self.locked_text();
                        fallback.push_str(&self.raw_keys);
                        fallback.push_str(zh_p);
                        self.finalize_commit(fallback);
                    }
                } else {
                    self.finalize_commit(zh_p.to_string());
                }
                return true;
            }
        }

        false
    }
}

/// Score an English segment embedded in a mixed Chinese+English stream.
///
/// Tier 1: the whole segment is an exact dictionary word (dominant score,
///          canonical casing taken from the dictionary).
/// Tier 2: the segment is fully coverable by greedily concatenating
///          dictionary words (e.g. "rustdesk" -> "Rust" + "Desk"), which
///          rescues brand names and compound tech terms missing from the
///          dictionary as a single entry.
///
/// Returns `(score, canonical_text)`; a higher score always wins.
fn score_english_segment(seg: &str, english: &EnglishEngine) -> Option<(f32, String)> {
    if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    if let Some((canon, freq)) = english.lookup_exact(seg) {
        // Length-dominant so a longer exact word ("docker") beats a shorter
        // high-frequency one ("dock") typed as part of the same stream.
        return Some((
            1_000_000.0 + seg.len() as f32 * 10_000.0 + freq as f32,
            canon.to_string(),
        ));
    }
    let b = seg.as_bytes();
    let n = b.len();
    let mut pos = 0usize;
    let mut total: u32 = 0;
    let mut canon = String::new();
    while pos < n {
        let mut matched = false;
        let max_end = (pos + 24).min(n);
        for end in (pos + 1..=max_end).rev() {
            let piece = std::str::from_utf8(&b[pos..end]).unwrap_or_default();
            if let Some((c, freq)) = english.lookup_exact(piece) {
                canon.push_str(c);
                total += freq as u32;
                pos = end;
                matched = true;
                break;
            }
        }
        if !matched {
            return None;
        }
    }
    Some((500_000.0 + total as f32, canon))
}

/// Try to resolve an illegal mixed Chinese+English stream as:
/// [valid Chinese prefix] + [English segment] + [valid Chinese suffix].
///
/// Enumerates every legal split, scores the English segment with
/// [`score_english_segment`], and keeps the best-scoring one.
///
/// Returns `(prefix_codes, english_text, suffix_codes, consumed_keys)`.
/// `consumed_keys` covers everything except a pending odd trailing key.
pub fn find_interleaved_split(
    keys: &str,
    scheme: InputScheme,
    english: &EnglishEngine,
) -> Option<(Vec<[u8; 2]>, String, Vec<[u8; 2]>, usize)> {
    match scheme {
        InputScheme::Xiaohe => find_interleaved_split_xiaohe(keys, english),
        InputScheme::Quanpin => find_interleaved_split_quanpin(keys, english),
        InputScheme::Zhuyin | InputScheme::Boshiamy => None,
    }
}

fn find_interleaved_split_xiaohe(keys: &str, english: &EnglishEngine) -> Option<(Vec<[u8; 2]>, String, Vec<[u8; 2]>, usize)> {
    let keys = keys.as_bytes();
    let n = keys.len();

    // suf_ok[j] = keys[j..] is pair-aligned valid Xiaohe (a single odd
    // trailing key is allowed and stays pending).
    let mut suf_ok = vec![true; n + 1];
    for j in (0..n.saturating_sub(1)).rev() {
        let code = [keys[j].to_ascii_lowercase(), keys[j + 1].to_ascii_lowercase()];
        suf_ok[j] = is_valid_xiaohe(code) && suf_ok[j + 2];
    }

    // Longest even prefix made of all-valid Xiaohe pairs.
    let mut pre_max = 0usize;
    while pre_max + 2 <= n {
        let code = [
            keys[pre_max].to_ascii_lowercase(),
            keys[pre_max + 1].to_ascii_lowercase(),
        ];
        if !is_valid_xiaohe(code) {
            break;
        }
        pre_max += 2;
    }

    let mut best: Option<(f32, Vec<[u8; 2]>, String, Vec<[u8; 2]>, usize)> = None;
    for pre in (0..=pre_max).step_by(2) {
        for en_end in pre + 2..=n {
            if !suf_ok[en_end] {
                continue;
            }
            let seg = std::str::from_utf8(&keys[pre..en_end]).unwrap_or_default();
            let Some((score, canon)) = score_english_segment(seg, english) else {
                continue;
            };
            let better = match &best {
                Some((b_score, _, _, _, _)) => score > *b_score,
                None => true,
            };
            if better {
                let pre_codes = keys[..pre]
                    .chunks_exact(2)
                    .map(|c| [c[0].to_ascii_lowercase(), c[1].to_ascii_lowercase()])
                    .collect();
                let suf_end = en_end + ((n - en_end) / 2) * 2;
                let suf_codes = keys[en_end..suf_end]
                    .chunks_exact(2)
                    .map(|c| [c[0].to_ascii_lowercase(), c[1].to_ascii_lowercase()])
                    .collect();
                best = Some((score, pre_codes, canon, suf_codes, suf_end));
            }
        }
    }
    best.map(|(_, pc, en, sc, ck)| (pc, en, sc, ck))
}

/// Quanpin variant of [`find_interleaved_split_xiaohe`]: the prefix must
/// segment into complete pinyin syllables and the suffix must be a valid
/// pinyin stream (no fixed 2-key alignment).
fn find_interleaved_split_quanpin(keys: &str, english: &EnglishEngine) -> Option<(Vec<[u8; 2]>, String, Vec<[u8; 2]>, usize)> {
    let n = keys.len();
    if n < 4 {
        return None;
    }
    let mut pre_valid = vec![false; n + 1];
    pre_valid[0] = true;
    for i in 1..=n {
        let (spans, rem) = segment_quanpin_with_spans(&keys[..i]);
        pre_valid[i] = !spans.is_empty() && rem.is_empty();
    }
    let mut suf_ok = vec![false; n + 1];
    suf_ok[n] = true;
    for j in (0..n).rev() {
        suf_ok[j] = is_valid_quanpin_stream(&keys[j..]);
    }
    let mut best: Option<(f32, Vec<[u8; 2]>, String, Vec<[u8; 2]>, usize)> = None;
    for pre in 0..n {
        if !pre_valid[pre] {
            continue;
        }
        for en_end in pre + 2..=n {
            if !suf_ok[en_end] {
                continue;
            }
            let Some((score, canon)) = score_english_segment(&keys[pre..en_end], english) else {
                continue;
            };
            let better = match &best {
                Some((b_score, _, _, _, _)) => score > *b_score,
                None => true,
            };
            if better {
                let (pre_spans, _) = segment_quanpin_with_spans(&keys[..pre]);
                let pre_codes: Vec<[u8; 2]> = pre_spans.iter().map(|&(c, _)| c).collect();
                let (suf_spans, suf_rem) = segment_quanpin_with_spans(&keys[en_end..]);
                let suf_codes: Vec<[u8; 2]> = suf_spans.iter().map(|&(c, _)| c).collect();
                let consumed = en_end + (n - en_end).saturating_sub(suf_rem.len());
                best = Some((score, pre_codes, canon, suf_codes, consumed));
            }
        }
    }
    best.map(|(_, pc, en, sc, ck)| (pc, en, sc, ck))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::BeamSearchDecoder;
    use crate::format::{RmxAssets, RmxModelWeights};
    use crate::model::RimexEngine;
    use std::path::Path;
    use std::sync::Arc;

    fn make_session() -> ImeSession {
        let model_path = Path::new("../../../exports/rimex_8m_q8.rmx");
        let assets_path = Path::new("../../../exports/assets.rmx");
        assert!(model_path.exists() && assets_path.exists(), "missing exports");
        let weights = RmxModelWeights::load_file(model_path).unwrap();
        let assets = Arc::new(RmxAssets::load_file(assets_path).unwrap());
        let engine = Arc::new(RimexEngine::new(weights, 2));
        let mut dec = BeamSearchDecoder::new(engine, assets, 0.6, 0.4);
        dec.set_preference("喔", 1.5);
        dec.set_preference("欸", 1.5);
        let rolling = RollingContextSession::new(dec, 128).unwrap();
        let mem = FastMemory::new(None, true);
        ImeSession::new(rolling, mem, 14)
    }

    fn select_target_with_paging(ime: &mut ImeSession, target: &str) {
        if ime.raw_keys.len() >= 4 {
            assert!(ime.process_key(KEY_TAB, 0));
        }
        loop {
            let ctx = ime.get_context();
            if let Some((slot, _)) = ctx.candidates.iter().enumerate().find(|(_, (t, _))| t == target) {
                assert!(ime.process_key(b'1' as u32 + slot as u32, 0));
                return;
            }
            let total_pages = (ctx.total_candidates + ctx.page_size - 1) / ctx.page_size;
            assert!(
                ctx.page + 1 < total_pages,
                "Target '{target}' not found in remaining candidates for '{}'",
                ctx.raw_keys
            );
            assert!(ime.process_key(KEY_PAGE_DOWN, 0));
        }
    }

    #[test]
    fn test_ime_session_odd_even_backspace_pagination_and_rare_hanzi() {
        let mut ime = make_session();

        assert!(ime.process_key(b'y' as u32, 0));
        assert_eq!(ime.get_context().raw_keys, "y");

        assert!(ime.process_key(b'k' as u32, 0));
        let ctx = ime.get_context();
        assert_eq!(ctx.raw_keys, "yk");
        assert!(ctx.total_candidates > 5);

        assert!(ime.process_key(KEY_PAGE_DOWN, 0));
        assert_eq!(ime.get_context().page, 1);

        assert!(ime.process_key(KEY_BACKSPACE, 0));
        assert_eq!(ime.get_context().raw_keys, "y");

        assert!(ime.process_key(KEY_BACKSPACE, 0));
        assert!(!ime.is_composing());
        assert!(!ime.process_key(KEY_BACKSPACE, 0));

        for b in b"jbtmtmqihfhc," {
            assert!(ime.process_key(*b as u32, 0));
        }
        let committed = ime.take_commit().unwrap();
        assert_eq!(committed, "今天天氣很好，");
        assert_eq!(ime.get_status().context_len, 7);
    }

    #[test]
    fn test_progressive_prefix_selection_and_auto_learn_name() {
        let mut ime = make_session();

        for &b in b"lnyuig" {
            assert!(ime.process_key(b as u32, 0));
        }

        assert!(ime.process_key(KEY_TAB, 0));
        assert!(ime.get_context().page >= 1);

        select_target_with_paging(&mut ime, "廖");
        assert!(ime.is_composing());
        assert!(ime.take_commit().is_none());
        let ctx1 = ime.get_context();
        assert_eq!(ctx1.raw_keys, "廖·yuig");
        assert!(ctx1.preedit.starts_with("廖"));

        select_target_with_paging(&mut ime, "語");
        assert!(ime.is_composing());
        assert!(ime.take_commit().is_none());
        assert_eq!(ime.get_context().raw_keys, "廖語·ig");

        select_target_with_paging(&mut ime, "澄");
        assert!(!ime.is_composing());
        assert_eq!(ime.take_commit().as_deref(), Some("廖語澄"));

        for &b in b"lnyuig" {
            assert!(ime.process_key(b as u32, 0));
        }
        let ctx2 = ime.get_context();
        assert_eq!(ctx2.page, 0);
        assert_eq!(ctx2.candidates[0].0, "廖語澄");
        assert!(ime.process_key(KEY_ESCAPE, 0));

        for &b in b"lnyu" {
            assert!(ime.process_key(b as u32, 0));
        }
        select_target_with_paging(&mut ime, "廖");
        assert_eq!(ime.get_context().raw_keys, "廖·yu");
        assert!(ime.process_key(KEY_BACKSPACE, 0));
        assert_eq!(ime.get_context().raw_keys, "廖·y");
        assert!(ime.process_key(KEY_BACKSPACE, 0));
        assert_eq!(ime.get_context().raw_keys, "廖");
        assert!(ime.process_key(KEY_BACKSPACE, 0));
        assert_eq!(ime.get_context().raw_keys, "ln");
    }

    #[test]
    fn test_single_syllable_all_vocab_chars_and_liao_neng_xu() {
        let mut ime = make_session();

        assert!(ime.process_key(b'x' as u32, 0));
        assert!(ime.process_key(b'u' as u32, 0));
        let expected_xu_count = ime.rolling.decoder.assets.lookup_xiaohe(*b"xu").len();
        let ctx_xu = ime.get_context();
        assert!(ctx_xu.total_candidates >= expected_xu_count);
        select_target_with_paging(&mut ime, "煦");
        assert_eq!(ime.take_commit().as_deref(), Some("煦"));

        for &b in b"lnngxu" {
            assert!(ime.process_key(b as u32, 0));
        }
        select_target_with_paging(&mut ime, "廖");
        assert_eq!(ime.get_context().raw_keys, "廖·ngxu");
        select_target_with_paging(&mut ime, "能");
        assert_eq!(ime.get_context().raw_keys, "廖能·xu");
        select_target_with_paging(&mut ime, "煦");
        assert!(!ime.is_composing());
        assert_eq!(ime.take_commit().as_deref(), Some("廖能煦"));

        for &b in b"lnngxu" {
            assert!(ime.process_key(b as u32, 0));
        }
        let ctx_learned = ime.get_context();
        assert_eq!(ctx_learned.page, 0);
        assert_eq!(ctx_learned.candidates[0].0, "廖能煦");
    }

    #[test]
    fn test_zhuyin_quanpin_and_mixed_english_pangu() {
        let mut ime = make_session();

        // 1. Zhuyin mode: "su3cl3" -> 你好, "5j4up " -> 注音, "2k7" -> 的
        ime.set_scheme(InputScheme::Zhuyin);
        for &b in b"su3cl3" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert!(ime.is_composing());
        assert!(!ime.selecting_candidates);
        assert_eq!(ime.get_context().candidates[0].0, "你好");
        // Down arrow enters selection mode, then '1' commits #1!
        assert!(ime.process_key(KEY_DOWN, 0));
        assert!(ime.selecting_candidates);
        assert!(ime.process_key(b'1' as u32, 0));
        assert_eq!(ime.take_commit().as_deref(), Some("你好"));
        let _ = ime.reset_context();

        for &b in b"5j4up " {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().candidates[0].0, "注音");
        assert!(ime.process_key(b' ' as u32, 0));
        assert_eq!(ime.take_commit().as_deref(), Some("注音"));
        let _ = ime.reset_context();

        for &b in b"ji32k7" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().candidates[0].0, "我的");
        assert!(ime.process_key(b' ' as u32, 0));
        assert_eq!(ime.take_commit().as_deref(), Some("我的"));

        let _ = ime.reset_context();
        // Standalone neutral tone "2k7" (de5) surfaces "的", "得", "地" on page 1
        for &b in b"2k7" {
            assert!(ime.process_key(b as u32, 0));
        }
        let de_cands = ime.get_context().candidates;
        assert!(de_cands.iter().any(|(t, _)| t == "的"));
        assert!(ime.process_key(KEY_ESCAPE, 0));
        let _ = ime.reset_context();

        // 2. Quanpin mode: "jintiantianqihenhao" -> 今天天氣很好, "zhengge" -> 整個
        ime.set_scheme(InputScheme::Quanpin);
        for &b in b"jintiantianqihenhao" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().candidates[0].0, "今天天氣很好");
        assert!(ime.process_key(b' ' as u32, 0));
        assert_eq!(ime.take_commit().as_deref(), Some("今天天氣很好"));
        let _ = ime.reset_context();

        for &b in b"zhengge" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().candidates[0].0, "整個");
        assert!(ime.process_key(b' ' as u32, 0));
        assert_eq!(ime.take_commit().as_deref(), Some("整個"));
        let _ = ime.reset_context();

        // 3. Mixed-English 3 tricks + Pangu auto-space:
        //    "這是一個" (zhuyin/xiaohe) + "rust" + Space -> " Rust", + "ulrufa" -> " 輸入法"
        ime.set_scheme(InputScheme::Xiaohe);
        for &b in b"veuiyige " {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.take_commit().as_deref(), Some("這是一個"));

        for &b in b"rust" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().candidates[0].0, "Rust");
        assert!(ime.process_key(b' ' as u32, 0));
        assert_eq!(ime.take_commit().as_deref(), Some(" Rust"));

        for &b in b"uurufa " {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.take_commit().as_deref(), Some(" 輸入法"));

        // Docker & API in Xiaohe & Quanpin
        let _ = ime.reset_context();
        for &b in b"docker " {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.take_commit().as_deref(), Some("Docker"));

        let _ = ime.reset_context();
        for &b in b"api " {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.take_commit().as_deref(), Some("API"));
    }

    #[test]
    fn test_zhuyin_fuzzy_tone_toneless_and_tw_entities() {
        let mut ime = make_session();

        // 1. Taiwan local entities zero-shot #1 hits in Xiaohe
        ime.set_scheme(InputScheme::Xiaohe);
        for (keys, expected) in [
            ("tdjidm", "台積電"),
            ("lmfake", "聯發科"),
            ("xmsuji", "鹹酥雞"),
            ("hcuido", "好市多"),
            ("dktdfg", "鼎泰豐"),
            ("vsxnfuxk", "忠孝復興"),
            ("yydrfapn", "雲端發票"),
            ("lurzfj", "滷肉飯"),
            ("yzyzka", "悠遊卡"),
        ] {
            let _ = ime.reset_context();
            for &b in keys.as_bytes() {
                assert!(ime.process_key(b as u32, 0));
            }
            assert_eq!(ime.get_context().candidates[0].0, expected, "Failed TW entity {keys}");
        }

        // 2. Zhuyin mistyped tone recovery (zhuyin_tone_fuzzy = true):
        //    "su4cl3" (mistyped 4 instead of 3 for 你 in 你好) -> still #1 "你好"!
        //    "5j3up " (valid tone-3 "主因" stays #1, while "注音" is rescued into Top-5!)
        ime.set_scheme(InputScheme::Zhuyin);
        ime.zhuyin_tone_fuzzy = true;
        let _ = ime.reset_context();
        for &b in b"su4cl3" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().candidates[0].0, "你好");

        let _ = ime.reset_context();
        for &b in b"5j3up " {
            assert!(ime.process_key(b as u32, 0));
        }
        assert!(ime.get_context().candidates.iter().any(|(t, _)| t == "注音"));

        // 3. Zhuyin toneless fast typing: "sucl" + Enter -> "你好"
        let _ = ime.reset_context();
        for &b in b"sucl" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().candidates[0].0, "你好");
        assert!(ime.process_key(KEY_RETURN, 0));
        assert_eq!(ime.take_commit().as_deref(), Some("你好"));

        // 4. Toneless multi-char Taiwan entity: "tdjidm" / "5j4up" -> also works with fuzzy tones off for strict check
        ime.zhuyin_tone_fuzzy = false;
        let _ = ime.reset_context();
        for &b in b"5j3up " {
            assert!(ime.process_key(b as u32, 0));
        }
        // Without fuzzy tones, '主'(3) + '音'(1) -> 主音/主因, NOT 注音
        assert_ne!(ime.get_context().candidates[0].0, "注音");
    }

    #[test]
    fn test_interleaved_mixed_english_full_stream() {
        let mut ime = make_session();
        // "今天可以用" + "rustdesk" + "來遠端操作嗎" typed as one continuous Xiaohe stream.
        for &b in b"jbtmkeyiysrustdeskldyrdrcczoma" {
            assert!(ime.process_key(b as u32, 0));
        }
        let ctx = ime.get_context();
        assert!(!ctx.candidates.is_empty(), "expected mixed candidates");
        let top = ctx.candidates[0].0.clone();
        let lower = top.to_lowercase();
        assert!(top.contains("今天可以用"), "top={top}");
        assert!(lower.contains("rustdesk"), "top={top}");
        assert!(top.contains("來遠端操作嗎"), "top={top}");

        // Commit #1 and verify the full mixed sentence comes out intact.
        assert!(ime.process_key(b'1' as u32, 0));
        let committed = ime.take_commit().expect("mixed commit");
        let flat: String = committed.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(flat.to_lowercase(), "今天可以用rustdesk來遠端操作嗎");
        // Pangu internal spacing between CJK and the embedded English word.
        assert!(
            committed.contains("可以用 RustDesk 來遠端操作嗎"),
            "expected internal auto-spacing, got: {committed}"
        );
    }

    #[test]
    fn test_interleaved_progressive_lock_then_english_tail() {
        let mut ime = make_session();
        for &b in b"jbtmkeyiysrustdeskldyrdrcczoma" {
            assert!(ime.process_key(b as u32, 0));
        }
        // Progressively lock the Chinese prefix "今天可以用" via its candidate slot.
        let ctx = ime.get_context();
        let slot = ctx
            .candidates
            .iter()
            .position(|(t, _)| t == "今天可以用")
            .expect("prefix-only candidate present");
        assert!(ime.process_key(b'1' as u32 + slot as u32, 0));
        // Remaining stream "rustdeskldyrdrcczoma" must still resolve as English + Chinese.
        let ctx2 = ime.get_context();
        assert!(!ctx2.candidates.is_empty(), "expected tail candidates");
        let top2 = ctx2.candidates[0].0.to_lowercase();
        assert!(top2.contains("rustdesk"), "top2={top2}");
        assert!(top2.contains("來遠端操作嗎"), "top2={top2}");
    }

    fn make_session_boshiamy() -> ImeSession {
        let mut ime = make_session();
        let table_path = Path::new("../../../exports/boshiamy.tsv");
        assert!(table_path.exists(), "missing exports/boshiamy.tsv");
        let idx = crate::boshiamy::BoshiamyIndex::load_file(
            table_path,
            &ime.rolling.decoder.assets,
        )
        .unwrap();
        assert!(!idx.is_empty());
        ime.rolling.decoder.set_boshiamy_index(std::sync::Arc::new(idx));
        ime.set_scheme(InputScheme::Boshiamy);
        ime
    }

    #[test]
    fn test_boshiamy_single_and_multi_char() {
        let mut ime = make_session_boshiamy();
        for &b in b"sa" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert!(ime.get_context().candidates.iter().any(|(t, _)| t == "小"));
        assert!(ime.process_key(KEY_ESCAPE, 0));

        for &b in b"nvnf" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert!(ime.get_context().candidates.iter().any(|(t, _)| t == "鶴"));
        assert!(ime.process_key(KEY_ESCAPE, 0));

        for &b in b"sanvnf" {
            assert!(ime.process_key(b as u32, 0));
        }
        let ctx = ime.get_context();
        assert_eq!(ctx.candidates[0].0, "小鶴");
        assert_eq!(ctx.raw_keys, "sanvnf");
        select_target_with_paging(&mut ime, "小鶴");
        assert_eq!(ime.take_commit().as_deref(), Some("小鶴"));
    }

    #[test]
    fn test_boshiamy_without_index_is_inert() {
        let mut ime = make_session();
        ime.set_scheme(InputScheme::Boshiamy);
        for &b in b"sa" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert!(ime.get_context().candidates.is_empty());
    }

    #[test]
    fn test_prefix_candidates_fix_middle_syllable() {
        let mut ime = make_session();
        for &b in b"woyeycquiifj" {
            assert!(ime.process_key(b as u32, 0));
        }
        // Prefix groups for k=2..=4 must be present alongside full (5-char)
        // and single-char candidates (check the full assembled list, not
        // just the first page shown by get_context()).
        assert!(ime.candidates.iter().any(|c| c.text.chars().count() == 3));
        assert!(ime.candidates.iter().any(|c| c.text.chars().count() == 4));
        // Picking a 3-char prefix locks the first three syllables and
        // re-decodes the remaining "iifj" with the locked text as context.
        let prefix3 = ime
            .candidates
            .iter()
            .find(|c| c.text.chars().count() == 3)
            .map(|c| c.text.clone())
            .expect("a 3-char prefix candidate");
        // Page down from the full-phrase page (no Tab: it would jump past
        // the prefix groups straight to the single-char page).
        loop {
            let ctx = ime.get_context();
            if let Some((slot, _)) = ctx.candidates.iter().enumerate().find(|(_, (t, _))| *t == prefix3) {
                assert!(ime.process_key(b'1' as u32 + slot as u32, 0));
                break;
            }
            let total_pages = (ctx.total_candidates + ctx.page_size - 1) / ctx.page_size;
            assert!(ctx.page + 1 < total_pages, "prefix '{prefix3}' not found");
            assert!(ime.process_key(KEY_PAGE_DOWN, 0));
        }
        assert!(ime.take_commit().is_none());
        let ctx2 = ime.get_context();
        assert!(ctx2.raw_keys.ends_with("·quiifj"), "raw_keys={}", ctx2.raw_keys);
    }

    #[test]
    fn test_tab_jumps_to_single_char_page() {
        let mut ime = make_session();
        for &b in b"jbtm" {
            assert!(ime.process_key(b as u32, 0));
        }
        assert_eq!(ime.get_context().page, 0);
        assert!(ime.process_key(KEY_TAB, 0));
        let ctx = ime.get_context();
        assert!(ctx.page > 0, "expected single-char page, got page {}", ctx.page);
        assert_eq!(ctx.candidates[0].0.chars().count(), 1);
    }
}

