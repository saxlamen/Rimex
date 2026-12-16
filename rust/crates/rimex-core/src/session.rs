//! Interactive IME Keystroke State Machine (compatible with Rabbit AutoHotkey v2 & Fcitx5).

use std::collections::HashSet;

use crate::decoder::RollingContextSession;
use crate::memory::FastMemory;

pub const KEY_BACKSPACE: u32 = 0xFF08;
pub const KEY_TAB: u32 = 0xFF09;
pub const KEY_RETURN: u32 = 0xFF0D;
pub const KEY_ESCAPE: u32 = 0xFF1B;
pub const KEY_PAGE_UP: u32 = 0xFF55;
pub const KEY_PAGE_DOWN: u32 = 0xFF56;
pub const KEY_SHIFT_L: u32 = 0xFFE1;
pub const KEY_SHIFT_R: u32 = 0xFFE2;

pub const MOD_SHIFT: u32 = 1 << 0;
pub const MOD_CTRL: u32 = 1 << 1;
pub const MOD_ALT: u32 = 1 << 2;

#[derive(Debug, Clone)]
pub struct SessionCandidate {
    pub text: String,
    pub score: f32,
    pub is_rare_fallback: bool,
    pub consumed_keys: usize,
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
}

pub struct ImeSession {
    pub rolling: RollingContextSession,
    pub memory: FastMemory,
    pub beam_size: usize,
    pub page_size: usize,
    pub typo_tolerance: bool,
    pub ascii_mode: bool,
    raw_keys: String,
    locked_segments: Vec<(String, String)>, // (keys_slice, chosen_text)
    candidates: Vec<SessionCandidate>,
    single_char_start_idx: usize,
    page: usize,
    highlighted: usize,
    pending_commit: Option<String>,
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
            raw_keys: String::new(),
            locked_segments: Vec::new(),
            candidates: Vec::new(),
            single_char_start_idx: 0,
            page: 0,
            highlighted: 0,
            pending_commit: None,
        }
    }

    pub fn is_composing(&self) -> bool {
        !self.raw_keys.is_empty() || !self.locked_segments.is_empty()
    }

    fn locked_text(&self) -> String {
        let mut out = String::new();
        for (_, t) in &self.locked_segments {
            out.push_str(t);
        }
        out
    }

    fn locked_keys(&self) -> String {
        let mut out = String::new();
        for (k, _) in &self.locked_segments {
            out.push_str(k);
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
    }

    pub fn take_commit(&mut self) -> Option<String> {
        self.pending_commit.take()
    }

    pub fn set_surrounding_text(&mut self, text: &str) -> Result<(), String> {
        self.clear_composition();
        self.rolling.clear()?;
        if !text.is_empty() {
            self.rolling.commit(text)?;
        }
        Ok(())
    }

    pub fn reset_context(&mut self) -> Result<(), String> {
        self.clear_composition();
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
        }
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
        if !self.raw_keys.is_empty() {
            let complete_pairs = (self.raw_keys.len() / 2) * 2;
            if complete_pairs >= 2 {
                if let Some(top) = self.candidates.first() {
                    preedit.push_str(&top.text);
                }
            }
            if complete_pairs < self.raw_keys.len() {
                preedit.push_str(&self.raw_keys[complete_pairs..]);
            }
        }

        let display_raw = if locked_t.is_empty() {
            self.raw_keys.clone()
        } else if self.raw_keys.is_empty() {
            locked_t
        } else {
            format!("{locked_t}·{}", self.raw_keys)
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

    fn refresh_candidates(&mut self) {
        let even_len = (self.raw_keys.len() / 2) * 2;
        if even_len == 0 {
            self.candidates.clear();
            self.single_char_start_idx = 0;
            self.page = 0;
            self.highlighted = 0;
            return;
        }
        let n_syl = even_len / 2;
        let slice = &self.raw_keys[..even_len];
        let locked_txt = self.locked_text();
        let top_k = if n_syl == 1 {
            usize::MAX
        } else {
            5
        };

        let decoded = self
            .rolling
            .decode_progressive_with_locked(
                &locked_txt,
                slice,
                self.beam_size,
                top_k,
                self.typo_tolerance,
                true,
                n_syl >= 2,
                Some(&self.memory),
            )
            .unwrap_or_default();

        let mut assembled: Vec<SessionCandidate> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        // 1. Full remaining phrase candidates
        for c in decoded.full {
            if seen.insert(c.text.clone()) {
                assembled.push(SessionCandidate {
                    text: c.text,
                    score: c.score,
                    is_rare_fallback: c.is_rare_fallback,
                    consumed_keys: even_len,
                });
            }
        }

        // 2. If >= 3 syllables remain, add Top-3 2-syllable prefix candidates
        if n_syl >= 3 {
            for c in decoded.prefix2 {
                if seen.insert(c.text.clone()) {
                    assembled.push(SessionCandidate {
                        text: c.text,
                        score: c.score,
                        is_rare_fallback: c.is_rare_fallback,
                        consumed_keys: 4,
                    });
                }
            }
        }

        // 3. If >= 2 syllables remain, append ALL 1st-syllable single-char candidates + rare Hanzi
        if n_syl >= 2 {
            self.single_char_start_idx = assembled.len();
            for c in decoded.prefix1 {
                if seen.insert(c.text.clone()) {
                    assembled.push(SessionCandidate {
                        text: c.text,
                        score: c.score,
                        is_rare_fallback: c.is_rare_fallback,
                        consumed_keys: 2,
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

    fn commit_candidate_at(&mut self, abs_idx: usize, trailing: &str) -> bool {
        let Some(cand) = self.candidates.get(abs_idx).cloned() else {
            return false;
        };
        let even_len = (self.raw_keys.len() / 2) * 2;

        // Progressive prefix selection: lock segment and re-decode remaining keys!
        if cand.consumed_keys < even_len {
            let locked_k = self.raw_keys[..cand.consumed_keys].to_string();
            self.locked_segments.push((locked_k, cand.text));
            self.raw_keys = self.raw_keys[cand.consumed_keys..].to_string();
            self.refresh_candidates();
            return true;
        }

        // Final segment selected: assemble locked_segments + final choice + trailing
        let mut full_keys = self.locked_keys();
        full_keys.push_str(&self.raw_keys[..even_len]);

        let mut full_text = self.locked_text();
        full_text.push_str(&cand.text);

        // Auto-learn multi-step progressive selections OR corrections (#2-#5)
        if (!self.locked_segments.is_empty() || abs_idx > 0)
            && even_len == self.raw_keys.len()
            && full_keys.len() >= 2
        {
            self.memory.record(&full_keys, &full_text);
        }

        if even_len < self.raw_keys.len() {
            full_text.push_str(&self.raw_keys[even_len..]);
        }
        full_text.push_str(trailing);

        let _ = self.rolling.commit(&full_text);
        self.pending_commit = Some(full_text);
        self.clear_composition();
        true
    }

    fn raw_full_keys(&self) -> String {
        let mut out = self.locked_keys();
        out.push_str(&self.raw_keys);
        out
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
                let _ = self.rolling.commit(&raw);
                self.pending_commit = Some(raw);
                self.clear_composition();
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
                self.refresh_candidates();
                return true;
            }
            if let Some((prev_keys, _)) = self.locked_segments.pop() {
                self.raw_keys = prev_keys;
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
            return true;
        }

        // Escape
        if key == KEY_ESCAPE || key == 0x1B {
            if !self.is_composing() {
                return false;
            }
            self.clear_composition();
            return true;
        }

        // PageUp / PageDown
        if key == KEY_PAGE_UP || (self.is_composing() && (key == b'-' as u32 || key == b'[' as u32)) {
            if !self.is_composing() {
                return false;
            }
            if self.page > 0 {
                self.page -= 1;
                self.highlighted = 0;
            }
            return true;
        }
        if key == KEY_PAGE_DOWN || (self.is_composing() && (key == b'=' as u32 || key == b']' as u32)) {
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
                let _ = self.rolling.commit(&raw);
                self.pending_commit = Some(raw);
                self.clear_composition();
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
                let _ = self.rolling.commit(&fallback);
                self.pending_commit = Some(fallback);
                self.clear_composition();
            }
            return true;
        }

        // Space
        if key == b' ' as u32 {
            if !self.is_composing() {
                return false;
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
                let _ = self.rolling.commit(&fallback);
                self.pending_commit = Some(fallback);
                self.clear_composition();
            }
            return true;
        }

        // Digit selection 1..=5
        if self.is_composing() && (b'1' as u32..=b'5' as u32).contains(&key) {
            let slot = (key - b'1' as u32) as usize;
            let abs_idx = self.page * self.page_size + slot;
            if self.commit_candidate_at(abs_idx, "") {
                return true;
            }
        }

        // ASCII a-z appends to Xiaohe composition
        if (b'a' as u32..=b'z' as u32).contains(&key) {
            let ch = (key as u8) as char;
            self.raw_keys.push(ch);
            if self.raw_keys.len() % 2 == 0 {
                self.refresh_candidates();
            }
            return true;
        }

        // Chinese punctuation
        if key <= 0x7F {
            if let Some(zh_p) = Self::map_zh_punct(key as u8) {
                if self.is_composing() {
                    let abs_idx = self.page * self.page_size + self.highlighted;
                    if !self.commit_candidate_at(abs_idx, zh_p) {
                        let mut fallback = self.locked_text();
                        fallback.push_str(&self.raw_keys);
                        fallback.push_str(zh_p);
                        let _ = self.rolling.commit(&fallback);
                        self.pending_commit = Some(fallback);
                        self.clear_composition();
                    }
                } else {
                    let _ = self.rolling.commit(zh_p);
                    self.pending_commit = Some(zh_p.to_string());
                }
                return true;
            }
        }

        false
    }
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
        ImeSession::new(rolling, mem, 12)
    }

    fn select_target_with_paging(ime: &mut ImeSession, target: &str) {
        // Jump to single-char page first if >= 2 syllables remain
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

        // Odd key 'y' -> composing, pending key without error
        assert!(ime.process_key(b'y' as u32, 0));
        assert_eq!(ime.get_context().raw_keys, "y");

        // Even key 'k' -> "yk" (1 syllable, includes rare Hanzi like 媖!)
        assert!(ime.process_key(b'k' as u32, 0));
        let ctx = ime.get_context();
        assert_eq!(ctx.raw_keys, "yk");
        assert!(ctx.total_candidates > 5);

        // PageDown -> moves to page 1
        assert!(ime.process_key(KEY_PAGE_DOWN, 0));
        assert_eq!(ime.get_context().page, 1);

        // Backspace -> drops 'k', back to "y"
        assert!(ime.process_key(KEY_BACKSPACE, 0));
        assert_eq!(ime.get_context().raw_keys, "y");

        // Backspace -> empty, not composing
        assert!(ime.process_key(KEY_BACKSPACE, 0));
        assert!(!ime.is_composing());
        assert!(!ime.process_key(KEY_BACKSPACE, 0));

        // Full phrase + punctuation commit: "jbtmtmqihfhc," -> "今天天氣很好，"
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

        // Type "lnyuig" all at once
        for &b in b"lnyuig" {
            assert!(ime.process_key(b as u32, 0));
        }

        // Tab jumps directly to single-char page
        assert!(ime.process_key(KEY_TAB, 0));
        assert!(ime.get_context().page >= 1);

        // 1. Pick "廖" (consumes "ln", locks "廖", leaves "yuig")
        select_target_with_paging(&mut ime, "廖");
        assert!(ime.is_composing());
        assert!(ime.take_commit().is_none());
        let ctx1 = ime.get_context();
        assert_eq!(ctx1.raw_keys, "廖·yuig");
        assert!(ctx1.preedit.starts_with("廖"));

        // Test Backspace unlocking locked segment, then re-locking cleanly
        // (Actually test unlocking in a dedicated check below so we keep flow crisp.)

        // 2. Pick "語" (consumes "yu", locks "語", leaves "ig")
        select_target_with_paging(&mut ime, "語");
        assert!(ime.is_composing());
        assert!(ime.take_commit().is_none());
        assert_eq!(ime.get_context().raw_keys, "廖語·ig");

        // 3. Pick "澄" (consumes final "ig" -> commits "廖語澄" and auto-learns "lnyuig" -> "廖語澄"!)
        select_target_with_paging(&mut ime, "澄");
        assert!(!ime.is_composing());
        assert_eq!(ime.take_commit().as_deref(), Some("廖語澄"));

        // Type "lnyuig" a second time -> "廖語澄" MUST immediately be #1 on page 0!
        for &b in b"lnyuig" {
            assert!(ime.process_key(b as u32, 0));
        }
        let ctx2 = ime.get_context();
        assert_eq!(ctx2.page, 0);
        assert_eq!(ctx2.candidates[0].0, "廖語澄");
        assert!(ime.process_key(KEY_ESCAPE, 0));

        // Verify Backspace unlocks locked segment when raw_keys becomes empty
        for &b in b"ln" {
            assert!(ime.process_key(b as u32, 0));
        }
        // Re-test with 4 keys "lnyu": lock "廖" -> raw_keys = "yu" -> Backspace x2 -> empty -> Backspace unlocks "ln"!
        for &b in b"yu" {
            assert!(ime.process_key(b as u32, 0));
        }
        select_target_with_paging(&mut ime, "廖");
        assert_eq!(ime.get_context().raw_keys, "廖·yu");
        assert!(ime.process_key(KEY_BACKSPACE, 0)); // "廖·y"
        assert!(ime.process_key(KEY_BACKSPACE, 0)); // "廖" (raw_keys empty)
        assert_eq!(ime.get_context().raw_keys, "廖");
        assert!(ime.process_key(KEY_BACKSPACE, 0)); // unlocks "ln"!
        assert_eq!(ime.get_context().raw_keys, "ln");
    }

    #[test]
    fn test_single_syllable_all_vocab_chars_and_liao_neng_xu() {
        let mut ime = make_session();

        // 1. Typing "xu" alone MUST expose EVERY main-vocab char in xiaohe_index['xu'], including "煦"!
        assert!(ime.process_key(b'x' as u32, 0));
        assert!(ime.process_key(b'u' as u32, 0));
        let expected_xu_count = ime.rolling.decoder.assets.lookup_xiaohe(*b"xu").len();
        let ctx_xu = ime.get_context();
        assert!(
            ctx_xu.total_candidates >= expected_xu_count,
            "Expected at least {expected_xu_count} candidates for 'xu', got {}",
            ctx_xu.total_candidates
        );
        select_target_with_paging(&mut ime, "煦");
        assert_eq!(ime.take_commit().as_deref(), Some("煦"));

        // 2. Typing "lnngxu" -> progressive lock "廖" -> "能" -> "煦" -> commits "廖能煦"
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

        // 3. Re-typing "lnngxu" immediately ranks "廖能煦" at #1!
        for &b in b"lnngxu" {
            assert!(ime.process_key(b as u32, 0));
        }
        let ctx_learned = ime.get_context();
        assert_eq!(ctx_learned.page, 0);
        assert_eq!(ctx_learned.candidates[0].0, "廖能煦");
    }
}
