//! Constrained Beam Search decoder (with Xiaohe priors, Rime phrase cohesion, FastMemory, and 128-256 rolling context).

use std::collections::HashMap;
use std::sync::Arc;

use crate::boshiamy::{segment_boshiamy, BoshiamyIndex};
use crate::format::RmxAssets;
use crate::memory::FastMemory;
use crate::model::{KvCache, RimexEngine, Workspace};
use crate::shuangpin::{get_adjacent_key_variants, segment_xiaohe};

#[derive(Debug, Clone)]
pub struct Candidate {
    pub text: String,
    pub score: f32,
    pub token_ids: Vec<usize>,
    pub is_rare_fallback: bool,
}

#[derive(Debug, Clone, Default)]
pub struct DecodeWithPrefixes {
    pub full: Vec<Candidate>,
    /// Top-3 candidates covering the first `k` positions, for `k = 2..=n-1`
    /// (`prefixes[k - 2]`). Lets a wrong middle syllable be fixed by picking
    /// a corrected prefix instead of locking syllables one by one.
    pub prefixes: Vec<Vec<Candidate>>,
    pub prefix1: Vec<Candidate>,
}

pub struct BeamSearchDecoder {
    pub engine: Arc<RimexEngine>,
    pub assets: Arc<RmxAssets>,
    pub pref_biases: HashMap<usize, f32>,
    pub prior_weight: f32,
    pub lexicon_weight: f32,
    pub tone_fuzzy: bool,
    pub tone_mismatch_penalty: f32,
    /// Optional Boshiamy golden-core index (loaded from a TSV table file).
    pub boshiamy: Option<Arc<BoshiamyIndex>>,
}

impl BeamSearchDecoder {
    pub fn new(
        engine: Arc<RimexEngine>,
        assets: Arc<RmxAssets>,
        prior_weight: f32,
        lexicon_weight: f32,
    ) -> Self {
        Self {
            engine,
            assets,
            pref_biases: HashMap::new(),
            prior_weight,
            lexicon_weight,
            tone_fuzzy: false,
            tone_mismatch_penalty: -3.5,
            boshiamy: None,
        }
    }

    pub fn set_boshiamy_index(&mut self, index: Arc<BoshiamyIndex>) {
        self.boshiamy = Some(index);
    }

    pub fn set_preference(&mut self, ch: &str, bias: f32) {
        if let Some(&tid) = self.assets.token_to_id.get(ch) {
            if tid != self.assets.unk_id {
                if bias == 0.0 {
                    self.pref_biases.remove(&tid);
                } else {
                    self.pref_biases.insert(tid, bias);
                }
            }
        }
    }

    pub fn clear_preferences(&mut self) {
        self.pref_biases.clear();
    }

    fn get_syllable_candidates_with_tone(
        &self,
        syllable: [u8; 2],
        tone: u8,
        typo_tolerance: bool,
    ) -> Vec<(usize, f32)> {
        if (1..=5).contains(&tone) {
            let toned_tids = self.assets.lookup_toned(syllable, tone);
            if !toned_tids.is_empty() {
                let exact = self.assets.lookup_xiaohe(syllable);
                let mut out = Vec::with_capacity(if self.tone_fuzzy {
                    exact.len().max(toned_tids.len())
                } else {
                    toned_tids.len()
                });
                let mut seen: HashMap<usize, ()> = HashMap::with_capacity(toned_tids.len());
                for &tid_u16 in toned_tids {
                    let tid = tid_u16 as usize;
                    if seen.insert(tid, ()).is_some() {
                        continue;
                    }
                    let raw_prior = exact
                        .iter()
                        .find(|e| e.token_id == tid_u16)
                        .map(|e| e.prior)
                        .unwrap_or(0.0);
                    let prior = if self.prior_weight != 0.0 {
                        self.prior_weight * raw_prior
                    } else {
                        0.0
                    };
                    let pref = self.pref_biases.get(&tid).copied().unwrap_or(0.0);
                    out.push((tid, prior + pref));
                }
                if self.tone_fuzzy {
                    for entry in exact {
                        let tid = entry.token_id as usize;
                        if seen.contains_key(&tid) {
                            continue;
                        }
                        let prior = if self.prior_weight != 0.0 {
                            self.prior_weight * entry.prior
                        } else {
                            0.0
                        };
                        let pref = self.pref_biases.get(&tid).copied().unwrap_or(0.0);
                        out.push((tid, self.tone_mismatch_penalty + prior + pref));
                    }
                }
                out.sort_by_key(|&(tid, _)| tid);
                return out;
            }
        }
        self.get_syllable_candidates(syllable, typo_tolerance)
    }

    fn get_syllable_candidates(&self, syllable: [u8; 2], typo_tolerance: bool) -> Vec<(usize, f32)> {
        let exact = self.assets.lookup_xiaohe(syllable);
        let mut out: Vec<(usize, f32)> = Vec::with_capacity(exact.len().max(16));
        let mut seen: HashMap<usize, (f32, f32)> = HashMap::new();

        for entry in exact {
            let tid = entry.token_id as usize;
            let prior = if self.prior_weight != 0.0 {
                self.prior_weight * entry.prior
            } else {
                0.0
            };
            seen.insert(tid, (0.0, prior));
        }

        if typo_tolerance || exact.is_empty() {
            for (var_code, typo_pen) in get_adjacent_key_variants(syllable) {
                for entry in self.assets.lookup_xiaohe(var_code) {
                    let tid = entry.token_id as usize;
                    let prior = if self.prior_weight != 0.0 {
                        self.prior_weight * entry.prior
                    } else {
                        0.0
                    };
                    match seen.get(&tid) {
                        Some(&(prev_pen, _)) if typo_pen <= prev_pen => {}
                        _ => {
                            seen.insert(tid, (typo_pen, prior));
                        }
                    }
                }
            }
        }

        for (tid, (pen, prior)) in seen {
            let pref = self.pref_biases.get(&tid).copied().unwrap_or(0.0);
            out.push((tid, pen + prior + pref));
        }
        out.sort_by_key(|&(tid, _)| tid);
        out
    }

    fn score_phrase_from_kv(
        &self,
        token_ids: &[usize],
        init_logits: &[f32],
        init_kv: &KvCache,
        ws: &mut Workspace,
    ) -> Result<f32, String> {
        if token_ids.is_empty() {
            return Ok(0.0);
        }
        let vocab = self.engine.cfg().vocab_size;
        let mut log_probs = vec![0.0f32; vocab];
        log_softmax_row(init_logits, &mut log_probs);
        let mut score = log_probs[token_ids[0]] + self.pref_biases.get(&token_ids[0]).copied().unwrap_or(0.0);
        if token_ids.len() == 1 {
            return Ok(score);
        }

        let mut tmp_kv = KvCache::new(self.engine.cfg(), 1);
        tmp_kv.clone_from_other(init_kv);
        for (idx, &prev_tid) in token_ids[..token_ids.len() - 1].iter().enumerate() {
            self.engine
                .forward_step(&[prev_tid], 1, 1, &mut tmp_kv, ws)?;
            log_softmax_row(&ws.logits[..vocab], &mut log_probs);
            let next_tid = token_ids[idx + 1];
            score += log_probs[next_tid] + self.pref_biases.get(&next_tid).copied().unwrap_or(0.0);
        }
        Ok(score)
    }

    /// Build one candidate list per Xiaohe syllable (with tone handling and
    /// QWERTY typo tolerance baked in). The beam core only sees these lists.
    pub fn positions_for_syllables(
        &self,
        syllables: &[[u8; 2]],
        tones: Option<&[u8]>,
        typo_tolerance: bool,
    ) -> Vec<Vec<(usize, f32)>> {
        syllables
            .iter()
            .enumerate()
            .map(|(i, &syl)| {
                let tone = tones.and_then(|t| t.get(i).copied()).unwrap_or(0);
                self.get_syllable_candidates_with_tone(syl, tone, typo_tolerance)
            })
            .collect()
    }

    /// Fast path for all-singleton position lists: assemble the unique
    /// candidate text directly (no beam forward steps). `collect_prefixes`
    /// yields the first-char (and, when `positions.len() >= 3`, first-two-chars)
    /// prefix candidates with first-token scores.
    #[allow(clippy::too_many_arguments)]
    fn decode_singleton_positions(
        &self,
        positions: &[Vec<(usize, f32)>],
        memory_key: &str,
        rare_code: Option<[u8; 2]>,
        init_logits: &[f32],
        init_kv: &KvCache,
        top_k: usize,
        include_rare_on_single: bool,
        collect_prefixes: bool,
        memory: Option<&FastMemory>,
        ws: &mut Workspace,
    ) -> Result<DecodeWithPrefixes, String> {
        let vocab = self.engine.cfg().vocab_size;
        let mut log_probs = vec![0.0f32; vocab];
        log_softmax_row(init_logits, &mut log_probs);
        let tids: Vec<usize> = positions.iter().map(|p| p[0].0).collect();
        let (first_tid, first_bias) = positions[0][0];
        let score0 = log_probs[first_tid] + first_bias;
        let text: String = tids.iter().map(|&t| self.assets.vocab[t].as_str()).collect();

        let mut prefix1: Vec<Candidate> = Vec::new();
        if collect_prefixes && positions.len() >= 2 {
            prefix1.push(Candidate {
                text: self.assets.vocab[first_tid].clone(),
                score: score0,
                token_ids: vec![first_tid],
                is_rare_fallback: false,
            });
        }
        let mut prefixes: Vec<Vec<Candidate>> = Vec::new();
        if collect_prefixes && positions.len() >= 3 {
            for k in 2..positions.len() {
                let text: String = tids[..k]
                    .iter()
                    .map(|&t| self.assets.vocab[t].as_str())
                    .collect();
                prefixes.push(vec![Candidate {
                    text,
                    score: score0,
                    token_ids: tids[..k].to_vec(),
                    is_rare_fallback: false,
                }]);
            }
        }

        let mut candidates = vec![Candidate {
            text,
            score: score0,
            token_ids: tids,
            is_rare_fallback: false,
        }];

        if let Some(mem) = memory {
            let top1_base = candidates.first().map(|c| c.score).unwrap_or(-15.0);
            for (phrase, boost) in mem.lookup(memory_key) {
                if let Some(existing) = candidates.iter_mut().find(|c| c.text == phrase) {
                    existing.score += boost;
                } else {
                    let toks = self.assets.encode_text(&phrase);
                    let valid_toks = !toks.is_empty()
                        && !toks.contains(&self.assets.unk_id)
                        && init_kv.seq_len + toks.len() <= self.engine.cfg().max_seq_len;
                    let lm_sc = if valid_toks {
                        self.score_phrase_from_kv(&toks, init_logits, init_kv, ws)
                            .unwrap_or(top1_base)
                    } else {
                        top1_base
                    };
                    candidates.push(Candidate {
                        text: phrase,
                        score: lm_sc + boost,
                        token_ids: toks,
                        is_rare_fallback: false,
                    });
                }
            }
            candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        }

        if candidates.len() > top_k && !(include_rare_on_single && positions.len() == 1) {
            candidates.truncate(top_k);
        }

        if include_rare_on_single && positions.len() == 1 {
            if let Some(rc) = rare_code {
                let rare_str = self.assets.lookup_rare_hanzi_str(rc);
                if !rare_str.is_empty() {
                    let min_sc = candidates.last().map(|c| c.score).unwrap_or(-20.0);
                    let mut buf = [0u8; 4];
                    for (idx, ch) in rare_str.chars().enumerate() {
                        let s: &str = ch.encode_utf8(&mut buf);
                        if candidates.iter().any(|c| c.text == s) {
                            continue;
                        }
                        candidates.push(Candidate {
                            text: s.to_string(),
                            score: min_sc - 1.0 - (idx as f32) * 0.001,
                            token_ids: Vec::new(),
                            is_rare_fallback: true,
                        });
                    }
                }
            }
        }

        Ok(DecodeWithPrefixes {
            full: candidates,
            prefixes,
            prefix1,
        })
    }

    /// Build one candidate list per Boshiamy code from the golden-core index.
    /// Typo tolerance is intentionally unsupported for Boshiamy in v1.
    pub fn positions_for_boshiamy(&self, codes: &[String]) -> Vec<Vec<(usize, f32)>> {
        let Some(idx) = &self.boshiamy else {
            return vec![Vec::new(); codes.len()];
        };
        codes
            .iter()
            .map(|code| {
                idx.lookup(code)
                    .iter()
                    .map(|&tid| {
                        (
                            tid,
                            self.pref_biases.get(&tid).copied().unwrap_or(0.0),
                        )
                    })
                    .collect()
            })
            .collect()
    }

    pub fn decode_from_kv(
        &self,
        syllables: &[[u8; 2]],
        init_logits: &[f32],
        init_kv: &KvCache,
        beam_size: usize,
        top_k: usize,
        typo_tolerance: bool,
        include_rare_on_single: bool,
        memory: Option<&FastMemory>,
        ws: &mut Workspace,
    ) -> Result<Vec<Candidate>, String> {
        let res = self.decode_from_kv_progressive(
            syllables,
            None,
            init_logits,
            init_kv,
            beam_size,
            top_k,
            typo_tolerance,
            include_rare_on_single,
            false,
            memory,
            ws,
        )?;
        Ok(res.full)
    }

    pub fn decode_from_kv_progressive(
        &self,
        syllables: &[[u8; 2]],
        tones: Option<&[u8]>,
        init_logits: &[f32],
        init_kv: &KvCache,
        beam_size: usize,
        top_k: usize,
        typo_tolerance: bool,
        include_rare_on_single: bool,
        collect_prefixes: bool,
        memory: Option<&FastMemory>,
        ws: &mut Workspace,
    ) -> Result<DecodeWithPrefixes, String> {
        let positions = self.positions_for_syllables(syllables, tones, typo_tolerance);
        let mut memory_key = String::with_capacity(syllables.len() * 2);
        for syl in syllables {
            memory_key.push(syl[0] as char);
            memory_key.push(syl[1] as char);
        }
        self.decode_from_kv_positions(
            &positions,
            &memory_key,
            syllables.first().copied(),
            init_logits,
            init_kv,
            beam_size,
            top_k,
            include_rare_on_single,
            collect_prefixes,
            memory,
            ws,
        )
    }

    /// Beam-search core over pre-built per-position candidate lists.
    /// `memory_key` is the FastMemory lookup key for the current positions;
    /// `rare_code` enables the Xiaohe rare-Hanzi fallback for the first
    /// position (only set for Xiaohe-family schemes).
    pub fn decode_from_kv_positions(
        &self,
        positions: &[Vec<(usize, f32)>],
        memory_key: &str,
        rare_code: Option<[u8; 2]>,
        init_logits: &[f32],
        init_kv: &KvCache,
        beam_size: usize,
        top_k: usize,
        include_rare_on_single: bool,
        collect_prefixes: bool,
        memory: Option<&FastMemory>,
        ws: &mut Workspace,
    ) -> Result<DecodeWithPrefixes, String> {
        if positions.is_empty() {
            return Ok(DecodeWithPrefixes::default());
        }
        let vocab = self.engine.cfg().vocab_size;
        let cands0: &[(usize, f32)] = &positions[0];
        if cands0.is_empty() {
            return Ok(DecodeWithPrefixes::default());
        }

        // Fast path: every position has exactly one candidate (e.g. the
        // 1:1 Boshiamy golden core) - there is nothing for the beam to rank,
        // so assemble directly from the init logits and skip the beam.
        // The full candidate score is the first-token logprob + bias (the
        // other positions are forced); FastMemory injection and the rare
        // fallback below mirror the general path.
        if positions.iter().all(|p| p.len() == 1) {
            return self.decode_singleton_positions(
                positions,
                memory_key,
                rare_code,
                init_logits,
                init_kv,
                top_k,
                include_rare_on_single,
                collect_prefixes,
                memory,
                ws,
            );
        }

        let mut log_probs_buf = vec![0.0f32; beam_size.max(1) * vocab];
        log_softmax_row(init_logits, &mut log_probs_buf[..vocab]);

        let mut scored0: Vec<(usize, f32)> = cands0
            .iter()
            .map(|&(tid, bias)| (tid, log_probs_buf[tid] + bias))
            .collect();
        scored0.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Harvest all step-0 single-char candidates + rare Hanzi fallback without extra model work.
        let mut prefix1: Vec<Candidate> = Vec::new();
        if collect_prefixes && positions.len() >= 2 {
            prefix1.reserve(scored0.len() + 32);
            for &(tid, sc) in &scored0 {
                prefix1.push(Candidate {
                    text: self.assets.vocab[tid].clone(),
                    score: sc,
                    token_ids: vec![tid],
                    is_rare_fallback: false,
                });
            }
            if let Some(rc) = rare_code {
                let rare_str = self.assets.lookup_rare_hanzi_str(rc);
                if !rare_str.is_empty() {
                let min_sc = prefix1.last().map(|c| c.score).unwrap_or(-20.0);
                let mut buf = [0u8; 4];
                for (idx, ch) in rare_str.chars().enumerate() {
                    let s: &str = ch.encode_utf8(&mut buf);
                    if prefix1.iter().any(|c| c.text == s) {
                        continue;
                    }
                    prefix1.push(Candidate {
                        text: s.to_string(),
                        score: min_sc - 1.0 - (idx as f32) * 0.001,
                        token_ids: Vec::new(),
                        is_rare_fallback: true,
                    });
                }
                }
            }
        }
        let mut prefixes: Vec<Vec<Candidate>> = Vec::new();

        let k0 = beam_size.min(scored0.len());
        let mut beam_scores: Vec<f32> = scored0[..k0].iter().map(|x| x.1).collect();
        let mut selected_ids: Vec<usize> = scored0[..k0].iter().map(|x| x.0).collect();
        let mut beam_tokens: Vec<Vec<usize>> = selected_ids.iter().map(|&tid| vec![tid]).collect();
        let mut beam_texts: Vec<String> = selected_ids
            .iter()
            .map(|&tid| self.assets.vocab[tid].clone())
            .collect();

        if positions.len() > 1 {
            let mut beam_kv = KvCache::new(self.engine.cfg(), beam_size.max(1));
            beam_kv.clone_from_other(init_kv);
            beam_kv.replicate_beam0(k0);
            self.engine
                .forward_step(&selected_ids, k0, 1, &mut beam_kv, ws)?;

            let mut key_buf = String::with_capacity(32);
            let mut flat_scores: Vec<(usize, usize, f32)> = Vec::with_capacity(beam_size * 64);

            for step_idx in 1..positions.len() {
                let cands: &[(usize, f32)] = &positions[step_idx];
                if cands.is_empty() {
                    return Ok(DecodeWithPrefixes {
                        full: Vec::new(),
                        prefixes,
                        prefix1,
                    });
                }
                let cur_b = beam_scores.len();
                for b in 0..cur_b {
                    log_softmax_row(
                        &ws.logits[b * vocab..(b + 1) * vocab],
                        &mut log_probs_buf[b * vocab..(b + 1) * vocab],
                    );
                }

                flat_scores.clear();
                let use_lex = self.lexicon_weight != 0.0 && self.assets.phrase_count() > 0;
                for (b, cur_text) in beam_texts.iter().enumerate() {
                    let lp_row = &log_probs_buf[b * vocab..(b + 1) * vocab];
                    let prev_sc = beam_scores[b];
                    let chars_vec: Vec<char> = if use_lex {
                        cur_text.chars().collect()
                    } else {
                        Vec::new()
                    };
                    let t_len = chars_vec.len();

                    for (c_idx, &(tid, bias)) in cands.iter().enumerate() {
                        let mut total = prev_sc + lp_row[tid] + bias;
                        if use_lex && t_len > 0 {
                            let ch_str = &self.assets.vocab[tid];
                            let mut lex_bonus = 0.0f32;
                            for suffix_len in [3usize, 2, 1] {
                                if t_len >= suffix_len {
                                    key_buf.clear();
                                    for &c in &chars_vec[t_len - suffix_len..] {
                                        key_buf.push(c);
                                    }
                                    key_buf.push_str(ch_str);
                                    if let Some(w) = self.assets.lookup_phrase_bytes(key_buf.as_bytes()) {
                                        let mult = match suffix_len {
                                            3 => 1.30,
                                            2 => 1.15,
                                            _ => 1.00,
                                        };
                                        lex_bonus = self.lexicon_weight * w * mult;
                                        break;
                                    }
                                }
                            }
                            total += lex_bonus;
                        }
                        flat_scores.push((b, c_idx, total));
                    }
                }

                flat_scores.sort_by(|a, b| {
                    b.2.total_cmp(&a.2)
                        .then_with(|| a.0.cmp(&b.0))
                        .then_with(|| a.1.cmp(&b.1))
                });

                let k_next = beam_size.min(flat_scores.len());
                let mut next_beam_indices = Vec::with_capacity(k_next);
                let mut next_selected_ids = Vec::with_capacity(k_next);
                let mut next_scores = Vec::with_capacity(k_next);
                let mut next_tokens = Vec::with_capacity(k_next);
                let mut next_texts = Vec::with_capacity(k_next);

                for &(b_idx, c_idx, sc) in &flat_scores[..k_next] {
                    let tid = cands[c_idx].0;
                    next_beam_indices.push(b_idx);
                    next_selected_ids.push(tid);
                    next_scores.push(sc);
                    let mut toks = beam_tokens[b_idx].clone();
                    toks.push(tid);
                    next_tokens.push(toks);
                    let mut txt = beam_texts[b_idx].clone();
                    txt.push_str(&self.assets.vocab[tid]);
                    next_texts.push(txt);
                }

                beam_scores = next_scores;
                selected_ids = next_selected_ids;
                beam_tokens = next_tokens;
                beam_texts = next_texts;

                if collect_prefixes && step_idx + 1 < positions.len() {
                    let mut group = Vec::with_capacity(3);
                    for i in 0..beam_texts.len().min(3) {
                        group.push(Candidate {
                            text: beam_texts[i].clone(),
                            score: beam_scores[i],
                            token_ids: beam_tokens[i].clone(),
                            is_rare_fallback: false,
                        });
                    }
                    prefixes.push(group);
                }

                if step_idx + 1 == positions.len() {
                    break;
                }

                beam_kv.gather_beams(&next_beam_indices);
                self.engine
                    .forward_step(&selected_ids, k_next, 1, &mut beam_kv, ws)?;
            }
        }

        let mut candidates: Vec<Candidate> = if positions.len() == 1 {
            // Keep ALL main-vocab candidates for 1-syllable queries (truncated by `top_k` below only if !include_rare_on_single).
            scored0
                .iter()
                .map(|&(tid, score)| Candidate {
                    text: self.assets.vocab[tid].clone(),
                    score,
                    token_ids: vec![tid],
                    is_rare_fallback: false,
                })
                .collect()
        } else {
            beam_texts
                .into_iter()
                .zip(beam_tokens)
                .zip(beam_scores)
                .map(|((text, token_ids), score)| Candidate {
                    text,
                    score,
                    token_ids,
                    is_rare_fallback: false,
                })
                .collect()
        };

        // FastMemory injection/boost
        if let Some(mem) = memory {
            let hits = mem.lookup(memory_key);
            if !hits.is_empty() {
                let top1_base = candidates.first().map(|c| c.score).unwrap_or(-15.0);
                for (phrase, boost) in hits {
                    if let Some(existing) = candidates.iter_mut().find(|c| c.text == phrase) {
                        existing.score += boost;
                    } else {
                        let toks = self.assets.encode_text(&phrase);
                        let valid_toks = !toks.is_empty()
                            && !toks.contains(&self.assets.unk_id)
                            && init_kv.seq_len + toks.len() <= self.engine.cfg().max_seq_len;
                        let lm_sc = if valid_toks {
                            self.score_phrase_from_kv(&toks, init_logits, init_kv, ws)
                                .unwrap_or(top1_base)
                        } else {
                            top1_base
                        };
                        candidates.push(Candidate {
                            text: phrase,
                            score: lm_sc + boost,
                            token_ids: toks,
                            is_rare_fallback: false,
                        });
                    }
                }
                candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }

        if candidates.len() > top_k && !(include_rare_on_single && positions.len() == 1) {
            candidates.truncate(top_k);
        }

        // Single-syllable rare-Hanzi fallback appended AFTER AI-ranked candidates.
        if include_rare_on_single && positions.len() == 1 {
            if let Some(rc) = rare_code {
                let rare_str = self.assets.lookup_rare_hanzi_str(rc);
                if !rare_str.is_empty() {
                let min_sc = candidates.last().map(|c| c.score).unwrap_or(-20.0);
                let mut buf = [0u8; 4];
                for (idx, ch) in rare_str.chars().enumerate() {
                    let s: &str = ch.encode_utf8(&mut buf);
                    if candidates.iter().any(|c| c.text == s) {
                        continue;
                    }
                    candidates.push(Candidate {
                        text: s.to_string(),
                        score: min_sc - 1.0 - (idx as f32) * 0.001,
                        token_ids: Vec::new(),
                        is_rare_fallback: true,
                    });
                }
                }
            }
        }

        Ok(DecodeWithPrefixes {
            full: candidates,
            prefixes,
            prefix1,
        })
    }

    pub fn decode_syllables(
        &self,
        syllables: &[[u8; 2]],
        tones: Option<&[u8]>,
        context_text: &str,
        beam_size: usize,
        top_k: usize,
        typo_tolerance: bool,
        include_rare_on_single: bool,
        memory: Option<&FastMemory>,
    ) -> Result<Vec<Candidate>, String> {
        if syllables.is_empty() {
            return Ok(Vec::new());
        }
        let max_seq = self.engine.cfg().max_seq_len;
        if syllables.len() >= max_seq {
            return Err(format!("Input syllables ({}) exceed max_seq_len ({})", syllables.len(), max_seq - 1));
        }
        let max_ctx = max_seq - 1 - syllables.len();
        let mut ctx_ids = if context_text.is_empty() {
            Vec::new()
        } else {
            self.assets.encode_text(context_text)
        };
        if ctx_ids.len() > max_ctx {
            let skip = ctx_ids.len() - max_ctx;
            ctx_ids = ctx_ids[skip..].to_vec();
        }

        let mut prefix = Vec::with_capacity(1 + ctx_ids.len());
        prefix.push(self.assets.bos_id);
        prefix.extend_from_slice(&ctx_ids);

        let mut kv = KvCache::new(self.engine.cfg(), 1);
        let mut ws = Workspace::new(self.engine.cfg(), max_seq, beam_size.max(1));
        self.engine
            .forward_step(&prefix, 1, prefix.len(), &mut kv, &mut ws)?;
        let init_logits = ws.logits[..self.engine.cfg().vocab_size].to_vec();

        Ok(self
            .decode_from_kv_progressive(
                syllables,
                tones,
                &init_logits,
                &kv,
                beam_size,
                top_k,
                typo_tolerance,
                include_rare_on_single,
                false,
                memory,
                &mut ws,
            )?
            .full)
    }

    pub fn decode(
        &self,
        keys: &str,
        context_text: &str,
        beam_size: usize,
        top_k: usize,
        typo_tolerance: bool,
        include_rare_on_single: bool,
        memory: Option<&FastMemory>,
    ) -> Result<Vec<Candidate>, String> {
        let syllables = segment_xiaohe(keys)?;
        self.decode_syllables(
            &syllables,
            None,
            context_text,
            beam_size,
            top_k,
            typo_tolerance,
            include_rare_on_single,
            memory,
        )
    }

    /// Context-prefill decode over pre-built per-position candidate lists
    /// (the positions-based counterpart of [`Self::decode_syllables`]).
    pub fn decode_positions(
        &self,
        positions: &[Vec<(usize, f32)>],
        memory_key: &str,
        rare_code: Option<[u8; 2]>,
        context_text: &str,
        beam_size: usize,
        top_k: usize,
        include_rare_on_single: bool,
        memory: Option<&FastMemory>,
    ) -> Result<Vec<Candidate>, String> {
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        let max_seq = self.engine.cfg().max_seq_len;
        if positions.len() >= max_seq {
            return Err(format!(
                "Input positions ({}) exceed max_seq_len ({})",
                positions.len(),
                max_seq - 1
            ));
        }
        let max_ctx = max_seq - 1 - positions.len();
        let mut ctx_ids = if context_text.is_empty() {
            Vec::new()
        } else {
            self.assets.encode_text(context_text)
        };
        if ctx_ids.len() > max_ctx {
            let skip = ctx_ids.len() - max_ctx;
            ctx_ids = ctx_ids[skip..].to_vec();
        }

        let mut prefix = Vec::with_capacity(1 + ctx_ids.len());
        prefix.push(self.assets.bos_id);
        prefix.extend_from_slice(&ctx_ids);

        let mut kv = KvCache::new(self.engine.cfg(), 1);
        let mut ws = Workspace::new(self.engine.cfg(), max_seq, beam_size.max(1));
        self.engine
            .forward_step(&prefix, 1, prefix.len(), &mut kv, &mut ws)?;
        let init_logits = ws.logits[..self.engine.cfg().vocab_size].to_vec();

        Ok(self
            .decode_from_kv_positions(
                positions,
                memory_key,
                rare_code,
                &init_logits,
                &kv,
                beam_size,
                top_k,
                include_rare_on_single,
                false,
                memory,
                &mut ws,
            )?
            .full)
    }

    /// Decode a continuous Boshiamy keystream via the golden-core index.
    /// Typo tolerance is unsupported for Boshiamy in v1.
    pub fn decode_boshiamy(
        &self,
        keys: &str,
        context_text: &str,
        beam_size: usize,
        top_k: usize,
        _typo_tolerance: bool,
        include_rare_on_single: bool,
        memory: Option<&FastMemory>,
    ) -> Result<Vec<Candidate>, String> {
        let Some(idx) = &self.boshiamy else {
            return Err("Boshiamy table not loaded".to_string());
        };
        let Some((codes, _rem)) = segment_boshiamy(keys, idx, 1).into_iter().next() else {
            return Err(format!("Cannot segment Boshiamy keystream: {keys:?}"));
        };
        if codes.is_empty() {
            return Err(format!("No complete Boshiamy code in: {keys:?}"));
        }
        let positions = self.positions_for_boshiamy(&codes);
        let memory_key = codes.join("");
        self.decode_positions(
            &positions,
            &memory_key,
            None,
            context_text,
            beam_size,
            top_k,
            include_rare_on_single,
            memory,
        )
    }
}

pub struct RollingContextSession {
    pub decoder: BeamSearchDecoder,
    pub window_keep: usize,
    pub max_len: usize,
    pub token_ids: Vec<usize>,
    kv_cache: KvCache,
    last_logits: Vec<f32>,
    ws: Workspace,
}

impl RollingContextSession {
    pub fn new(decoder: BeamSearchDecoder, window_keep: usize) -> Result<Self, String> {
        let max_len = decoder.engine.cfg().max_seq_len;
        if window_keep == 0 || window_keep >= max_len {
            return Err(format!("window_keep ({window_keep}) must be in (0, {max_len})"));
        }
        let vocab = decoder.engine.cfg().vocab_size;
        let kv_cache = KvCache::new(decoder.engine.cfg(), 1);
        let ws = Workspace::new(decoder.engine.cfg(), max_len, 16);
        let mut sess = Self {
            decoder,
            window_keep,
            max_len,
            token_ids: Vec::new(),
            kv_cache,
            last_logits: vec![0.0; vocab],
            ws,
        };
        sess.reset_prefill(&[])?;
        Ok(sess)
    }

    pub fn context_len(&self) -> usize {
        self.token_ids.len()
    }

    pub fn context_text(&self) -> String {
        self.decoder.assets.decode_tokens(&self.token_ids)
    }

    pub fn clear(&mut self) -> Result<(), String> {
        self.reset_prefill(&[])
    }

    pub fn reset_prefill(&mut self, content_tokens: &[usize]) -> Result<(), String> {
        let max_content = self.max_len.saturating_sub(1);
        let trimmed = if content_tokens.len() > max_content {
            &content_tokens[content_tokens.len() - max_content..]
        } else {
            content_tokens
        };
        self.token_ids.clear();
        self.token_ids.extend_from_slice(trimmed);

        self.kv_cache.clear();
        let mut prefix = Vec::with_capacity(1 + self.token_ids.len());
        prefix.push(self.decoder.assets.bos_id);
        prefix.extend_from_slice(&self.token_ids);
        self.decoder
            .engine
            .forward_step(&prefix, 1, prefix.len(), &mut self.kv_cache, &mut self.ws)?;
        let vocab = self.decoder.engine.cfg().vocab_size;
        self.last_logits
            .copy_from_slice(&self.ws.logits[..vocab]);
        Ok(())
    }

    pub fn decode(
        &mut self,
        keys: &str,
        beam_size: usize,
        top_k: usize,
        typo_tolerance: bool,
        include_rare_on_single: bool,
        memory: Option<&FastMemory>,
    ) -> Result<Vec<Candidate>, String> {
        let res = self.decode_progressive_with_locked(
            "",
            keys,
            beam_size,
            top_k,
            typo_tolerance,
            include_rare_on_single,
            false,
            memory,
        )?;
        Ok(res.full)
    }

    pub fn decode_progressive_with_locked(
        &mut self,
        locked_text: &str,
        keys: &str,
        beam_size: usize,
        top_k: usize,
        typo_tolerance: bool,
        include_rare_on_single: bool,
        collect_prefixes: bool,
        memory: Option<&FastMemory>,
    ) -> Result<DecodeWithPrefixes, String> {
        let syllables = segment_xiaohe(keys)?;
        self.decode_syllables_progressive_with_locked(
            locked_text,
            &syllables,
            None,
            beam_size,
            top_k,
            typo_tolerance,
            include_rare_on_single,
            collect_prefixes,
            memory,
        )
    }

    pub fn decode_syllables_progressive_with_locked(
        &mut self,
        locked_text: &str,
        syllables: &[[u8; 2]],
        tones: Option<&[u8]>,
        beam_size: usize,
        top_k: usize,
        typo_tolerance: bool,
        include_rare_on_single: bool,
        collect_prefixes: bool,
        memory: Option<&FastMemory>,
    ) -> Result<DecodeWithPrefixes, String> {
        let positions = self.decoder.positions_for_syllables(syllables, tones, typo_tolerance);
        let mut memory_key = String::with_capacity(syllables.len() * 2);
        for syl in syllables {
            memory_key.push(syl[0] as char);
            memory_key.push(syl[1] as char);
        }
        self.decode_positions_progressive_with_locked(
            locked_text,
            &positions,
            &memory_key,
            syllables.first().copied(),
            beam_size,
            top_k,
            include_rare_on_single,
            collect_prefixes,
            memory,
        )
    }

    pub fn decode_positions_progressive_with_locked(
        &mut self,
        locked_text: &str,
        positions: &[Vec<(usize, f32)>],
        memory_key: &str,
        rare_code: Option<[u8; 2]>,
        beam_size: usize,
        top_k: usize,
        include_rare_on_single: bool,
        collect_prefixes: bool,
        memory: Option<&FastMemory>,
    ) -> Result<DecodeWithPrefixes, String> {
        if positions.is_empty() {
            return Ok(DecodeWithPrefixes::default());
        }
        if positions.len() > self.max_len - 1 {
            return Err(format!("Input positions exceed session capacity {}", self.max_len - 1));
        }

        let locked_ids = if locked_text.is_empty() {
            Vec::new()
        } else {
            self.decoder.assets.encode_text(locked_text)
        };

        if locked_ids.is_empty() {
            if 1 + self.token_ids.len() + positions.len() > self.max_len {
                let keep = self
                    .window_keep
                    .min(self.max_len.saturating_sub(1 + positions.len()));
                let start = self.token_ids.len().saturating_sub(keep);
                let slice = self.token_ids[start..].to_vec();
                self.reset_prefill(&slice)?;
            }

            return self.decoder.decode_from_kv_positions(
                positions,
                memory_key,
                rare_code,
                &self.last_logits,
                &self.kv_cache,
                beam_size,
                top_k,
                include_rare_on_single,
                collect_prefixes,
                memory,
                &mut self.ws,
            );
        }

        // Condition a temporary KV cache on rolling context + locked_ids without mutating session KV cache.
        let vocab = self.decoder.engine.cfg().vocab_size;
        let mut tmp_kv = KvCache::new(self.decoder.engine.cfg(), 1);
        let max_ctx_tokens = self
            .max_len
            .saturating_sub(1 + positions.len() + locked_ids.len());

        if self.token_ids.len() <= max_ctx_tokens {
            tmp_kv.clone_from_other(&self.kv_cache);
            self.decoder.engine.forward_step(
                &locked_ids,
                1,
                locked_ids.len(),
                &mut tmp_kv,
                &mut self.ws,
            )?;
        } else {
            let mut prefix = Vec::with_capacity(1 + max_ctx_tokens + locked_ids.len());
            prefix.push(self.decoder.assets.bos_id);
            let skip = self.token_ids.len().saturating_sub(max_ctx_tokens);
            prefix.extend_from_slice(&self.token_ids[skip..]);
            let room_left = (self.max_len - 1 - positions.len()).saturating_sub(prefix.len() - 1);
            let l_take = locked_ids.len().min(room_left);
            let l_skip = locked_ids.len() - l_take;
            prefix.extend_from_slice(&locked_ids[l_skip..]);
            self.decoder.engine.forward_step(
                &prefix,
                1,
                prefix.len(),
                &mut tmp_kv,
                &mut self.ws,
            )?;
        }

        let init_logits = self.ws.logits[..vocab].to_vec();
        self.decoder.decode_from_kv_positions(
            positions,
            memory_key,
            rare_code,
            &init_logits,
            &tmp_kv,
            beam_size,
            top_k,
            include_rare_on_single,
            collect_prefixes,
            memory,
            &mut self.ws,
        )
    }

    pub fn commit(&mut self, text: &str) -> Result<(), String> {
        let new_ids = self.decoder.assets.encode_text(text);
        if new_ids.is_empty() {
            return Ok(());
        }
        if 1 + self.token_ids.len() + new_ids.len() >= self.max_len {
            let mut combined = self.token_ids.clone();
            combined.extend_from_slice(&new_ids);
            let start = combined.len().saturating_sub(self.window_keep);
            return self.reset_prefill(&combined[start..]);
        }

        self.decoder.engine.forward_step(
            &new_ids,
            1,
            new_ids.len(),
            &mut self.kv_cache,
            &mut self.ws,
        )?;
        let vocab = self.decoder.engine.cfg().vocab_size;
        self.last_logits
            .copy_from_slice(&self.ws.logits[..vocab]);
        self.token_ids.extend_from_slice(&new_ids);
        Ok(())
    }
}

#[inline]
pub fn log_softmax_row(logits: &[f32], out: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f32;
    for &v in logits {
        sum_exp += (v - max_v).exp();
    }
    let log_z = max_v + sum_exp.ln();
    for (dst, &v) in out.iter_mut().zip(logits.iter()) {
        *dst = v - log_z;
    }
}
