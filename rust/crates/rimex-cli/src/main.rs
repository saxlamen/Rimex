//! Zero-dependency native Rust CLI for Rimex: verify, eval, and interactive type.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rimex_core::boshiamy::segment_boshiamy_best;
use rimex_core::decoder::{BeamSearchDecoder, Candidate, RollingContextSession};
use rimex_core::english::{apply_auto_space_en, apply_pangu_internal};
use rimex_core::format::{RmxAssets, RmxModelWeights};
use rimex_core::memory::FastMemory;
use rimex_core::model::{KvCache, RimexEngine, Workspace};
use rimex_core::schemes::{
    is_valid_quanpin_stream, parse_zhuyin_stream, segment_quanpin, InputScheme,
};
use rimex_core::shuangpin::is_valid_xiaohe;
use rimex_core::session::find_interleaved_split;

// ============================================================================
// Minimal zero-dependency JSON parser (RFC 8259 subset)
// ============================================================================

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            JsonVal::Num(n) if *n >= 0.0 => Some(n.round() as usize),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        let Some(b) = self.peek() else {
            return Err("Unexpected EOF in JSON".to_string());
        };
        match b {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_string()?)),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("Unexpected byte '{}' at pos {}", b as char, self.pos)),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!("Expected {:?} at pos {}", std::str::from_utf8(expected), self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("Expected '\"' at pos {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or("EOF in string escape")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // Surrogate pair
                            if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(cp) {
                                    out.push(ch);
                                }
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    _ => return Err(format!("Invalid escape \\{}", esc as char)),
                }
            } else {
                // Copy UTF-8 char slice safely
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|e| format!("Invalid UTF-8 in JSON string: {e}"))?;
                let ch = rest.chars().next().ok_or("Empty UTF-8 slice")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or("Truncated \\uXXXX escape")?;
        let s = std::str::from_utf8(slice).map_err(|e| format!("{e}"))?;
        let val = u16::from_str_radix(s, 16).map_err(|e| format!("Bad hex escape {s}: {e}"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| format!("Bad number UTF-8: {e}"))?;
        let n: f64 = s
            .parse()
            .map_err(|e| format!("Invalid JSON number '{s}': {e}"))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("Expected ',' or ']' in array, got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(pairs));
        }
        loop {
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' after key '{key}'"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            pairs.push((key, val));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(pairs));
                }
                other => return Err(format!("Expected ',' or '}}' in object, got {other:?}")),
            }
        }
    }
}

fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(input);
    p.parse_value()
}

// ============================================================================
// System diagnostics: VmRSS & binary sizes
// ============================================================================

fn read_proc_rss_mb() -> Option<f64> {
    let txt = fs::read_to_string("/proc/self/status").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb_str = rest.trim().split_whitespace().next()?;
            let kb: f64 = kb_str.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn read_proc_hwm_mb() -> Option<f64> {
    let txt = fs::read_to_string("/proc/self/status").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb_str = rest.trim().split_whitespace().next()?;
            let kb: f64 = kb_str.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

// ============================================================================
// Benchmark data + verify command
// ============================================================================

#[allow(dead_code)]
struct BenchItem {
    id: usize,
    context: String,
    target: String,
    xiaohe: String,
    zhuyin: Option<String>,
    source: String,
}

fn load_benchmark(path: &Path) -> Result<Vec<BenchItem>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read benchmark {:?}: {e}", path))?;
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let val = parse_json(line).map_err(|e| format!("Line {}: {e}", idx + 1))?;
        let id = val.get("id").and_then(|v| v.as_usize()).unwrap_or(idx);
        let context = val
            .get("context")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let target = val
            .get("target")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Missing target at line {}", idx + 1))?
            .to_string();
        let xiaohe = val
            .get("xiaohe")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Missing xiaohe at line {}", idx + 1))?
            .to_string();
        let zhuyin = val
            .get("zhuyin")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let source = val
            .get("source")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        items.push(BenchItem {
            id,
            context,
            target,
            xiaohe,
            zhuyin,
            source,
        });
    }
    Ok(items)
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let mut golden_path = PathBuf::from("exports/golden_vectors.json");
    let mut assets_path = PathBuf::from("exports/assets.rmx");
    let mut threads = 2usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--golden" if i + 1 < args.len() => {
                golden_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--assets" if i + 1 < args.len() => {
                assets_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(2);
                i += 2;
            }
            other => return Err(format!("Unknown flag for verify: {other}")),
        }
    }

    let raw = fs::read_to_string(&golden_path)
        .map_err(|e| format!("Failed to read {:?}: {e}", golden_path))?;
    let root = parse_json(&raw)?;
    let cases = root
        .get("cases")
        .and_then(|v| v.as_arr())
        .ok_or("Missing cases in golden_vectors.json")?;
    let models = root
        .get("models")
        .ok_or("Missing models in golden_vectors.json")?;

    let assets = Arc::new(RmxAssets::load_file(&assets_path)?);
    let mut all_ok = true;

    for model_key in ["rimex_8m_q8", "rimex_26m_q8"] {
        let Some(m_obj) = models.get(model_key) else {
            return Err(format!("Missing model '{model_key}' in golden_vectors.json"));
        };
        let rmx_path = m_obj
            .get("rmx_path")
            .and_then(|v| v.as_str())
            .ok_or("Missing rmx_path")?;
        let outputs = m_obj
            .get("outputs")
            .and_then(|v| v.as_arr())
            .ok_or("Missing outputs")?;

        println!("=== Verifying {model_key} ({rmx_path}) ===");
        let weights = RmxModelWeights::load_file(rmx_path)?;
        let engine = Arc::new(RimexEngine::new(weights, threads));
        let mut decoder = BeamSearchDecoder::new(
            Arc::clone(&engine),
            Arc::clone(&assets),
            0.6,
            0.4,
        );
        decoder.set_preference("喔", 2.0);

        let vocab = engine.cfg().vocab_size;
        let max_seq = engine.cfg().max_seq_len;

        for (case_val, out_val) in cases.iter().zip(outputs.iter()) {
            let cid = case_val.get("id").and_then(|v| v.as_usize()).unwrap_or(0);
            let ctx = case_val.get("context").and_then(|v| v.as_str()).unwrap_or("");
            let keys = case_val.get("keys").and_then(|v| v.as_str()).unwrap_or("");

            let prefix_ids: Vec<usize> = out_val
                .get("prefix_ids")
                .and_then(|v| v.as_arr())
                .ok_or("Missing prefix_ids")?
                .iter()
                .filter_map(|v| v.as_usize())
                .collect();
            let exp_sum = out_val.get("last_logits_sum").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let exp_l2 = out_val.get("last_logits_l2").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let exp_top5_ids: Vec<usize> = out_val
                .get("last_logits_top5_ids")
                .and_then(|v| v.as_arr())
                .ok_or("Missing last_logits_top5_ids")?
                .iter()
                .filter_map(|v| v.as_usize())
                .collect();
            let exp_cands = out_val
                .get("top5_candidates")
                .and_then(|v| v.as_arr())
                .ok_or("Missing top5_candidates")?;

            // Forward check
            let mut kv = KvCache::new(engine.cfg(), 1);
            let mut ws = Workspace::new(engine.cfg(), max_seq, 1);
            engine.forward_step(&prefix_ids, 1, prefix_ids.len(), &mut kv, &mut ws)?;
            let logits = &ws.logits[..vocab];
            let got_sum: f64 = logits.iter().map(|&x| x as f64).sum();
            let got_l2: f64 = logits.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let got_top5_ids: Vec<usize> = ranked[..5].iter().map(|x| x.0).collect();

            let sum_diff = (got_sum - exp_sum).abs();
            let l2_diff = (got_l2 - exp_l2).abs();
            let ids_match = got_top5_ids == exp_top5_ids;

            // Beam search check
            let got_cands = decoder.decode(keys, ctx, 12, 5, false, false, None)?;
            let mut texts_match = got_cands.len() == exp_cands.len();
            let mut max_score_diff = 0.0f64;
            for (g, e) in got_cands.iter().zip(exp_cands.iter()) {
                let e_text = e.get("text").and_then(|v| v.as_str()).unwrap_or("");
                let e_score = e.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if g.text != e_text {
                    texts_match = false;
                }
                max_score_diff = max_score_diff.max((g.score as f64 - e_score).abs());
            }

            let case_ok = sum_diff < 5e-2 && l2_diff < 5e-3 && ids_match && texts_match && max_score_diff < 1e-3;
            if !case_ok {
                all_ok = false;
            }
            println!(
                "  case {cid} ({keys}): sum_diff={sum_diff:.4} l2_diff={l2_diff:.5} top5_ids_match={ids_match} top5_texts_match={texts_match} max_score_diff={max_score_diff:.5} -> {}",
                if case_ok { "PASS" } else { "FAIL" }
            );
            if !case_ok {
                let got_texts: Vec<&str> = got_cands.iter().map(|c| c.text.as_str()).collect();
                let exp_texts: Vec<&str> = exp_cands.iter().filter_map(|e| e.get("text").and_then(|v| v.as_str())).collect();
                println!("    got_top5_ids={got_top5_ids:?} exp={exp_top5_ids:?}");
                println!("    got_cands={got_texts:?} exp={exp_texts:?}");
            }
        }
    }

    if all_ok {
        println!("Golden vector verification PASSED for all models!");
        Ok(())
    } else {
        Err("Golden vector verification FAILED".to_string())
    }
}

struct EvalStats {
    n_items: usize,
    total_chars: usize,
    correct_chars: usize,
    top1_hits: usize,
    top5_hits: usize,
    no_ctx_items: usize,
    no_ctx_chars: usize,
    no_ctx_char_ok: usize,
    no_ctx_top1: usize,
    ctx_items: usize,
    ctx_chars: usize,
    ctx_char_ok: usize,
    ctx_top1: usize,
    total_ms: f64,
    load_ms: f64,
    by_source: BTreeMap<String, (usize, usize, usize, usize, usize)>, // (items, top1, top5, chars, char_ok)
}

fn decode_bench_item(
    decoder: &BeamSearchDecoder,
    item: &BenchItem,
    scheme: InputScheme,
    beam_size: usize,
    typo_tolerance: bool,
) -> Result<Vec<Candidate>, String> {
    match scheme {
        InputScheme::Xiaohe => {
            decoder.decode(&item.xiaohe, &item.context, beam_size, 5, typo_tolerance, false, None)
        }
        InputScheme::Zhuyin => {
            let zy = item
                .zhuyin
                .as_deref()
                .ok_or_else(|| format!("Benchmark item {} missing 'zhuyin' field", item.id))?;
            let (syls, _) = parse_zhuyin_stream(zy);
            if syls.is_empty() {
                return Err(format!("No valid Zhuyin syllables parsed for item {} ({zy})", item.id));
            }
            let codes: Vec<[u8; 2]> = syls.iter().map(|s| s.code).collect();
            let tones: Vec<u8> = syls.iter().map(|s| s.tone).collect();
            decoder.decode_syllables(
                &codes,
                Some(&tones),
                &item.context,
                beam_size,
                5,
                false,
                false,
                None,
            )
        }
        InputScheme::Quanpin => {
            let (codes, rem) = segment_quanpin(&item.xiaohe);
            if !rem.is_empty() || codes.is_empty() {
                return Err(format!("Cannot segment Quanpin for item {}", item.id));
            }
            decoder.decode_syllables(&codes, None, &item.context, beam_size, 5, false, false, None)
        }
        InputScheme::Boshiamy => Err(
            "Benchmark items carry no Boshiamy field; use --scheme xiaohe|zhuyin|quanpin for eval"
                .to_string(),
        ),
    }
}

fn eval_single_model(
    model_path: &Path,
    assets: &Arc<RmxAssets>,
    items: &[BenchItem],
    scheme: InputScheme,
    beam_size: usize,
    threads: usize,
    prior_weight: f32,
    lexicon_weight: f32,
    typo_tolerance: bool,
    tone_fuzzy: bool,
    tone_penalty: f32,
    limit: Option<usize>,
) -> Result<EvalStats, String> {
    let t_load = Instant::now();
    let weights = RmxModelWeights::load_file(model_path)?;
    let engine = Arc::new(RimexEngine::new(weights, threads));
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let mut decoder = BeamSearchDecoder::new(
        Arc::clone(&engine),
        Arc::clone(assets),
        prior_weight,
        lexicon_weight,
    );
    decoder.tone_fuzzy = tone_fuzzy;
    decoder.tone_mismatch_penalty = tone_penalty;
    for (ch, b) in [
        ("喔", 1.5),
        ("哦", -1.5),
        ("欸", 1.5),
        ("誒", -2.0),
        ("臺", -1.5),
        ("裏", -2.0),
        ("着", -2.0),
    ] {
        decoder.set_preference(ch, b);
    }

    let slice = match limit {
        Some(n) if n < items.len() => &items[..n],
        _ => items,
    };

    // Warmup 1 call so threadpool & cache pages are hot
    if let Some(first) = slice.first() {
        let _ = decode_bench_item(&decoder, first, scheme, beam_size, typo_tolerance);
    }

    let mut stats = EvalStats {
        n_items: slice.len(),
        total_chars: 0,
        correct_chars: 0,
        top1_hits: 0,
        top5_hits: 0,
        no_ctx_items: 0,
        no_ctx_chars: 0,
        no_ctx_char_ok: 0,
        no_ctx_top1: 0,
        ctx_items: 0,
        ctx_chars: 0,
        ctx_char_ok: 0,
        ctx_top1: 0,
        total_ms: 0.0,
        load_ms,
        by_source: BTreeMap::new(),
    };

    let t0 = Instant::now();
    for item in slice {
        let cands = decode_bench_item(&decoder, item, scheme, beam_size, typo_tolerance)?;
        let top1_text = cands.first().map(|c| c.text.as_str()).unwrap_or("");
        let top1_hit = top1_text == item.target;
        let top5_hit = cands.iter().any(|c| c.text == item.target);

        let t_chars: Vec<char> = item.target.chars().collect();
        let p_chars: Vec<char> = top1_text.chars().collect();
        let n_c = t_chars.len();
        let c_ok = t_chars
            .iter()
            .zip(p_chars.iter())
            .filter(|(a, b)| a == b)
            .count();

        stats.total_chars += n_c;
        stats.correct_chars += c_ok;
        if top1_hit {
            stats.top1_hits += 1;
        }
        if top5_hit {
            stats.top5_hits += 1;
        }

        if item.context.is_empty() {
            stats.no_ctx_items += 1;
            stats.no_ctx_chars += n_c;
            stats.no_ctx_char_ok += c_ok;
            if top1_hit {
                stats.no_ctx_top1 += 1;
            }
        } else {
            stats.ctx_items += 1;
            stats.ctx_chars += n_c;
            stats.ctx_char_ok += c_ok;
            if top1_hit {
                stats.ctx_top1 += 1;
            }
        }

        let entry = stats.by_source.entry(item.source.clone()).or_insert((0, 0, 0, 0, 0));
        entry.0 += 1;
        if top1_hit {
            entry.1 += 1;
        }
        if top5_hit {
            entry.2 += 1;
        }
        entry.3 += n_c;
        entry.4 += c_ok;
    }
    stats.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(stats)
}

fn print_eval_stats(label: &str, assets_load_ms: f64, st: &EvalStats) {
    let char_acc = 100.0 * (st.correct_chars as f64) / (st.total_chars.max(1) as f64);
    let top1 = 100.0 * (st.top1_hits as f64) / (st.n_items.max(1) as f64);
    let top5 = 100.0 * (st.top5_hits as f64) / (st.n_items.max(1) as f64);
    let ms_syl = st.total_ms / (st.total_chars.max(1) as f64);
    let ms_sent = st.total_ms / (st.n_items.max(1) as f64);
    let rss = read_proc_rss_mb().unwrap_or(0.0);
    let hwm = read_proc_hwm_mb().unwrap_or(0.0);

    println!("--- {label} ---");
    println!(
        "  Items: {} | Total syllables: {} | Load: {:.1} ms (model {:.1} + assets {:.1})",
        st.n_items,
        st.total_chars,
        st.load_ms + assets_load_ms,
        st.load_ms,
        assets_load_ms
    );
    println!(
        "  Char Acc: {char_acc:.2}% ({}/{}) | Top-1: {top1:.2}% ({}/{}) | Top-5: {top5:.2}% ({}/{})",
        st.correct_chars, st.total_chars, st.top1_hits, st.n_items, st.top5_hits, st.n_items
    );
    println!(
        "  Latency: {ms_syl:.3} ms/syl ({ms_sent:.2} ms/sent, total {:.1} ms) | VmRSS: {rss:.1} MB (VmHWM: {hwm:.1} MB)",
        st.total_ms
    );
    if st.no_ctx_items > 0 {
        println!(
            "  No-Context ({}): Char {:.2}% | Top-1 {:.2}%",
            st.no_ctx_items,
            100.0 * st.no_ctx_char_ok as f64 / st.no_ctx_chars.max(1) as f64,
            100.0 * st.no_ctx_top1 as f64 / st.no_ctx_items as f64
        );
    }
    if st.ctx_items > 0 {
        println!(
            "  With-Context ({}): Char {:.2}% | Top-1 {:.2}%",
            st.ctx_items,
            100.0 * st.ctx_char_ok as f64 / st.ctx_chars.max(1) as f64,
            100.0 * st.ctx_top1 as f64 / st.ctx_items as f64
        );
    }
    for (src, &(cnt, t1, t5, chs, ch_ok)) in &st.by_source {
        println!(
            "    {src:<14}: items={cnt:<3} char={:.2}% top1={:.2}% top5={:.2}%",
            100.0 * ch_ok as f64 / chs.max(1) as f64,
            100.0 * t1 as f64 / cnt.max(1) as f64,
            100.0 * t5 as f64 / cnt.max(1) as f64,
        );
    }
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let mut model_path = PathBuf::from("exports/rimex_8m_q8.rmx");
    let mut run_all = false;
    let mut threads_sweep = false;
    let mut assets_path = PathBuf::from("exports/assets.rmx");
    let mut benchmark_path = PathBuf::from("data_v2/benchmark_tw_200.jsonl");
    let mut beam_size = 14usize;
    let mut threads = 2usize;
    let mut prior_weight = 0.6f32;
    let mut lexicon_weight = 0.4f32;
    let mut typo_tolerance = false;
    let mut tone_fuzzy = false;
    let mut tone_penalty = -3.5f32;
    let mut scheme = InputScheme::Xiaohe;
    let mut limit: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--all" => {
                run_all = true;
                i += 1;
            }
            "--threads-sweep" => {
                threads_sweep = true;
                i += 1;
            }
            "--assets" if i + 1 < args.len() => {
                assets_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--benchmark" if i + 1 < args.len() => {
                benchmark_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--beam-size" if i + 1 < args.len() => {
                beam_size = args[i + 1].parse().unwrap_or(14);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(2);
                i += 2;
            }
            "--prior-weight" if i + 1 < args.len() => {
                prior_weight = args[i + 1].parse().unwrap_or(0.6);
                i += 2;
            }
            "--lexicon-weight" if i + 1 < args.len() => {
                lexicon_weight = args[i + 1].parse().unwrap_or(0.4);
                i += 2;
            }
            "--scheme" if i + 1 < args.len() => {
                scheme = InputScheme::from_str_lossy(&args[i + 1])
                    .ok_or_else(|| format!("Unknown scheme: {}", args[i + 1]))?;
                i += 2;
            }
            "--typo" => {
                typo_tolerance = true;
                i += 1;
            }
            "--tone-fuzzy" => {
                tone_fuzzy = true;
                i += 1;
            }
            "--tone-penalty" if i + 1 < args.len() => {
                tone_penalty = args[i + 1].parse().unwrap_or(-3.5);
                i += 2;
            }
            "--limit" if i + 1 < args.len() => {
                limit = args[i + 1].parse().ok();
                i += 2;
            }
            other => return Err(format!("Unknown flag for eval: {other}")),
        }
    }

    let t_assets = Instant::now();
    let assets = Arc::new(RmxAssets::load_file(&assets_path)?);
    let assets_load_ms = t_assets.elapsed().as_secs_f64() * 1000.0;
    let items = load_benchmark(&benchmark_path)?;
    println!(
        "Loaded benchmark {:?} ({} items), assets {:?} ({:.1} ms, scheme={}, tone_fuzzy={}, tone_pen={:.1}, beam={}, threads={}, prior={:.2}, lex={:.2})",
        benchmark_path, items.len(), assets_path, assets_load_ms, scheme.as_str(), tone_fuzzy, tone_penalty, beam_size, threads, prior_weight, lexicon_weight
    );

    if threads_sweep {
        for &m_path in &["exports/rimex_8m_q8.rmx", "exports/rimex_26m_q8.rmx"] {
            let p = Path::new(m_path);
            if !p.exists() {
                continue;
            }
            println!("\n=== Thread Sweep: {m_path} (limit=50) ===");
            for &th in &[1usize, 2, 4, 6] {
                let st = eval_single_model(
                    p,
                    &assets,
                    &items,
                    scheme,
                    beam_size,
                    th,
                    prior_weight,
                    lexicon_weight,
                    typo_tolerance,
                    tone_fuzzy,
                    tone_penalty,
                    Some(50),
                )?;
                let ms_syl = st.total_ms / (st.total_chars.max(1) as f64);
                println!("  threads={th}: {ms_syl:.3} ms/syl (total {:.1} ms)", st.total_ms);
            }
        }
        return Ok(());
    }

    if run_all {
        let models = [
            "exports/rimex_8m_q8.rmx",
            "exports/rimex_8m_q4.rmx",
            "exports/rimex_26m_q8.rmx",
            "exports/rimex_26m_q4.rmx",
        ];
        for m in models {
            let p = Path::new(m);
            if !p.exists() {
                println!("Skipping missing model {m}");
                continue;
            }
            let st = eval_single_model(
                p,
                &assets,
                &items,
                scheme,
                beam_size,
                threads,
                prior_weight,
                lexicon_weight,
                typo_tolerance,
                tone_fuzzy,
                tone_penalty,
                limit,
            )?;
            print_eval_stats(m, assets_load_ms, &st);
        }
    } else {
        let st = eval_single_model(
            &model_path,
            &assets,
            &items,
            scheme,
            beam_size,
            threads,
            prior_weight,
            lexicon_weight,
            typo_tolerance,
            tone_fuzzy,
            tone_penalty,
            limit,
        )?;
        print_eval_stats(&model_path.display().to_string(), assets_load_ms, &st);
    }
    Ok(())
}

// ============================================================================
// Interactive typer (`rimex-cli type`)
// ============================================================================

fn map_punct(ch: char) -> Option<&'static str> {
    match ch {
        ',' => Some("，"),
        '.' => Some("。"),
        '?' => Some("？"),
        '!' => Some("！"),
        ';' => Some("；"),
        ':' => Some("："),
        _ => None,
    }
}

fn split_clauses(line: &str) -> Vec<(String, String)> {
    let mut parts = Vec::new();
    let mut cur_keys = String::new();
    for ch in line.chars() {
        if ch.is_ascii_alphabetic() || ch == '\'' {
            cur_keys.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() {
            if !cur_keys.is_empty() {
                parts.push((std::mem::take(&mut cur_keys), String::new()));
            }
        } else if let Some(zp) = map_punct(ch) {
            parts.push((std::mem::take(&mut cur_keys), zp.to_string()));
        } else if "，。？！；：、".contains(ch) {
            let mut s = String::new();
            s.push(ch);
            parts.push((std::mem::take(&mut cur_keys), s));
        }
    }
    if !cur_keys.is_empty() {
        parts.push((cur_keys, String::new()));
    }
    parts
}

fn cmd_type(args: &[String]) -> Result<(), String> {
    let mut model_path = PathBuf::from("exports/rimex_8m_q8.rmx");
    let mut assets_path = PathBuf::from("exports/assets.rmx");
    let mut memory_path = PathBuf::from("data/user_memory.tsv");
    let mut beam_size = 14usize;
    let mut threads = 2usize;
    let mut incognito = false;
    let mut typo_tolerance = false;
    let mut tone_fuzzy = false;
    let mut tone_penalty = -3.5f32;
    let mut scheme = InputScheme::Xiaohe;
    let mut auto_space_en = true;
    let mut boshiamy_table = PathBuf::from("exports/boshiamy.tsv");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--boshiamy-table" if i + 1 < args.len() => {
                boshiamy_table = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--assets" if i + 1 < args.len() => {
                assets_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--memory" if i + 1 < args.len() => {
                memory_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--beam-size" if i + 1 < args.len() => {
                beam_size = args[i + 1].parse().unwrap_or(14);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(2);
                i += 2;
            }
            "--incognito" => {
                incognito = true;
                i += 1;
            }
            "--scheme" if i + 1 < args.len() => {
                scheme = InputScheme::from_str_lossy(&args[i + 1])
                    .ok_or_else(|| format!("Unknown scheme: {}", args[i + 1]))?;
                i += 2;
            }
            "--typo" => {
                typo_tolerance = true;
                i += 1;
            }
            "--tone-fuzzy" => {
                tone_fuzzy = true;
                i += 1;
            }
            "--tone-penalty" if i + 1 < args.len() => {
                tone_penalty = args[i + 1].parse().unwrap_or(-3.5);
                i += 2;
            }
            "--no-auto-space" => {
                auto_space_en = false;
                i += 1;
            }
            other => return Err(format!("Unknown flag for type: {other}")),
        }
    }

    let t0 = Instant::now();
    let weights = RmxModelWeights::load_file(&model_path)?;
    let assets = Arc::new(RmxAssets::load_file(&assets_path)?);
    let engine = Arc::new(RimexEngine::new(weights, threads));
    let mut decoder = BeamSearchDecoder::new(Arc::clone(&engine), Arc::clone(&assets), 0.6, 0.4);
    decoder.tone_fuzzy = tone_fuzzy;
    decoder.tone_mismatch_penalty = tone_penalty;
    for (ch, b) in [
        ("喔", 1.5),
        ("哦", -1.5),
        ("欸", 1.5),
        ("誒", -2.0),
        ("臺", -1.5),
        ("裏", -2.0),
        ("着", -2.0),
    ] {
        decoder.set_preference(ch, b);
    }
    if let Ok(idx) = rimex_core::boshiamy::BoshiamyIndex::load_file(&boshiamy_table, &assets) {
        eprintln!(
            "Loaded Boshiamy golden core: {} codes from {}",
            idx.code_count(),
            boshiamy_table.display()
        );
        decoder.set_boshiamy_index(Arc::new(idx));
    } else {
        eprintln!(
            "Warning: Boshiamy table not loaded from {} (Boshiamy mode will be inert)",
            boshiamy_table.display()
        );
    }
    let mut session = RollingContextSession::new(decoder, 128)?;
    let mut memory = FastMemory::new(Some(memory_path), incognito);

    println!(
        "Rimex Rust Typer ready in {:.1} ms (model={}, scheme={}, threads={}, beam={}, incognito={}, VmRSS={:.1} MB)",
        t0.elapsed().as_secs_f64() * 1000.0,
        model_path.display(),
        scheme.as_str(),
        threads,
        beam_size,
        incognito,
        read_proc_rss_mb().unwrap_or(0.0)
    );
    println!("Commands: <keys> | 1-5/Enter to commit | next/prev | :scheme xiaohe|boshiamy|zhuyin|quanpin | :add <keys> <phrase> | :del <phrase> | :mem | :incognito on|off | :rare <code> | :ctx | :clear | :quit");

    let mut pending_cands: Vec<Candidate> = Vec::new();
    let mut pending_keys = String::new();
    let mut pending_single_clause = false;
    let mut last_committed_char: Option<char> = None;
    let mut page = 0usize;
    let page_size = 5usize;

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("rimex> ");
        stdout.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let raw_line = line.trim_end_matches(&['\r', '\n'][..]);
        let line = if scheme == InputScheme::Zhuyin && !raw_line.trim().is_empty() && !raw_line.trim_start().starts_with(':') {
            raw_line.trim_start()
        } else {
            raw_line.trim()
        };

        if line.is_empty() {
            if let Some(first) = pending_cands.first() {
                let raw_t = first.text.clone();
                let text = if auto_space_en {
                    let spaced = apply_pangu_internal(&raw_t);
                    apply_auto_space_en(last_committed_char, &spaced)
                } else {
                    raw_t
                };
                if let Some(lc) = text.chars().last() {
                    last_committed_char = Some(lc);
                }
                session.commit(&text)?;
                println!("Committed: {text}");
                pending_cands.clear();
                pending_keys.clear();
                page = 0;
            }
            continue;
        }

        if line == ":quit" || line == ":q" {
            break;
        }
        if line == ":ctx" {
            println!("Context ({} tokens): {}", session.context_len(), session.context_text());
            continue;
        }
        if line == ":clear" {
            session.clear()?;
            pending_cands.clear();
            pending_keys.clear();
            last_committed_char = None;
            page = 0;
            println!("Context cleared.");
            continue;
        }
        if let Some(rest) = line.strip_prefix(":scheme ") {
            if let Some(next_scheme) = InputScheme::from_str_lossy(rest) {
                scheme = next_scheme;
                pending_cands.clear();
                pending_keys.clear();
                page = 0;
                println!("Switched scheme to: {}", scheme.as_str());
            } else {
                println!("Unknown scheme '{rest}' (use xiaohe, zhuyin, quanpin, or boshiamy)");
            }
            continue;
        }
        if line == ":mem" {
            let items = memory.list_all();
            if items.is_empty() {
                println!("FastMemory is empty.");
            } else {
                for (ent, boost) in items {
                    println!("  {} -> {} (count={}, boost={boost:.2})", ent.keys, ent.phrase, ent.count);
                }
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(":incognito ") {
            let on = rest.trim() == "on";
            memory.incognito = on;
            println!("Incognito mode: {on}");
            continue;
        }
        if let Some(rest) = line.strip_prefix(":add ") {
            let mut sp = rest.split_whitespace();
            if let (Some(k), Some(p)) = (sp.next(), sp.next()) {
                memory.record(k, p);
                println!("Added FastMemory: {k} -> {p}");
            } else {
                println!("Usage: :add <keys> <phrase>  (keys in the current scheme)");
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(":del ") {
            let p = rest.trim();
            if memory.delete(p) > 0 {
                println!("Deleted '{p}' from FastMemory.");
            } else {
                println!("'{p}' not found in FastMemory.");
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(":rare ") {
            let code_str = rest.trim().to_ascii_lowercase();
            let b = code_str.as_bytes();
            if b.len() == 2 && is_valid_xiaohe([b[0], b[1]]) {
                let rare = assets.lookup_rare_hanzi_str([b[0], b[1]]);
                println!("Rare Hanzi [{code_str}] ({} chars): {rare}", rare.chars().count());
            } else {
                println!("Invalid 2-letter Xiaohe code: {code_str}");
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(":pref ") {
            let mut sp = rest.split_whitespace();
            if let (Some(ch), Some(bias_s)) = (sp.next(), sp.next()) {
                if let Ok(bias) = bias_s.parse::<f32>() {
                    session.decoder.set_preference(ch, bias);
                    println!("Set preference {ch} -> {bias}");
                }
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(":typo ") {
            typo_tolerance = rest.trim() == "on";
            println!("Typo tolerance: {typo_tolerance}");
            continue;
        }

        if (line == "next" || line == "n") && !pending_cands.is_empty() {
            let max_page = pending_cands.len().saturating_sub(1) / page_size;
            if page < max_page {
                page += 1;
            }
            print_page(&pending_cands, page, page_size);
            continue;
        }
        if (line == "prev" || line == "p") && !pending_cands.is_empty() {
            if page > 0 {
                page -= 1;
            }
            print_page(&pending_cands, page, page_size);
            continue;
        }

        // Check digit selection `1-5` or `1 rest_keys`
        let first_ch = line.chars().next().unwrap_or(' ');
        if ('1'..='5').contains(&first_ch) && !pending_cands.is_empty() {
            let slot = (first_ch as usize) - ('1' as usize);
            let abs_idx = page * page_size + slot;
            if let Some(chosen) = pending_cands.get(abs_idx) {
                let chosen_text = chosen.text.clone();
                if abs_idx > 0 && pending_single_clause && !pending_keys.is_empty() {
                    memory.record(&pending_keys, &chosen_text);
                }
                let rest = line[1..].trim_start();
                // Check optional leading punctuation right after digit
                let mut trailing = String::new();
                let mut rem = rest;
                if let Some(rc) = rest.chars().next() {
                    if let Some(zp) = map_punct(rc) {
                        trailing.push_str(zp);
                        rem = rest[rc.len_utf8()..].trim_start();
                    }
                }
                let raw_commit = format!("{chosen_text}{trailing}");
                let full_commit = if auto_space_en {
                    let spaced = apply_pangu_internal(&raw_commit);
                    apply_auto_space_en(last_committed_char, &spaced)
                } else {
                    raw_commit
                };
                if let Some(lc) = full_commit.chars().last() {
                    last_committed_char = Some(lc);
                }
                session.commit(&full_commit)?;
                println!("Committed: {full_commit}");
                pending_cands.clear();
                pending_keys.clear();
                page = 0;
                if rem.is_empty() {
                    continue;
                }
                // Decode remainder
                if let Err(e) = decode_input_line(
                    rem,
                    scheme,
                    &mut session,
                    &memory,
                    beam_size,
                    typo_tolerance,
                    &mut pending_cands,
                    &mut pending_keys,
                    &mut pending_single_clause,
                    &mut page,
                    page_size,
                ) {
                    println!("Error: {e}");
                }
                continue;
            }
        }

        if let Err(e) = decode_input_line(
            line,
            scheme,
            &mut session,
            &memory,
            beam_size,
            typo_tolerance,
            &mut pending_cands,
            &mut pending_keys,
            &mut pending_single_clause,
            &mut page,
            page_size,
        ) {
            println!("Error: {e}");
        }
    }
    Ok(())
}

/// Decode an interleaved Chinese + English + Chinese stream for the CLI:
/// splits via [`find_interleaved_split`], decodes prefix and suffix with the
/// English segment as rolling context, and returns the combined candidates.
fn decode_mixed_cli(
    keys: &str,
    scheme: InputScheme,
    ctx_text: &str,
    decoder: &BeamSearchDecoder,
    memory: &FastMemory,
    beam_size: usize,
    typo_tolerance: bool,
) -> Option<(Vec<Candidate>, usize)> {
    let (pre_codes, en_text, suf_codes, _consumed) =
        find_interleaved_split(keys, scheme, &decoder.assets.english)?;

    let pre_cands = if pre_codes.is_empty() {
        Vec::new()
    } else {
        decoder
            .decode_syllables(
                &pre_codes, None, ctx_text, beam_size, 5, typo_tolerance, false, Some(memory),
            )
            .unwrap_or_default()
    };
    let (t1, s1) = pre_cands
        .first()
        .map(|c| (c.text.clone(), c.score))
        .unwrap_or_default();

    let mut locked2 = ctx_text.to_string();
    locked2.push_str(&t1);
    locked2.push_str(&en_text);
    let (t2, s2) = if suf_codes.is_empty() {
        (String::new(), 0.0f32)
    } else {
        decoder
            .decode_syllables(
                &suf_codes, None, &locked2, beam_size, 5, typo_tolerance, false, Some(memory),
            )
            .ok()
            .and_then(|c| c.into_iter().next().map(|c| (c.text, c.score)))
            .unwrap_or_default()
    };

    let mut text = t1;
    text.push_str(&en_text);
    text.push_str(&t2);
    let mut cands = vec![Candidate {
        text: text.clone(),
        score: s1 + s2,
        token_ids: Vec::new(),
        is_rare_fallback: false,
    }];
    for c in pre_cands.into_iter().take(5) {
        if c.text != text {
            cands.push(c);
        }
    }
    Some((cands, (pre_codes.len() + suf_codes.len()).max(1)))
}

fn decode_scheme_clause(
    keys: &str,
    scheme: InputScheme,
    ctx_text: &str,
    decoder: &BeamSearchDecoder,
    memory: &FastMemory,
    beam_size: usize,
    top_k: usize,
    typo_tolerance: bool,
    include_rare_on_single: bool,
) -> Result<(Vec<Candidate>, usize, bool), String> {
    match scheme {
        InputScheme::Xiaohe => {
            let even_len = (keys.len() / 2) * 2;
            let mut valid = keys.len() >= 2 && keys.len() % 2 == 0;
            let mut syls = Vec::with_capacity(even_len / 2);
            for chunk in keys.as_bytes()[..even_len].chunks_exact(2) {
                let c = [chunk[0].to_ascii_lowercase(), chunk[1].to_ascii_lowercase()];
                if !is_valid_xiaohe(c) {
                    valid = false;
                }
                syls.push(c);
            }
            if !valid && !typo_tolerance {
                if let Some((cands, n_syl)) = decode_mixed_cli(
                    keys, InputScheme::Xiaohe, ctx_text, decoder, memory, beam_size, typo_tolerance,
                ) {
                    return Ok((cands, n_syl, false));
                }
                let en = decoder.assets.english.suggest_english(keys, false, 5);
                if !en.is_empty() {
                    let cands = en
                        .into_iter()
                        .enumerate()
                        .map(|(i, e)| Candidate {
                            text: e.text,
                            score: (e.freq as f32) - (i as f32) * 0.01,
                            token_ids: Vec::new(),
                            is_rare_fallback: false,
                        })
                        .collect();
                    return Ok((cands, 1, true));
                }
            }
            let cands = decoder.decode(
                keys,
                ctx_text,
                beam_size,
                top_k,
                typo_tolerance,
                include_rare_on_single && syls.len() == 1,
                Some(memory),
            )?;
            Ok((cands, syls.len(), false))
        }
        InputScheme::Quanpin => {
            let valid = is_valid_quanpin_stream(keys);
            if !valid {
                if let Some((cands, n_syl)) = decode_mixed_cli(
                    keys, InputScheme::Quanpin, ctx_text, decoder, memory, beam_size, typo_tolerance,
                ) {
                    return Ok((cands, n_syl, false));
                }
                let en = decoder.assets.english.suggest_english(keys, false, 5);
                if !en.is_empty() {
                    let cands = en
                        .into_iter()
                        .enumerate()
                        .map(|(i, e)| Candidate {
                            text: e.text,
                            score: (e.freq as f32) - (i as f32) * 0.01,
                            token_ids: Vec::new(),
                            is_rare_fallback: false,
                        })
                        .collect();
                    return Ok((cands, 1, true));
                }
            }
            let (syls, _) = segment_quanpin(keys);
            if syls.is_empty() {
                return Err(format!("Cannot segment Quanpin '{keys}'"));
            }
            let cands = decoder.decode_syllables(
                &syls,
                None,
                ctx_text,
                beam_size,
                top_k,
                false,
                include_rare_on_single && syls.len() == 1,
                Some(memory),
            )?;
            Ok((cands, syls.len(), false))
        }
        InputScheme::Zhuyin => {
            let (syls, _) = parse_zhuyin_stream(keys);
            if syls.is_empty() {
                return Err(format!("Cannot parse Zhuyin '{keys}'"));
            }
            let codes: Vec<[u8; 2]> = syls.iter().map(|s| s.code).collect();
            let tones: Vec<u8> = syls.iter().map(|s| s.tone).collect();
            let cands = decoder.decode_syllables(
                &codes,
                Some(&tones),
                ctx_text,
                beam_size,
                top_k,
                false,
                include_rare_on_single && codes.len() == 1,
                Some(memory),
            )?;
            Ok((cands, codes.len(), false))
        }
        InputScheme::Boshiamy => {
            let cands = decoder.decode_boshiamy(
                keys,
                ctx_text,
                beam_size,
                top_k,
                typo_tolerance,
                include_rare_on_single,
                Some(memory),
            )?;
            let n_codes = decoder
                .boshiamy
                .as_ref()
                .map(|idx| segment_boshiamy_best(keys, idx).0.len())
                .unwrap_or(1)
                .max(1);
            Ok((cands, n_codes, false))
        }
    }
}

fn decode_input_line(
    line: &str,
    scheme: InputScheme,
    session: &mut RollingContextSession,
    memory: &FastMemory,
    beam_size: usize,
    typo_tolerance: bool,
    pending_cands: &mut Vec<Candidate>,
    pending_keys: &mut String,
    pending_single_clause: &mut bool,
    page: &mut usize,
    page_size: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    if scheme == InputScheme::Zhuyin {
        let ctx_text = session.context_text();
        let (cands, n_syl, _) = decode_scheme_clause(
            line,
            scheme,
            &ctx_text,
            &session.decoder,
            memory,
            beam_size,
            beam_size.max(5),
            false,
            true,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        *pending_cands = cands;
        *pending_keys = line.to_string();
        *pending_single_clause = true;
        *page = 0;
        println!(
            "[{line}] ({:.2} ms, {:.2} ms/syl, {} total cands):",
            elapsed_ms,
            elapsed_ms / (n_syl.max(1) as f64),
            pending_cands.len()
        );
        print_page(pending_cands, *page, page_size);
        return Ok(());
    }

    let clauses = split_clauses(line);
    if clauses.is_empty() {
        return Ok(());
    }
    if clauses.len() == 1 && clauses[0].1.is_empty() {
        let keys = &clauses[0].0;
        let ctx_text = session.context_text();
        let (cands, n_syl, is_en) = decode_scheme_clause(
            keys,
            scheme,
            &ctx_text,
            &session.decoder,
            memory,
            beam_size,
            beam_size.max(5),
            typo_tolerance,
            true,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        *pending_cands = cands;
        *pending_keys = keys.clone();
        *pending_single_clause = !is_en;
        *page = 0;
        println!(
            "[{keys}] ({:.2} ms, {:.2} ms/syl, {} total cands):",
            elapsed_ms,
            elapsed_ms / (n_syl.max(1) as f64),
            pending_cands.len()
        );
        print_page(pending_cands, *page, page_size);
        return Ok(());
    }

    // Multi-clause preview: clone token_ids snapshot without mutating main session until commit
    let mut prefix = String::new();
    let mut temp_ctx = session.context_text();
    let mut last_cands = Vec::new();
    let mut total_syls = 0usize;

    for (idx, (keys, sep)) in clauses.iter().enumerate() {
        let is_last = idx + 1 == clauses.len();
        if keys.is_empty() {
            prefix.push_str(sep);
            temp_ctx.push_str(sep);
            continue;
        }
        let (cands, n_syl, _) = decode_scheme_clause(
            keys,
            scheme,
            &temp_ctx,
            &session.decoder,
            memory,
            beam_size,
            if is_last { beam_size.max(5) } else { 1 },
            typo_tolerance,
            false,
        )?;
        total_syls += n_syl;
        if is_last {
            last_cands = cands
                .into_iter()
                .map(|mut c| {
                    c.text = format!("{prefix}{}{sep}", c.text);
                    c
                })
                .collect();
        } else if let Some(top1) = cands.first() {
            prefix.push_str(&top1.text);
            prefix.push_str(sep);
            temp_ctx.push_str(&top1.text);
            temp_ctx.push_str(sep);
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    *pending_cands = last_cands;
    pending_keys.clear();
    *pending_single_clause = false;
    *page = 0;
    println!(
        "[multi-clause] ({:.2} ms, {:.2} ms/syl):",
        elapsed_ms,
        elapsed_ms / (total_syls.max(1) as f64)
    );
    print_page(pending_cands, *page, page_size);
    Ok(())
}

fn print_page(cands: &[Candidate], page: usize, page_size: usize) {
    let start = page * page_size;
    let end = (start + page_size).min(cands.len());
    let total_pages = (cands.len() + page_size - 1) / page_size.max(1);
    print!("  [p.{}/{}]", page + 1, total_pages.max(1));
    for (idx, c) in cands[start..end].iter().enumerate() {
        let tag = if c.is_rare_fallback { "*" } else { "" };
        print!("  {}.{}{tag}", idx + 1, c.text);
    }
    println!();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: rimex-cli <verify|eval|type> [options]");
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "verify" => cmd_verify(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "type" => cmd_type(&args[2..]),
        other => Err(format!("Unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
