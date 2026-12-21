//! Keystroke-level benchmark for the interactive IME path.
//!
//! Feeds benchmark `xiaohe` keystreams character by character through
//! `ImeSession::process_key` (the same path the Windows front-end uses), so
//! every letter triggers a `refresh_candidates` beam decode against the
//! rolling KV context. Reports ms per letter-keystroke (the refresh cost)
//! separately from the commit cost, plus Top-1 accuracy against the
//! benchmark targets.
//!
//! Usage: cargo run --release --example keystroke_bench -- [model] [threads] [beam] [limit]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use rimex_core::decoder::{BeamSearchDecoder, RollingContextSession};
use rimex_core::format::{RmxAssets, RmxModelWeights};
use rimex_core::memory::FastMemory;
use rimex_core::model::RimexEngine;
use rimex_core::session::ImeSession;

fn extract_field(line: &str, key: &str) -> Option<String> {
    let marker = format!("\"{key}\": \"");
    let start = line.find(&marker)? + marker.len();
    let end = line[start..].find('"')? + start;
    Some(line[start..end].to_string())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().unwrap_or_else(|| "exports/rimex_8m_q8.rmx".to_string());
    let threads: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(4);
    let beam_size: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(14);
    let limit: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(30);

    let raw = std::fs::read_to_string("data_v2/benchmark_tw_200.jsonl")
        .map_err(|e| format!("read benchmark: {e}"))?;
    let items: Vec<(String, String)> = raw
        .lines()
        .filter_map(|l| Some((extract_field(l, "xiaohe")?, extract_field(l, "target")?)))
        .take(limit)
        .collect();
    if items.is_empty() {
        return Err("no benchmark items".to_string());
    }

    let t_load = Instant::now();
    let assets = Arc::new(RmxAssets::load_file("exports/assets.rmx")?);
    let build_rolling = |m: &str| -> Result<RollingContextSession, String> {
        let weights = RmxModelWeights::load_file(Path::new(m))?;
        let engine = Arc::new(RimexEngine::new(weights, threads));
        let mut dec = BeamSearchDecoder::new(Arc::clone(&engine), Arc::clone(&assets), 0.6, 0.4);
        for (ch, b) in [("喔", 1.5), ("哦", -1.5), ("欸", 1.5), ("誒", -2.0), ("臺", -1.5), ("裏", -2.0), ("着", -2.0)] {
            dec.set_preference(ch, b);
        }
        RollingContextSession::new(dec, 128)
    };
    let rolling = build_rolling(&model_path)?;
    let mut ime = ImeSession::new(rolling, FastMemory::new(None, true), beam_size);
    ime.typo_tolerance = false;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Warmup (thread pool + page cache hot).
    let _ = type_sentence(&mut ime, &items[0].0);

    let mut key_ms = 0.0f64;
    let mut n_keys = 0usize;
    let mut commit_ms = 0.0f64;
    let mut n_sent = 0usize;
    let mut top1_hits = 0usize;
    for (keys, target) in &items[1..] {
        for &b in keys.as_bytes() {
            let t = Instant::now();
            let _ = ime.process_key(b as u32, 0);
            key_ms += t.elapsed().as_secs_f64() * 1000.0;
            n_keys += 1;
        }
        let ctx = ime.get_context();
        if ctx.candidates.first().map(|(t, _)| t == target).unwrap_or(false) {
            top1_hits += 1;
        }
        let t = Instant::now();
        let _ = ime.process_key(b' ' as u32, 0);
        let _ = ime.take_commit();
        commit_ms += t.elapsed().as_secs_f64() * 1000.0;
        n_sent += 1;
    }

    println!(
        "keystroke_bench: model={model_path} threads={threads} beam={beam_size} items={n_sent} Top-1={top1_hits}/{n_sent} (load {load_ms:.1} ms)"
    );
    println!(
        "  letter-keystroke refresh: {:.3} ms/key ({:.1} ms/sentence avg, {n_keys} keys)",
        key_ms / n_keys.max(1) as f64,
        key_ms / n_sent.max(1) as f64
    );
    println!(
        "  Space commit: {:.3} ms/commit (incl. rolling commit forward)",
        commit_ms / n_sent.max(1) as f64
    );
    Ok(())
}

fn type_sentence(ime: &mut ImeSession, keys: &str) -> bool {
    for &b in keys.as_bytes() {
        if !ime.process_key(b as u32, 0) {
            return false;
        }
    }
    ime.process_key(b' ' as u32, 0) && ime.take_commit().is_some()
}
