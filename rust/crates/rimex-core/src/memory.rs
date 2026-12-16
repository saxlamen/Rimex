//! Lightweight persistent FastMemory (TSV format) with exponential recency decay and incognito mode.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct MemoryEntry {
    pub keys: String,
    pub phrase: String,
    pub count: u32,
    pub last_ts: f64,
}

#[derive(Debug, Clone)]
pub struct FastMemory {
    path: Option<PathBuf>,
    half_life_secs: f64,
    base_boost: f32,
    pub incognito: bool,
    entries: HashMap<String, HashMap<String, (u32, f64)>>,
}

impl FastMemory {
    pub fn new(path: Option<PathBuf>, incognito: bool) -> Self {
        let mut mem = Self {
            path: path.clone(),
            half_life_secs: 7.0 * 86400.0,
            base_boost: 12.0,
            incognito,
            entries: HashMap::new(),
        };
        if let Some(p) = path {
            if p.exists() {
                let _ = mem.load(&p);
            }
        }
        mem
    }

    fn now_secs() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }

    fn compute_boost(&self, count: u32, last_ts: f64, now: f64) -> f32 {
        let age = (now - last_ts).max(0.0);
        let decay = if self.half_life_secs > 0.0 {
            0.5f64.powf(age / self.half_life_secs)
        } else {
            1.0
        };
        let raw = (self.base_boost as f64 + 2.0 * (1.0 + (count.max(1) as f64)).ln()) * decay;
        raw as f32
    }

    pub fn record(&mut self, keys: &str, phrase: &str) {
        self.record_at(keys, phrase, Self::now_secs());
    }

    pub fn record_at(&mut self, keys: &str, phrase: &str, now: f64) {
        let k = keys.trim().to_ascii_lowercase();
        let p = phrase.trim().to_string();
        if k.is_empty() || p.is_empty() {
            return;
        }
        let bucket = self.entries.entry(k).or_default();
        let prev = bucket.get(&p).map(|(c, _)| *c).unwrap_or(0);
        bucket.insert(p, (prev + 1, now));
        if !self.incognito {
            if let Some(path) = self.path.clone() {
                let _ = self.save(&path);
            }
        }
    }

    pub fn delete(&mut self, phrase: &str) -> usize {
        let target = phrase.trim();
        let mut removed = 0usize;
        let mut empty_keys = Vec::new();
        for (k, bucket) in self.entries.iter_mut() {
            if bucket.remove(target).is_some() {
                removed += 1;
                if bucket.is_empty() {
                    empty_keys.push(k.clone());
                }
            }
        }
        for k in empty_keys {
            self.entries.remove(&k);
        }
        if removed > 0 && !self.incognito {
            if let Some(path) = self.path.clone() {
                let _ = self.save(&path);
            }
        }
        removed
    }

    pub fn lookup(&self, keys: &str) -> Vec<(String, f32)> {
        self.lookup_at(keys, Self::now_secs())
    }

    pub fn lookup_at(&self, keys: &str, now: f64) -> Vec<(String, f32)> {
        let k = keys.trim().to_ascii_lowercase();
        let Some(bucket) = self.entries.get(&k) else {
            return Vec::new();
        };
        let mut scored: Vec<(String, f32)> = bucket
            .iter()
            .map(|(p, (c, ts))| (p.clone(), self.compute_boost(*c, *ts, now)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored
    }

    pub fn list_all(&self) -> Vec<(MemoryEntry, f32)> {
        let now = Self::now_secs();
        let mut rows: Vec<(MemoryEntry, f32)> = Vec::new();
        for (k, bucket) in &self.entries {
            for (p, (c, ts)) in bucket {
                let b = self.compute_boost(*c, *ts, now);
                rows.push((
                    MemoryEntry {
                        keys: k.clone(),
                        phrase: p.clone(),
                        count: *c,
                        last_ts: *ts,
                    },
                    b,
                ));
            }
        }
        rows.sort_by(|a, b| b.0.last_ts.total_cmp(&a.0.last_ts));
        rows
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if self.incognito {
            return Ok(());
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut out = String::new();
        for (k, bucket) in &self.entries {
            for (p, (c, ts)) in bucket {
                out.push_str(&format!("{k}\t{p}\t{c}\t{ts:.3}\n"));
            }
        }
        fs::write(path, out)
    }

    pub fn load(&mut self, path: &Path) -> std::io::Result<()> {
        let content = fs::read_to_string(path)?;
        self.entries.clear();
        for line in content.lines() {
            let mut parts = line.split('\t');
            let (Some(k), Some(p), Some(c_s), Some(ts_s)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if let (Ok(c), Ok(ts)) = (c_s.parse::<u32>(), ts_s.parse::<f64>()) {
                self.entries
                    .entry(k.to_string())
                    .or_default()
                    .insert(p.to_string(), (c, ts));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_memory_decay_and_incognito() {
        let mut path = std::env::temp_dir();
        path.push("rimex_rust_mem_test.tsv");
        let _ = fs::remove_file(&path);

        let mut mem = FastMemory::new(Some(path.clone()), true); // incognito=true
        let now = 1_700_000_000.0;
        mem.record_at("xnheulpb", "小鶴雙拼", now);
        assert!(!path.exists()); // incognito must not write to disk

        let hits0 = mem.lookup_at("xnheulpb", now);
        assert_eq!(hits0[0].0, "小鶴雙拼");
        let hits7d = mem.lookup_at("xnheulpb", now + 7.0 * 86400.0);
        assert!((hits7d[0].1 - hits0[0].1 * 0.5).abs() < 1e-4);

        // Non-incognito persists cleanly
        let mut mem2 = FastMemory::new(Some(path.clone()), false);
        mem2.record_at("xnheulpb", "小鶴雙拼", now);
        assert!(path.exists());
        let mem3 = FastMemory::new(Some(path.clone()), false);
        assert_eq!(mem3.lookup_at("xnheulpb", now)[0].0, "小鶴雙拼");
        let _ = fs::remove_file(&path);
    }
}
