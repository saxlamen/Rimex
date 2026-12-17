//! Mixed English input support for Rimex ("中英無感混打三招"):
//! 1. Smart Casing & Curated Tech/Daily English Dictionary (`EnglishEngine`)
//! 2. Illegal-Syllable & Secondary Mixed-English Detection (`suggest_english`)
//! 3. Pangu Auto-Space between CJK Han and ASCII alphanumeric (`apply_auto_space_en`)
//!
//! Pure `std` only (zero external crate dependencies).

use std::collections::HashMap;

/// A suggested English candidate word/acronym.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnglishCandidate {
    /// Smart-cased or user-cased display text (e.g., `"API"`, `"GitHub"`, `"Rust"`).
    pub text: String,
    /// Relative frequency weight (higher = more common).
    pub freq: u16,
    /// True if this candidate is an exact match for the typed keystream.
    pub is_exact: bool,
}

/// Curated core fallback dictionary (~320 essential tech/daily acronyms and words).
/// Format: `(canonical_cased_text, freq)`.
const CORE_ENGLISH_ENTRIES: &[(&str, u16)] = &[
    // High-frequency tech & workplace acronyms
    ("API", 65000),
    ("PR", 64500),
    ("GitHub", 64000),
    ("OK", 65000),
    ("PDF", 63500),
    ("SQL", 63000),
    ("AI", 64800),
    ("LLM", 63000),
    ("CPU", 62500),
    ("GPU", 62500),
    ("RAM", 62000),
    ("UI", 62500),
    ("UX", 62000),
    ("Rust", 62000),
    ("Python", 63000),
    ("Docker", 62000),
    ("Linux", 62000),
    ("Windows", 62000),
    ("macOS", 61500),
    ("iOS", 61500),
    ("LINE", 64000),
    ("Chrome", 61500),
    ("Excel", 61500),
    ("Word", 61000),
    ("PPT", 61500),
    ("Teams", 61000),
    ("Slack", 61000),
    ("Google", 63500),
    ("TypeScript", 61000),
    ("JavaScript", 61000),
    ("React", 61000),
    ("JSON", 62000),
    ("HTTP", 61000),
    ("HTTPS", 61000),
    ("SSH", 61500),
    ("VPN", 61500),
    ("Wi-Fi", 61000),
    ("wifi", 60500),
    ("USB", 62000),
    ("FYI", 60500),
    ("ASAP", 60500),
    ("ETA", 60000),
    ("TBD", 60000),
    ("KPI", 60500),
    ("CEO", 60000),
    ("PM", 61500),
    ("QA", 61000),
    ("RD", 61000),
    // Core workflow / dev verbs & nouns
    ("merge", 59000),
    ("commit", 59000),
    ("branch", 58500),
    ("deploy", 59000),
    ("review", 59500),
    ("meeting", 60000),
    ("update", 60000),
    ("check", 60000),
    ("confirm", 59000),
    ("test", 60000),
    ("bug", 59500),
    ("fix", 59500),
    ("git", 60500),
    ("wait", 58500),
    ("todo", 59000),
    ("note", 59000),
    ("file", 59500),
    ("link", 59500),
    ("email", 60000),
    ("login", 59500),
    ("token", 59500),
    ("cache", 58500),
    ("model", 59500),
    ("server", 59500),
    ("client", 58500),
    ("build", 59500),
    ("release", 59000),
    ("issue", 59000),
    // Common mixed-Chinese collisions (exact matches)
    ("make", 58000),
    ("code", 60000),
    ("main", 58000),
    ("ping", 57500),
    ("bang", 52000),
    ("hang", 54000),
    ("long", 55000),
    ("song", 54000),
    ("time", 58000),
    ("name", 58000),
    ("same", 56000),
    ("home", 58000),
    ("done", 58500),
    ("none", 56000),
    ("base", 56500),
    ("case", 57000),
    ("page", 57500),
    ("save", 58000),
    ("load", 57500),
    ("read", 57500),
    ("send", 58000),
    ("find", 57000),
    ("mind", 55000),
    ("kind", 55500),
    ("bind", 55000),
    ("hand", 55000),
    ("land", 54000),
    ("band", 54000),
    ("plan", 57500),
    ("scan", 55500),
    ("span", 54000),
    ("menu", 56500),
    ("zero", 55500),
    ("auto", 57000),
    ("info", 58500),
    ("demo", 58000),
    ("repo", 58000),
    ("push", 58500),
    ("pull", 58500),
    ("diff", 57500),
    ("logs", 56000),
    ("log", 58500),
    ("run", 58500),
    ("get", 58000),
    ("set", 58000),
    ("put", 56500),
    ("post", 58500),
    ("head", 56000),
    // Extra platforms, languages, tools, cloud & AI
    ("Android", 59000),
    ("iPhone", 59500),
    ("iPad", 58500),
    ("Apple", 59000),
    ("Microsoft", 58500),
    ("NVIDIA", 59000),
    ("AMD", 58000),
    ("Intel", 58000),
    ("TSMC", 58500),
    ("AWS", 59000),
    ("GCP", 58000),
    ("Azure", 57500),
    ("Kubernetes", 57500),
    ("k8s", 58000),
    ("GitLab", 57500),
    ("Jira", 57500),
    ("Notion", 58500),
    ("Figma", 58000),
    ("Discord", 58500),
    ("Telegram", 58000),
    ("Zoom", 58000),
    ("Gmail", 58500),
    ("Outlook", 57500),
    ("YouTube", 59500),
    ("Facebook", 58000),
    ("Instagram", 58000),
    ("PTT", 59000),
    ("FB", 58500),
    ("IG", 58500),
    ("VSCode", 58500),
    ("Cursor", 58000),
    ("Claude", 58500),
    ("Gemini", 58500),
    ("GPT", 59000),
    ("OpenAI", 58500),
    ("CUDA", 58000),
    ("PyTorch", 58000),
    ("ONNX", 56500),
    ("LoRA", 57000),
    ("RAG", 57500),
    ("MCP", 57000),
    ("SDK", 58000),
    ("IDE", 58000),
    ("CLI", 58500),
    ("GUI", 57500),
    ("OS", 58500),
    ("DB", 58500),
    ("NoSQL", 55500),
    ("Redis", 57000),
    ("MongoDB", 56000),
    ("PostgreSQL", 56500),
    ("MySQL", 57000),
    ("SQLite", 56500),
    ("Nginx", 56500),
    ("Ubuntu", 57500),
    ("Debian", 56000),
    ("Fedora", 56000),
    ("Bash", 57500),
    ("Zsh", 56000),
    ("Vim", 57000),
    ("Cargo", 57500),
    ("rustc", 56500),
    ("crate", 56500),
    ("pytest", 57500),
    ("pip", 57500),
    ("venv", 57500),
    ("Node", 57500),
    ("npm", 58000),
    ("pnpm", 56500),
    ("yarn", 56000),
    ("Vite", 56500),
    ("Vue", 57500),
    ("Next.js", 56500),
    ("Tailwind", 56000),
    ("Golang", 56500),
    ("Java", 58000),
    ("Kotlin", 56500),
    ("Swift", 57000),
    ("PHP", 56500),
    ("HTML", 58500),
    ("CSS", 58500),
    ("URL", 59500),
    ("DNS", 58000),
    ("IP", 59000),
    ("TCP", 57500),
    ("UDP", 57000),
    ("TLS", 57000),
    ("SSL", 57500),
    ("OAuth", 57000),
    ("JWT", 57500),
    ("CORS", 56500),
    ("REST", 57500),
    ("gRPC", 56500),
    ("GraphQL", 56500),
    ("YAML", 57500),
    ("TOML", 57000),
    ("XML", 57500),
    ("CSV", 58500),
    ("Markdown", 57500),
    ("PNG", 58000),
    ("JPG", 58000),
    ("JPEG", 57000),
    ("SVG", 57500),
    ("GIF", 57500),
    ("MP4", 58000),
    ("ZIP", 58000),
    ("SSD", 58500),
    ("HDD", 57000),
    ("NVMe", 57000),
    ("FPS", 58000),
    ("DPI", 56500),
    ("4K", 57500),
    // Daily English & workplace expressions
    ("hello", 58000),
    ("thanks", 58000),
    ("sorry", 58000),
    ("please", 57500),
    ("yes", 58000),
    ("ok", 65000),
    ("bye", 57500),
    ("btw", 57500),
    ("tldr", 56500),
    ("ooo", 56500),
    ("wfh", 57500),
    ("pto", 56500),
    ("eod", 56500),
    ("poc", 57500),
    ("mvp", 57500),
    ("sla", 56500),
    ("roi", 56500),
    ("okr", 56500),
    ("hr", 58000),
    ("ops", 57500),
    ("devops", 57500),
    ("admin", 58000),
    ("user", 58500),
    ("role", 56500),
    ("group", 57000),
    ("team", 58500),
    ("project", 58500),
    ("task", 58500),
    ("queue", 57000),
    ("stack", 57000),
    ("async", 57500),
    ("await", 56500),
    ("sync", 58000),
    ("thread", 57500),
    ("error", 59000),
    ("warn", 57000),
    ("debug", 58500),
    ("crash", 57500),
    ("slow", 56500),
    ("fast", 57000),
    ("open", 58000),
    ("close", 58000),
    ("start", 58500),
    ("stop", 58000),
    ("exit", 57500),
    ("edit", 58000),
    ("copy", 58500),
    ("paste", 58000),
    ("undo", 57000),
    ("redo", 56500),
    ("search", 58000),
    ("filter", 57500),
    ("sort", 57000),
    ("view", 57500),
    ("show", 57500),
    ("hide", 57000),
    ("add", 58000),
    ("delete", 58500),
    ("remove", 58000),
    ("create", 58500),
    ("insert", 57000),
    ("select", 58000),
    ("split", 57000),
    ("parse", 57500),
    ("format", 58000),
    ("encode", 56500),
    ("decode", 57000),
    ("hash", 57000),
    ("verify", 57500),
    ("next", 58000),
    ("back", 58000),
    ("help", 58000),
    ("config", 58500),
    ("settings", 58000),
    ("spec", 58000),
    ("docs", 58500),
    ("readme", 57500),
    ("version", 58000),
    ("patch", 58000),
    ("beta", 57500),
    ("data", 59000),
    ("date", 57500),
    ("today", 57500),
    ("work", 58000),
    ("call", 58000),
    ("chat", 58000),
    ("reply", 57500),
    ("share", 58500),
    ("export", 58000),
    ("import", 58000),
    ("backup", 58500),
    ("restore", 57000),
    ("clean", 58000),
    ("clear", 58000),
    ("reset", 58500),
    ("refresh", 57500),
    ("reload", 57500),
    ("retry", 57500),
    ("skip", 57500),
    ("pass", 58500),
    ("fail", 58500),
    ("score", 57500),
    ("rank", 57500),
    ("top", 58000),
    ("best", 57500),
    ("full", 57500),
    ("free", 58000),
    ("pro", 57500),
    ("plus", 57500),
    ("max", 58000),
    ("min", 58000),
    ("count", 57500),
    ("total", 57500),
    ("size", 57500),
    ("path", 58000),
    ("folder", 57500),
    ("script", 58000),
    ("status", 58500),
    ("branch", 58500),
    ("stash", 56500),
    ("rebase", 57000),
    ("clone", 57500),
    ("fork", 57500),
    ("prod", 58000),
    ("staging", 57000),
    ("local", 58000),
    ("localhost", 57500),
    ("port", 58000),
    ("host", 58000),
    ("proxy", 57500),
    ("tunnel", 56500),
    ("prompt", 58500),
    ("agent", 58500),
    ("benchmark", 57000),
    ("pipeline", 57000),
    ("workflow", 57500),
    ("feature", 57500),
    ("hotfix", 57000),
    ("timeout", 57500),
    ("latency", 57000),
    ("memory", 57500),
    ("storage", 57000),
    ("network", 57500),
    ("package", 57500),
    ("library", 57000),
    ("module", 57500),
    ("runtime", 57000),
    ("compile", 57500),
    ("warning", 57500),
    ("request", 58000),
    ("response", 58000),
    ("payload", 57000),
    ("header", 57000),
    ("cookie", 57500),
    ("session", 58000),
    ("account", 58000),
    ("profile", 57500),
    ("password", 58000),
    ("verify", 57500),
    ("offline", 57500),
    ("online", 58500),
    ("upload", 58000),
    ("download", 58500),
    ("install", 58500),
    ("upgrade", 58000),
    ("restart", 58000),
    ("reboot", 57000),
    ("window", 57500),
    ("screen", 57500),
    ("keyboard", 57500),
    ("mouse", 57000),
    ("driver", 57500),
    ("kernel", 57000),
    ("system", 58000),
    ("service", 58000),
    ("process", 57500),
    ("dockerfile", 56500),
    ("compose", 56500),
];

/// Fast, zero-dependency English dictionary & mixed-input suggestion engine.
#[derive(Debug, Clone)]
pub struct EnglishEngine {
    /// Sorted by `lower_key` (`entry.0`) for O(log N) binary-search prefix completion.
    entries: Vec<(String, String, u16)>,
}

impl Default for EnglishEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl EnglishEngine {
    /// Construct an `EnglishEngine` seeded with the built-in curated tech/daily dictionary.
    pub fn new() -> Self {
        let mut entries: Vec<(String, u16)> = CORE_ENGLISH_ENTRIES
            .iter()
            .map(|&(w, f)| (w.to_string(), f))
            .collect();
        // Normalize "wifi" alias to canonical "Wi-Fi" display while keeping "wifi" searchable.
        Self::from_raw_pairs(entries.drain(..))
    }

    /// Construct from a `Vec<(String, u16)>` wordlist (merged with core entries if desired via `with_core`).
    pub fn from_words(words: Vec<(String, u16)>) -> Self {
        Self::from_raw_pairs(words.into_iter())
    }

    /// Merge an external wordlist on top of the built-in curated dictionary.
    pub fn with_core_and_words(words: Vec<(String, u16)>) -> Self {
        let iter = CORE_ENGLISH_ENTRIES
            .iter()
            .map(|&(w, f)| (w.to_string(), f))
            .chain(words);
        Self::from_raw_pairs(iter)
    }

    fn from_raw_pairs<I>(iter: I) -> Self
    where
        I: Iterator<Item = (String, u16)>,
    {
        let mut map: HashMap<String, (String, u16)> = HashMap::new();
        for (word, freq) in iter {
            let trimmed = word.trim();
            if trimmed.is_empty() || !trimmed.is_ascii() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            // Special friendly alias: if key is "wifi", display "Wi-Fi".
            let display = if lower == "wifi" {
                "Wi-Fi".to_string()
            } else {
                trimmed.to_string()
            };
            match map.get_mut(&lower) {
                Some((existing_disp, existing_freq)) => {
                    if freq > *existing_freq {
                        *existing_disp = display;
                        *existing_freq = freq;
                    }
                }
                None => {
                    map.insert(lower, (display, freq));
                }
            }
        }
        let mut entries: Vec<(String, String, u16)> = map
            .into_iter()
            .map(|(lower, (disp, freq))| (lower, disp, freq))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Self { entries }
    }

    /// Parse a newline-delimited wordlist (`word\tfreq` or `word` per line), merged with core words.
    pub fn from_text_lines(text: &str) -> Self {
        let mut pairs = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((w, f_str)) = line.split_once('\t') {
                let freq = f_str.trim().parse::<u16>().unwrap_or(1000);
                pairs.push((w.trim().to_string(), freq));
            } else {
                pairs.push((line.to_string(), 1000));
            }
        }
        Self::with_core_and_words(pairs)
    }

    /// Serialize the wordlist to compact binary format:
    /// `[u32 count_le]` followed by `count` records of `[u8 len, u16 freq_le, utf8_bytes[len]]`.
    pub fn to_binary(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.entries.len() * 10);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (lower, disp, freq) in &self.entries {
            // If lower != disp lowercase (e.g., "wifi" -> "Wi-Fi"), store the display form
            // except keep "wifi" searchable via core fallback. Standard entries have lower == disp.lower().
            let bytes = if lower == "wifi" {
                b"wifi".as_slice()
            } else {
                disp.as_bytes()
            };
            if bytes.len() > 255 {
                continue;
            }
            out.push(bytes.len() as u8);
            out.extend_from_slice(&freq.to_le_bytes());
            out.extend_from_slice(bytes);
        }
        out
    }

    /// Deserialize a compact binary wordlist section (merged with core entries for guaranteed coverage).
    pub fn from_binary(data: &[u8]) -> Result<Self, String> {
        if data.len() < 4 {
            return Err("English binary wordlist too short".to_string());
        }
        let count = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
        let mut off = 4usize;
        let mut words = Vec::with_capacity(count);
        for i in 0..count {
            if off + 3 > data.len() {
                return Err(format!("Truncated English binary header at entry {i}"));
            }
            let len = data[off] as usize;
            let freq = u16::from_le_bytes([data[off + 1], data[off + 2]]);
            off += 3;
            if off + len > data.len() {
                return Err(format!("Truncated English binary word at entry {i}"));
            }
            let word = std::str::from_utf8(&data[off..off + len])
                .map_err(|e| format!("Invalid UTF-8 in English wordlist entry {i}: {e}"))?;
            words.push((word.to_string(), freq));
            off += len;
        }
        Ok(Self::with_core_and_words(words))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up an exact word (case-insensitive) and return `(canonical_text, freq)`.
    pub fn lookup_exact(&self, word: &str) -> Option<(&str, u16)> {
        let lower = word.trim().to_ascii_lowercase();
        let idx = self.entries.binary_search_by(|e| e.0.cmp(&lower)).ok()?;
        let entry = &self.entries[idx];
        Some((entry.1.as_str(), entry.2))
    }

    /// Fast binary-search prefix lookup returning up to `limit` completions sorted by frequency.
    pub fn prefix_search(&self, prefix: &str, limit: usize) -> Vec<EnglishCandidate> {
        if prefix.is_empty() || limit == 0 || !prefix.is_ascii() {
            return Vec::new();
        }
        let lower = prefix.to_ascii_lowercase();
        let start = self.entries.partition_point(|e| e.0.as_str() < lower.as_str());
        let mut matches: Vec<EnglishCandidate> = Vec::new();
        for entry in &self.entries[start..] {
            if !entry.0.starts_with(&lower) {
                break;
            }
            matches.push(EnglishCandidate {
                text: entry.1.clone(),
                freq: entry.2,
                is_exact: entry.0 == lower,
            });
        }
        matches.sort_by(|a, b| {
            b.is_exact
                .cmp(&a.is_exact)
                .then_with(|| b.freq.cmp(&a.freq))
                .then_with(|| a.text.len().cmp(&b.text.len()))
                .then_with(|| a.text.cmp(&b.text))
        });
        matches.truncate(limit);
        matches
    }

    /// Suggest mixed-English candidates based on raw keystrokes and whether the
    /// active Chinese input scheme considers `raw_keys` a valid syllable/prefix stream.
    ///
    /// - When `!scheme_has_valid_zh` (e.g. `"rust"`, `"docker"`, `"python"`, `"api"`, `"pyth"`):
    ///   proposes exact/smart-cased English + top prefix completions immediately at top rank.
    /// - When `scheme_has_valid_zh` is true (e.g. `"line"`, `"make"`, `"code"`):
    ///   only returns an exact high-frequency dictionary match (for `len >= 2`) so it can be
    ///   placed in secondary candidate slots (#3-#5) without overriding Chinese #1.
    pub fn suggest_english(
        &self,
        raw_keys: &str,
        scheme_has_valid_zh: bool,
        max_cands: usize,
    ) -> Vec<EnglishCandidate> {
        let cleaned = raw_keys.trim();
        if cleaned.is_empty() || max_cands == 0 || !cleaned.is_ascii() {
            return Vec::new();
        }
        if !cleaned
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
        {
            return Vec::new();
        }

        let user_has_upper = cleaned.bytes().any(|b| b.is_ascii_uppercase());

        if scheme_has_valid_zh {
            if cleaned.len() < 2 {
                return Vec::new();
            }
            if let Some((canonical, freq)) = self.lookup_exact(cleaned) {
                let text = if user_has_upper {
                    cleaned.to_string()
                } else {
                    canonical.to_string()
                };
                return vec![EnglishCandidate {
                    text,
                    freq,
                    is_exact: true,
                }];
            }
            return Vec::new();
        }

        // !scheme_has_valid_zh: immediate English + prefix completions
        let mut results = self.prefix_search(cleaned, max_cands);

        // If user typed explicit casing (e.g. "MyApp" or "RUST") and matched exact word, preserve
        // user's explicit casing on the exact match unless canonical is brand-cased.
        if user_has_upper {
            if let Some(exact) = results.iter_mut().find(|c| c.is_exact) {
                exact.text = cleaned.to_string();
            }
        }

        let has_exact = results.iter().any(|c| c.is_exact);
        if !has_exact {
            // Include raw typed token so pressing Space commits unknown identifiers cleanly.
            let raw_cand = EnglishCandidate {
                text: cleaned.to_string(),
                freq: 1,
                is_exact: true,
            };
            if results.is_empty() {
                results.push(raw_cand);
            } else if results.len() < max_cands {
                results.push(raw_cand);
            }
        }

        results.truncate(max_cands);
        results
    }
}

/// Return true if `ch` is a CJK Unified Ideograph (or Extension A / Compatibility Ideograph).
#[inline]
pub fn is_cjk_han(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
    )
}

/// Apply Pangu auto-spacing between CJK Han characters and ASCII alphanumeric text.
///
/// - If `prev_char` is CJK Han and `incoming` starts with ASCII alphanumeric -> prepend `' '`.
/// - If `prev_char` is ASCII alphanumeric and `incoming` starts with CJK Han -> prepend `' '`.
/// - Never double-spaces when `prev_char` is whitespace or `incoming` starts with
///   whitespace or punctuation.
pub fn apply_auto_space_en(prev_char: Option<char>, incoming: &str) -> String {
    if incoming.is_empty() {
        return String::new();
    }
    let Some(prev) = prev_char else {
        return incoming.to_string();
    };
    let first = incoming.chars().next().unwrap();
    if prev.is_whitespace() || first.is_whitespace() {
        return incoming.to_string();
    }
    let needs_space = (is_cjk_han(prev) && first.is_ascii_alphanumeric())
        || (prev.is_ascii_alphanumeric() && is_cjk_han(first));

    if needs_space {
        let mut out = String::with_capacity(incoming.len() + 1);
        out.push(' ');
        out.push_str(incoming);
        out
    } else {
        incoming.to_string()
    }
}

/// Insert Pangu-style spaces at every internal CJK Han <-> ASCII alphanumeric
/// boundary inside a single string.
///
/// Example: "今天可以用RustDesk來遠端操作嗎" -> "今天可以用 RustDesk 來遠端操作嗎".
///
/// Existing spaces are preserved (never double-spaced), punctuation-adjacent
/// boundaries are left untouched, and pure-ASCII input is returned unchanged,
/// so the transform is idempotent.
pub fn apply_pangu_internal(text: &str) -> String {
    if text.is_ascii() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 8);
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if let Some(p) = prev {
            let boundary = (is_cjk_han(p) && ch.is_ascii_alphanumeric())
                || (p.is_ascii_alphanumeric() && is_cjk_han(ch));
            if boundary {
                out.push(' ');
            }
        }
        out.push(ch);
        prev = Some(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smart_casing_and_prefix_completion() {
        let eng = EnglishEngine::new();
        assert!(eng.len() >= 250);

        // Smart casing on exact acronyms/brands
        assert_eq!(eng.lookup_exact("api").map(|x| x.0), Some("API"));
        assert_eq!(eng.lookup_exact("github").map(|x| x.0), Some("GitHub"));
        assert_eq!(eng.lookup_exact("typescript").map(|x| x.0), Some("TypeScript"));
        assert_eq!(eng.lookup_exact("macos").map(|x| x.0), Some("macOS"));
        assert_eq!(eng.lookup_exact("ios").map(|x| x.0), Some("iOS"));
        assert_eq!(eng.lookup_exact("wifi").map(|x| x.0), Some("Wi-Fi"));

        // Prefix completion
        let meet = eng.suggest_english("meet", false, 5);
        assert_eq!(meet[0].text, "meeting");
        assert!(!meet[0].is_exact);

        let dock = eng.suggest_english("dock", false, 5);
        assert_eq!(dock[0].text, "Docker");

        let pyth = eng.suggest_english("pyth", false, 5);
        assert_eq!(pyth[0].text, "Python");

        let api = eng.suggest_english("api", false, 5);
        assert_eq!(api[0].text, "API");
        assert!(api[0].is_exact);
    }

    #[test]
    fn test_illegal_syllable_and_secondary_english_detection() {
        let eng = EnglishEngine::new();

        // Illegal in Chinese (!scheme_has_valid_zh): English takes top slots
        for word in ["rust", "docker", "python", "merge", "test", "ok", "git", "bug", "fix", "api"]
        {
            let cands = eng.suggest_english(word, false, 5);
            assert!(!cands.is_empty(), "No English candidates for {word:?}");
            assert!(
                cands[0].text.eq_ignore_ascii_case(word),
                "Expected {word:?} at #1, got {:?}",
                cands[0].text
            );
        }

        // Unknown non-Chinese identifier still commits cleanly
        let unk = eng.suggest_english("myvar", false, 5);
        assert_eq!(unk.len(), 1);
        assert_eq!(unk[0].text, "myvar");

        // Valid in Chinese (scheme_has_valid_zh == true):
        // Exact high-freq English words (line, make, code) still surface as secondary candidates
        let line_cands = eng.suggest_english("line", true, 5);
        assert_eq!(line_cands.len(), 1);
        assert_eq!(line_cands[0].text, "LINE");

        let make_cands = eng.suggest_english("make", true, 5);
        assert_eq!(make_cands.len(), 1);
        assert_eq!(make_cands[0].text, "make");

        let code_cands = eng.suggest_english("code", true, 5);
        assert_eq!(code_cands.len(), 1);
        assert_eq!(code_cands[0].text, "code");

        // Partial prefix like "jint" or single letter "a" must NOT spam when Chinese is valid
        assert!(eng.suggest_english("pyth", true, 5).is_empty());
        assert!(eng.suggest_english("a", true, 5).is_empty());
    }

    #[test]
    fn test_binary_and_text_roundtrip() {
        let mut custom = EnglishEngine::from_text_lines("fastapi\t45000\npolars\t42000\n");
        assert_eq!(custom.lookup_exact("fastapi"), Some(("fastapi", 45000)));
        assert_eq!(custom.lookup_exact("polars"), Some(("polars", 42000)));
        // Core entries preserved
        assert_eq!(custom.lookup_exact("api").map(|x| x.0), Some("API"));

        let bin = custom.to_binary();
        custom = EnglishEngine::from_binary(&bin).expect("from_binary failed");
        assert_eq!(custom.lookup_exact("fastapi"), Some(("fastapi", 45000)));
        assert_eq!(custom.lookup_exact("polars"), Some(("polars", 42000)));
        assert_eq!(custom.lookup_exact("github").map(|x| x.0), Some("GitHub"));
    }

    #[test]
    fn test_pangu_auto_space_en() {
        // CJK -> English
        assert_eq!(apply_auto_space_en(Some('用'), "Rust"), " Rust");
        assert_eq!(apply_auto_space_en(Some('第'), "3"), " 3");
        // English -> CJK
        assert_eq!(apply_auto_space_en(Some('t'), "語言"), " 語言");
        assert_eq!(apply_auto_space_en(Some('3'), "個"), " 個");
        // No double-space
        assert_eq!(apply_auto_space_en(Some(' '), "Rust"), "Rust");
        assert_eq!(apply_auto_space_en(Some('用'), " Rust"), " Rust");
        assert_eq!(apply_auto_space_en(None, "Rust"), "Rust");
        // Never space before/after punctuation
        assert_eq!(apply_auto_space_en(Some('用'), "，"), "，");
        assert_eq!(apply_auto_space_en(Some('t'), "。"), "。");
        assert_eq!(apply_auto_space_en(Some('t'), "?"), "?");
        assert_eq!(apply_auto_space_en(Some('t'), ")"), ")");
        assert_eq!(apply_auto_space_en(Some('('), "中文"), "中文");
        assert_eq!(apply_auto_space_en(Some('「'), "Rust"), "Rust");
        assert_eq!(apply_auto_space_en(Some('用'), "」"), "」");
        // CJK -> CJK and EN -> EN stay untouched
        assert_eq!(apply_auto_space_en(Some('你'), "好"), "好");
        assert_eq!(apply_auto_space_en(Some('a'), "b"), "b");
    }

    #[test]
    fn test_pangu_internal_spacing() {
        // Internal CJK <-> Latin boundaries get spaced.
        assert_eq!(
            apply_pangu_internal("今天可以用RustDesk來遠端操作嗎"),
            "今天可以用 RustDesk 來遠端操作嗎"
        );
        // Idempotent: already-spaced text stays unchanged.
        assert_eq!(
            apply_pangu_internal("今天可以用 RustDesk 來遠端操作嗎"),
            "今天可以用 RustDesk 來遠端操作嗎"
        );
        // Pure ASCII / empty untouched.
        assert_eq!(apply_pangu_internal("RustDesk"), "RustDesk");
        assert_eq!(apply_pangu_internal(""), "");
        // Punctuation-adjacent boundaries untouched.
        assert_eq!(apply_pangu_internal("使用RustDesk."), "使用 RustDesk.");
        // Digits count as alphanumeric.
        assert_eq!(apply_pangu_internal("今天2024年"), "今天 2024 年");
        // CJK <-> CJK untouched.
        assert_eq!(apply_pangu_internal("今天操作"), "今天操作");
    }
}
