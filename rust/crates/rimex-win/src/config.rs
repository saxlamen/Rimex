//! Zero-dependency portable INI configuration (`rimex.ini` beside executable).

use std::fs;
use std::path::Path;

use rimex_core::schemes::InputScheme;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToggleKey {
    Shift,
    CtrlSpace,
    Both,
}

impl ToggleKey {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "shift" => Self::Shift,
            "ctrl_space" | "ctrl+space" | "ctrlspace" => Self::CtrlSpace,
            _ => Self::Both,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Shift => "shift",
            Self::CtrlSpace => "ctrl_space",
            Self::Both => "both",
        }
    }

    pub fn allows_shift(&self) -> bool {
        matches!(self, Self::Shift | Self::Both)
    }

    pub fn allows_ctrl_space(&self) -> bool {
        matches!(self, Self::CtrlSpace | Self::Both)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RimexConfig {
    pub model: String,
    pub assets: String,
    pub boshiamy_table: String,
    pub scheme: InputScheme,
    pub auto_space_en: bool,
    pub zhuyin_tone_fuzzy: bool,
    pub threads: usize,
    pub beam_size: usize,
    pub incognito: bool,
    pub typo_tolerance: bool,
    pub start_in_english: bool,
    pub toggle_key: ToggleKey,
    pub prefs: Vec<(String, f32)>,
    pub theme: String,
}

impl Default for RimexConfig {
    fn default() -> Self {
        Self {
            model: "rimex_8m_q8.rmx".to_string(),
            assets: "assets.rmx".to_string(),
            boshiamy_table: "boshiamy.tsv".to_string(),
            scheme: InputScheme::Xiaohe,
            auto_space_en: true,
            zhuyin_tone_fuzzy: true,
            threads: 4,
            beam_size: 14,
            incognito: false,
            typo_tolerance: false,
            start_in_english: true,
            toggle_key: ToggleKey::CtrlSpace,
            prefs: vec![
                ("喔".to_string(), 1.5),
                ("哦".to_string(), -1.5),
                ("欸".to_string(), 1.5),
                ("誒".to_string(), -2.0),
                ("臺".to_string(), -1.5),
                ("裏".to_string(), -2.0),
                ("着".to_string(), -2.0),
            ],
            theme: "dark".to_string(),
        }
    }
}

impl RimexConfig {
    pub fn parse_str(content: &str) -> Self {
        let mut cfg = Self::default();
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') || line.starts_with('[') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "model" if !val.is_empty() => cfg.model = val.to_string(),
                "assets" if !val.is_empty() => cfg.assets = val.to_string(),
                "boshiamy_table" if !val.is_empty() => cfg.boshiamy_table = val.to_string(),
                "scheme" => {
                    if let Some(s) = InputScheme::from_str_lossy(val) {
                        cfg.scheme = s;
                    }
                }
                "auto_space_en" => {
                    cfg.auto_space_en = matches!(val.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "zhuyin_tone_fuzzy" => {
                    cfg.zhuyin_tone_fuzzy = matches!(val.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "threads" => {
                    if let Ok(n) = val.parse::<usize>() {
                        cfg.threads = n.clamp(1, 16);
                    }
                }
                "beam_size" => {
                    if let Ok(n) = val.parse::<usize>() {
                        cfg.beam_size = n.clamp(1, 32);
                    }
                }
                "incognito" => {
                    cfg.incognito = matches!(val.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "typo_tolerance" => {
                    cfg.typo_tolerance = matches!(val.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "start_in_english" => {
                    cfg.start_in_english = matches!(val.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
                }
                "toggle_key" => {
                    cfg.toggle_key = ToggleKey::from_str(val);
                }
                "pref" => {
                    let mut parsed = Vec::new();
                    for item in val.split(',') {
                        let item = item.trim();
                        if let Some((ch, bias_s)) = item.split_once(':') {
                            if let Ok(bias) = bias_s.trim().parse::<f32>() {
                                let ch = ch.trim();
                                if !ch.is_empty() {
                                    parsed.push((ch.to_string(), bias));
                                }
                            }
                        }
                    }
                    if !parsed.is_empty() {
                        cfg.prefs = parsed;
                    }
                }
                "theme" => {
                    let t = val.to_ascii_lowercase();
                    if t == "dark" || t == "light" {
                        cfg.theme = t;
                    }
                }
                _ => {}
            }
        }
        cfg
    }

    pub fn to_ini_string(&self) -> String {
        let pref_str: Vec<String> = self
            .prefs
            .iter()
            .map(|(ch, b)| format!("{ch}:{b:.1}"))
            .collect();
        format!(
            "# Rimex Portable Configuration (Zero-Admin / No Registry)\n\
             model={}\n\
             assets={}\n\
             boshiamy_table={}\n\
             scheme={}\n\
             auto_space_en={}\n\
             zhuyin_tone_fuzzy={}\n\
             threads={}\n\
             beam_size={}\n\
             incognito={}\n\
             typo_tolerance={}\n\
             start_in_english={}\n\
             toggle_key={}\n\
             pref={}\n\
             theme={}\n",
            self.model,
            self.assets,
            self.boshiamy_table,
            self.scheme.as_str(),
            if self.auto_space_en { 1 } else { 0 },
            if self.zhuyin_tone_fuzzy { 1 } else { 0 },
            self.threads,
            self.beam_size,
            if self.incognito { 1 } else { 0 },
            if self.typo_tolerance { 1 } else { 0 },
            if self.start_in_english { 1 } else { 0 },
            self.toggle_key.as_str(),
            pref_str.join(","),
            self.theme
        )
    }

    #[allow(dead_code)]
    pub fn load_or_create(path: &Path) -> Self {
        if let Ok(raw) = fs::read_to_string(path) {
            Self::parse_str(&raw)
        } else {
            let cfg = Self::default();
            let _ = fs::write(path, cfg.to_ini_string());
            cfg
        }
    }

    #[allow(dead_code)]
    pub fn save(&self, path: &Path) {
        let _ = fs::write(path, self.to_ini_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ini_parse_and_roundtrip() {
        let raw = "\
# comment
model = rimex_26m_q4.rmx
assets = assets.rmx
scheme = zhuyin
auto_space_en = 0
zhuyin_tone_fuzzy = 0
threads = 6
beam_size = 12
incognito = 1
typo_tolerance = true
start_in_english = 0
toggle_key = ctrl_space
pref = 喔:2.0, 的:-0.5
theme = light
";
        let cfg = RimexConfig::parse_str(raw);
        assert_eq!(cfg.model, "rimex_26m_q4.rmx");
        assert_eq!(cfg.scheme, InputScheme::Zhuyin);
        assert!(!cfg.auto_space_en);
        assert!(!cfg.zhuyin_tone_fuzzy);
        assert_eq!(cfg.threads, 6);
        assert_eq!(cfg.beam_size, 12);
        assert!(cfg.incognito);
        assert!(cfg.typo_tolerance);
        assert!(!cfg.start_in_english);
        assert_eq!(cfg.toggle_key, ToggleKey::CtrlSpace);
        assert_eq!(cfg.theme, "light");
        assert_eq!(cfg.prefs.len(), 2);
        assert_eq!(cfg.prefs[0].0, "喔");

        let dumped = cfg.to_ini_string();
        let reparsed = RimexConfig::parse_str(&dumped);
        assert_eq!(reparsed.model, cfg.model);
        assert_eq!(reparsed.scheme, cfg.scheme);
        assert_eq!(reparsed.auto_space_en, cfg.auto_space_en);
        assert_eq!(reparsed.zhuyin_tone_fuzzy, cfg.zhuyin_tone_fuzzy);
        assert_eq!(reparsed.incognito, cfg.incognito);
        assert_eq!(reparsed.start_in_english, cfg.start_in_english);
        assert_eq!(reparsed.toggle_key, ToggleKey::CtrlSpace);
        assert_eq!(reparsed.theme, cfg.theme);
    }
}
