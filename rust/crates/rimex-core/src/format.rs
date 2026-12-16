//! Parsers for RMX1 (Q8_0/Q4_0 model weights) and RMXA (vocab, Xiaohe index+priors, phrases, rare Hanzi).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::english::EnglishEngine;

pub const RMX1_MAGIC: &[u8; 4] = b"RMX1";
pub const RMX1_VERSION: u32 = 1;
pub const QUANT_Q8_0: u32 = 1;
pub const QUANT_Q4_0_EMB_Q8: u32 = 2;
pub const GROUP_SIZE: usize = 32;
pub const Q8_BLOCK_BYTES: usize = 34;
pub const Q4_BLOCK_BYTES: usize = 18;

pub const RMXA_MAGIC: &[u8; 4] = b"RMXA";
pub const RMXA_VERSION_V1: u32 = 1;
pub const RMXA_VERSION_V2: u32 = 2;

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub quant_type: u32,
    pub group_size: usize,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
}

#[derive(Debug, Clone)]
pub struct QuantMatrix {
    pub rows: usize,
    pub cols: usize,
    pub is_q4: bool,
    pub data: Vec<u8>,
}

impl QuantMatrix {
    #[inline]
    pub fn blocks_per_row(&self) -> usize {
        self.cols / GROUP_SIZE
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.blocks_per_row() * if self.is_q4 { Q4_BLOCK_BYTES } else { Q8_BLOCK_BYTES }
    }
}

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: QuantMatrix,
    pub wk: QuantMatrix,
    pub wv: QuantMatrix,
    pub wo: QuantMatrix,
    pub ffn_norm: Vec<f32>,
    pub w1: QuantMatrix, // w_gate
    pub w2: QuantMatrix, // w_down
    pub w3: QuantMatrix, // w_up
}

#[derive(Debug, Clone)]
pub struct RmxModelWeights {
    pub cfg: ModelConfig,
    pub tok_emb: QuantMatrix, // Always Q8_0 (also used as tied lm_head)
    pub layers: Vec<LayerWeights>,
    pub norm_f: Vec<f32>,
}

impl RmxModelWeights {
    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| format!("Failed to read RMX1 file {:?}: {e}", path.as_ref()))?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 64 {
            return Err(format!("RMX1 file too short: {} bytes", raw.len()));
        }
        if &raw[0..4] != RMX1_MAGIC {
            return Err(format!("Invalid RMX1 magic: {:?}", &raw[0..4]));
        }
        let version = read_u32_le(raw, 4);
        if version != RMX1_VERSION {
            return Err(format!("Unsupported RMX1 version: {version}"));
        }
        let quant_type = read_u32_le(raw, 8);
        if quant_type != QUANT_Q8_0 && quant_type != QUANT_Q4_0_EMB_Q8 {
            return Err(format!("Unsupported quant_type: {quant_type}"));
        }
        let group_size = read_u32_le(raw, 12) as usize;
        if group_size != GROUP_SIZE {
            return Err(format!("Unsupported group_size: {group_size}"));
        }

        let cfg = ModelConfig {
            quant_type,
            group_size,
            vocab_size: read_u32_le(raw, 16) as usize,
            d_model: read_u32_le(raw, 20) as usize,
            n_layers: read_u32_le(raw, 24) as usize,
            n_heads: read_u32_le(raw, 28) as usize,
            n_kv_heads: read_u32_le(raw, 32) as usize,
            head_dim: read_u32_le(raw, 36) as usize,
            ffn_dim: read_u32_le(raw, 40) as usize,
            max_seq_len: read_u32_le(raw, 44) as usize,
            rope_theta: read_f32_le(raw, 48),
            norm_eps: read_f32_le(raw, 52),
        };

        let is_q4 = quant_type == QUANT_Q4_0_EMB_Q8;
        let mut pos = 64usize;

        let take_norm = |pos: &mut usize| -> Result<Vec<f32>, String> {
            let n_bytes = cfg.d_model * 4;
            if *pos + n_bytes > raw.len() {
                return Err("RMX1 truncated while reading norm".to_string());
            }
            let mut out = Vec::with_capacity(cfg.d_model);
            for i in 0..cfg.d_model {
                out.push(read_f32_le(raw, *pos + i * 4));
            }
            *pos += n_bytes;
            Ok(out)
        };

        let take_matrix = |pos: &mut usize, rows: usize, cols: usize, mat_q4: bool| -> Result<QuantMatrix, String> {
            if cols % GROUP_SIZE != 0 {
                return Err(format!("Matrix cols {cols} not divisible by {GROUP_SIZE}"));
            }
            let block_bytes = if mat_q4 { Q4_BLOCK_BYTES } else { Q8_BLOCK_BYTES };
            let n_bytes = rows * (cols / GROUP_SIZE) * block_bytes;
            if *pos + n_bytes > raw.len() {
                return Err("RMX1 truncated while reading weight matrix".to_string());
            }
            let data = raw[*pos..*pos + n_bytes].to_vec();
            *pos += n_bytes;
            Ok(QuantMatrix {
                rows,
                cols,
                is_q4: mat_q4,
                data,
            })
        };

        // tok_emb always Q8_0
        let tok_emb = take_matrix(&mut pos, cfg.vocab_size, cfg.d_model, false)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        for _ in 0..cfg.n_layers {
            let attn_norm = take_norm(&mut pos)?;
            let wq = take_matrix(&mut pos, q_dim, cfg.d_model, is_q4)?;
            let wk = take_matrix(&mut pos, kv_dim, cfg.d_model, is_q4)?;
            let wv = take_matrix(&mut pos, kv_dim, cfg.d_model, is_q4)?;
            let wo = take_matrix(&mut pos, cfg.d_model, q_dim, is_q4)?;
            let ffn_norm = take_norm(&mut pos)?;
            let w1 = take_matrix(&mut pos, cfg.ffn_dim, cfg.d_model, is_q4)?;
            let w2 = take_matrix(&mut pos, cfg.d_model, cfg.ffn_dim, is_q4)?;
            let w3 = take_matrix(&mut pos, cfg.ffn_dim, cfg.d_model, is_q4)?;
            layers.push(LayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                w1,
                w2,
                w3,
            });
        }
        let norm_f = take_norm(&mut pos)?;
        if pos != raw.len() {
            return Err(format!("RMX1 trailing bytes: parsed {pos} != {}", raw.len()));
        }

        Ok(Self {
            cfg,
            tok_emb,
            layers,
            norm_f,
        })
    }
}

#[derive(Debug, Clone)]
pub struct XiaoheCodeSpan {
    pub code: [u8; 2],
    pub start: usize,
    pub count: usize,
}

#[derive(Debug, Clone)]
pub struct XiaoheEntry {
    pub token_id: u16,
    pub prior: f32,
}

#[derive(Debug, Clone)]
pub struct RareCodeSpan {
    pub code: [u8; 2],
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone)]
pub struct RmxAssets {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, usize>,
    pub pad_id: usize,
    pub bos_id: usize,
    pub eos_id: usize,
    pub unk_id: usize,
    xiaohe_codes: Vec<XiaoheCodeSpan>,
    xiaohe_entries: Vec<XiaoheEntry>,
    phrase_offsets: Vec<u32>,
    phrase_weights: Vec<u16>,
    phrase_blob: Vec<u8>,
    rare_codes: Vec<RareCodeSpan>,
    rare_blob: Vec<u8>,
    toned_spans: Vec<([u8; 2], u8, usize, usize)>,
    toned_tokens: Vec<u16>,
    pub english: EnglishEngine,
}

impl RmxAssets {
    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| format!("Failed to read RMXA file {:?}: {e}", path.as_ref()))?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 64 {
            return Err("RMXA file too short".to_string());
        }
        if &raw[0..4] != RMXA_MAGIC {
            return Err(format!("Invalid RMXA magic: {:?}", &raw[0..4]));
        }
        let version = read_u32_le(raw, 4);
        if version != RMXA_VERSION_V1 && version != RMXA_VERSION_V2 {
            return Err(format!("Unsupported RMXA version: {version}"));
        }

        let vocab_size = read_u32_le(raw, 8) as usize;
        let n_codes = read_u32_le(raw, 12) as usize;
        let n_entries = read_u32_le(raw, 16) as usize;
        let n_phrases = read_u32_le(raw, 20) as usize;
        let n_rare = read_u32_le(raw, 24) as usize;

        let sec1_off = read_u32_le(raw, 28) as usize;
        let sec2_off = read_u32_le(raw, 32) as usize;
        let sec3_off = read_u32_le(raw, 36) as usize;
        let sec4_off = read_u32_le(raw, 40) as usize;

        let sec1_len = read_u32_le(raw, 44) as usize;
        let sec2_len = read_u32_le(raw, 48) as usize;
        let sec3_len = read_u32_le(raw, 52) as usize;
        let sec4_len = read_u32_le(raw, 56) as usize;

        if sec4_off + sec4_len > raw.len() {
            return Err("RMXA section extends past EOF".to_string());
        }

        // Section 1: Vocab
        let sec1 = &raw[sec1_off..sec1_off + sec1_len];
        let v_off_bytes = (vocab_size + 1) * 4;
        let v_blob = &sec1[v_off_bytes..];
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut token_to_id = HashMap::with_capacity(vocab_size);
        for i in 0..vocab_size {
            let s_off = read_u32_le(sec1, i * 4) as usize;
            let e_off = read_u32_le(sec1, (i + 1) * 4) as usize;
            let s = std::str::from_utf8(&v_blob[s_off..e_off])
                .map_err(|e| format!("Invalid UTF-8 in vocab token {i}: {e}"))?
                .to_string();
            token_to_id.insert(s.clone(), i);
            vocab.push(s);
        }

        // Section 2: Xiaohe Index + Priors
        let sec2 = &raw[sec2_off..sec2_off + sec2_len];
        let mut xiaohe_codes = Vec::with_capacity(n_codes);
        for i in 0..n_codes {
            let base = i * 12;
            let code = [sec2[base], sec2[base + 1]];
            let start = read_u32_le(sec2, base + 4) as usize;
            let count = read_u32_le(sec2, base + 8) as usize;
            xiaohe_codes.push(XiaoheCodeSpan { code, start, count });
        }
        let e_sec = &sec2[n_codes * 12..];
        let mut xiaohe_entries = Vec::with_capacity(n_entries);
        for j in 0..n_entries {
            let base = j * 8;
            let token_id = read_u16_le(e_sec, base);
            let prior = read_f32_le(e_sec, base + 4);
            xiaohe_entries.push(XiaoheEntry { token_id, prior });
        }

        // Section 3: Essay Phrases
        let sec3 = &raw[sec3_off..sec3_off + sec3_len];
        let p_off_bytes = (n_phrases + 1) * 4;
        let p_w_bytes = n_phrases * 2;
        let mut phrase_offsets = Vec::with_capacity(n_phrases + 1);
        for i in 0..=n_phrases {
            phrase_offsets.push(read_u32_le(sec3, i * 4));
        }
        let mut phrase_weights = Vec::with_capacity(n_phrases);
        let w_sec = &sec3[p_off_bytes..p_off_bytes + p_w_bytes];
        for i in 0..n_phrases {
            phrase_weights.push(read_u16_le(w_sec, i * 2));
        }
        let phrase_blob = sec3[p_off_bytes + p_w_bytes..].to_vec();

        // Section 4: Rare Hanzi
        let sec4 = &raw[sec4_off..sec4_off + sec4_len];
        let mut rare_codes = Vec::with_capacity(n_rare);
        for i in 0..n_rare {
            let base = i * 12;
            let code = [sec4[base], sec4[base + 1]];
            let byte_offset = read_u32_le(sec4, base + 4) as usize;
            let byte_len = read_u32_le(sec4, base + 8) as usize;
            rare_codes.push(RareCodeSpan {
                code,
                byte_offset,
                byte_len,
            });
        }
        let rare_blob = sec4[n_rare * 12..].to_vec();

        // Section 5 & 6 (RMXA v2 extension): Toned Xiaohe Index + 8,000-word English Dict
        let mut toned_spans: Vec<([u8; 2], u8, usize, usize)> = Vec::new();
        let mut toned_tokens: Vec<u16> = Vec::new();
        let mut english = EnglishEngine::new();
        let ext_off = read_u32_le(raw, 60) as usize;
        if version >= RMXA_VERSION_V2 && ext_off > 0 && ext_off + 16 <= raw.len() {
            let sec5_off = read_u32_le(raw, ext_off) as usize;
            let sec5_len = read_u32_le(raw, ext_off + 4) as usize;
            let sec6_off = read_u32_le(raw, ext_off + 8) as usize;
            let sec6_len = read_u32_le(raw, ext_off + 12) as usize;

            if sec5_len >= 4 && sec5_off + sec5_len <= raw.len() {
                let sec5 = &raw[sec5_off..sec5_off + sec5_len];
                let n_toned = read_u32_le(sec5, 0) as usize;
                toned_spans.reserve(n_toned);
                let mut pos = 4usize;
                for _ in 0..n_toned {
                    if pos + 5 > sec5.len() {
                        break;
                    }
                    let code = [sec5[pos], sec5[pos + 1]];
                    let tone = sec5[pos + 2];
                    let cnt = read_u16_le(sec5, pos + 3) as usize;
                    pos += 5;
                    if pos + cnt * 4 > sec5.len() {
                        break;
                    }
                    let start = toned_tokens.len();
                    for j in 0..cnt {
                        let tid = read_u32_le(sec5, pos + j * 4) as u16;
                        toned_tokens.push(tid);
                    }
                    pos += cnt * 4;
                    toned_spans.push((code, tone, start, cnt));
                }
            }
            if sec6_len >= 4 && sec6_off + sec6_len <= raw.len() {
                english = EnglishEngine::from_binary(&raw[sec6_off..sec6_off + sec6_len])?;
            }
        }

        Ok(Self {
            vocab,
            token_to_id,
            pad_id: 0,
            bos_id: 1,
            eos_id: 2,
            unk_id: 3,
            xiaohe_codes,
            xiaohe_entries,
            phrase_offsets,
            phrase_weights,
            phrase_blob,
            rare_codes,
            rare_blob,
            toned_spans,
            toned_tokens,
            english,
        })
    }

    #[inline]
    pub fn encode_text(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::with_capacity(text.chars().count());
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            let s = ch.encode_utf8(&mut buf);
            let tid = self.token_to_id.get(s).copied().unwrap_or(self.unk_id);
            ids.push(tid);
        }
        ids
    }

    #[inline]
    pub fn decode_tokens(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &tid in ids {
            if tid == self.pad_id || tid == self.bos_id || tid == self.eos_id {
                continue;
            }
            if let Some(tok) = self.vocab.get(tid) {
                out.push_str(tok);
            }
        }
        out
    }

    #[inline]
    pub fn lookup_xiaohe(&self, code: [u8; 2]) -> &[XiaoheEntry] {
        match self.xiaohe_codes.binary_search_by_key(&code, |s| s.code) {
            Ok(idx) => {
                let span = &self.xiaohe_codes[idx];
                &self.xiaohe_entries[span.start..span.start + span.count]
            }
            Err(_) => &[],
        }
    }

    /// Zero-allocation binary search directly over sorted UTF-8 phrase bytes.
    #[inline]
    pub fn lookup_phrase_bytes(&self, target: &[u8]) -> Option<f32> {
        let n = self.phrase_weights.len();
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let s_off = self.phrase_offsets[mid] as usize;
            let e_off = self.phrase_offsets[mid + 1] as usize;
            let slice = &self.phrase_blob[s_off..e_off];
            match slice.cmp(target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    return Some((self.phrase_weights[mid] as f32) / 65535.0);
                }
            }
        }
        None
    }

    #[inline]
    pub fn lookup_rare_hanzi_str(&self, code: [u8; 2]) -> &str {
        match self.rare_codes.binary_search_by_key(&code, |s| s.code) {
            Ok(idx) => {
                let span = &self.rare_codes[idx];
                let bytes = &self.rare_blob[span.byte_offset..span.byte_offset + span.byte_len];
                std::str::from_utf8(bytes).unwrap_or("")
            }
            Err(_) => "",
        }
    }

    pub fn phrase_count(&self) -> usize {
        self.phrase_weights.len()
    }

    pub fn rare_code_count(&self) -> usize {
        self.rare_codes.len()
    }

    #[inline]
    pub fn lookup_toned(&self, code: [u8; 2], tone: u8) -> &[u16] {
        if !(1..=5).contains(&tone) || self.toned_spans.is_empty() {
            return &[];
        }
        match self
            .toned_spans
            .binary_search_by_key(&(code, tone), |&(c, t, _, _)| (c, t))
        {
            Ok(idx) => {
                let (_, _, start, cnt) = self.toned_spans[idx];
                &self.toned_tokens[start..start + cnt]
            }
            Err(_) => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_rmx1_and_rmxa_assets() {
        let model_path = Path::new("../../../exports/rimex_8m_q8.rmx");
        let assets_path = Path::new("../../../exports/assets.rmx");
        assert!(model_path.exists() && assets_path.exists(), "missing exports");
        let weights = RmxModelWeights::load_file(model_path).unwrap();
        let assets = RmxAssets::load_file(assets_path).unwrap();
        assert_eq!(weights.cfg.vocab_size, assets.vocab.len());
        assert!(assets.vocab.len() >= 7000);
        assert_eq!(weights.cfg.d_model, 256);
        assert_eq!(weights.cfg.n_layers, 8);
        assert_eq!(weights.cfg.n_heads, 4);
        assert_eq!(weights.cfg.n_kv_heads, 2);
        assert!(assets.lookup_phrase_bytes("企鵝".as_bytes()).is_some());
        assert!(assets.lookup_phrase_bytes("補齊".as_bytes()).is_some());
        assert!(assets.lookup_phrase_bytes("動物園".as_bytes()).is_some());
        assert!(assets.lookup_phrase_bytes("雙拼".as_bytes()).is_some());

        let rare_yk = assets.lookup_rare_hanzi_str(*b"yk");
        assert!(rare_yk.contains('媖'), "expected 媖 in yk rare Hanzi: {rare_yk}");
        let rare_ph = assets.lookup_rare_hanzi_str(*b"ph");
        assert!(rare_ph.contains('龎'), "expected 龎 in ph rare Hanzi: {rare_ph}");
    }
}
