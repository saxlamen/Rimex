//! Input scheme front-ends for Rimex:
//! - Xiaohe Shuangpin (小鶴雙拼)
//! - Zhuyin / Bopomofo (注音 — Taiwan Standard Daqian keyboard layout)
//! - Quanpin / Full Pinyin (全拼 — DP/DAG syllable segmenter)
//!
//! Pure `std` only (zero external crate dependencies).

use std::collections::HashSet;

/// Supported Chinese input schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum InputScheme {
    #[default]
    Xiaohe,
    Zhuyin,
    Quanpin,
    Boshiamy,
}

impl InputScheme {
    pub fn as_str(self) -> &'static str {
        match self {
            InputScheme::Xiaohe => "xiaohe",
            InputScheme::Zhuyin => "zhuyin",
            InputScheme::Quanpin => "quanpin",
            InputScheme::Boshiamy => "boshiamy",
        }
    }

    pub fn from_str_lossy(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "xiaohe" | "shuangpin" | "sp" => Some(InputScheme::Xiaohe),
            "zhuyin" | "bopomofo" | "zy" => Some(InputScheme::Zhuyin),
            "quanpin" | "pinyin" | "qp" => Some(InputScheme::Quanpin),
            "boshiamy" | "wushuang" | "wuxiaomi" | "liu" | "bm" => Some(InputScheme::Boshiamy),
            _ => None,
        }
    }
}

/// Complete sorted table of all 411 legal Standard Xiaohe 2-byte syllable codes
/// (exact match to `src/rimex/shuangpin.py::VALID_XIAOHE_CODES`).
pub const VALID_XIAOHE_CODES: [&str; 411] = [
    "aa", "ah", "ai", "an", "ao",
    "ba", "bb", "bc", "bd", "bf", "bg", "bh", "bi", "bj", "bk", "bm", "bn", "bo", "bp", "bu", "bw",
    "ca", "cc", "cd", "ce", "cf", "cg", "ch", "ci", "cj", "co", "cr", "cs", "cu", "cv", "cy", "cz",
    "da", "dc", "dd", "de", "df", "dg", "dh", "di", "dj", "dk", "dm", "dn", "do", "dp", "dq", "dr", "ds", "du", "dv", "dw", "dx", "dy", "dz",
    "ee", "eg", "ei", "en", "er",
    "fa", "ff", "fg", "fh", "fj", "fo", "fu", "fw", "fz",
    "ga", "gc", "gd", "ge", "gf", "gg", "gh", "gj", "gk", "gl", "go", "gr", "gs", "gu", "gv", "gw", "gx", "gy", "gz",
    "ha", "hc", "hd", "he", "hf", "hg", "hh", "hj", "hk", "hl", "ho", "hr", "hs", "hu", "hv", "hw", "hx", "hy", "hz",
    "ia", "ic", "id", "ie", "if", "ig", "ih", "ii", "ij", "ik", "il", "io", "ir", "is", "iu", "iv", "ix", "iy", "iz",
    "jb", "ji", "jk", "jl", "jm", "jn", "jp", "jq", "jr", "js", "jt", "ju", "jx", "jy",
    "ka", "kc", "kd", "ke", "kf", "kg", "kh", "kj", "kk", "kl", "ko", "kr", "ks", "ku", "kv", "kw", "kx", "ky", "kz",
    "la", "lb", "lc", "ld", "le", "lg", "lh", "li", "lj", "lk", "ll", "lm", "ln", "lo", "lp", "lq", "lr", "ls", "lt", "lu", "lv", "lw", "lx", "ly", "lz",
    "ma", "mb", "mc", "md", "me", "mf", "mg", "mh", "mi", "mj", "mk", "mm", "mn", "mo", "mp", "mq", "mu", "mw", "mz",
    "na", "nb", "nc", "nd", "ne", "nf", "ng", "nh", "ni", "nj", "nk", "nl", "nm", "nn", "no", "np", "nq", "nr", "ns", "nt", "nu", "nv", "nw", "nz",
    "oo", "ou",
    "pa", "pb", "pc", "pd", "pf", "pg", "ph", "pi", "pj", "pk", "pm", "pn", "po", "pp", "pu", "pw", "pz",
    "qb", "qi", "qk", "ql", "qm", "qn", "qp", "qq", "qr", "qs", "qt", "qu", "qx", "qy",
    "rc", "re", "rf", "rg", "rh", "ri", "rj", "ro", "rr", "rs", "ru", "rv", "rx", "ry", "rz",
    "sa", "sc", "sd", "se", "sf", "sg", "sh", "si", "sj", "so", "sr", "ss", "su", "sv", "sy", "sz",
    "ta", "tc", "td", "te", "tg", "th", "ti", "tj", "tk", "tm", "tn", "to", "tp", "tr", "ts", "tu", "tv", "tw", "ty", "tz",
    "ua", "uc", "ud", "ue", "uf", "ug", "uh", "ui", "uj", "uk", "ul", "uo", "ur", "uu", "uv", "uw", "ux", "uy", "uz",
    "va", "vc", "vd", "ve", "vf", "vg", "vh", "vi", "vj", "vk", "vl", "vo", "vr", "vs", "vu", "vv", "vw", "vx", "vy", "vz",
    "wa", "wd", "wf", "wg", "wh", "wj", "wo", "wu", "ww",
    "xb", "xi", "xk", "xl", "xm", "xn", "xp", "xq", "xr", "xs", "xt", "xu", "xx", "xy",
    "ya", "yb", "yc", "yd", "ye", "yh", "yi", "yj", "yk", "yo", "yr", "ys", "yt", "yu", "yy", "yz",
    "za", "zc", "zd", "ze", "zf", "zg", "zh", "zi", "zj", "zo", "zr", "zs", "zu", "zv", "zw", "zy", "zz",
];

/// Complete table of legal Mandarin full-pinyin syllables (canonical ASCII, 'v' for ü after l/n).
pub const VALID_PINYINS: &[&str] = &[
    // Zero-initial
    "a", "o", "e", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er",
    // b
    "ba", "bo", "bai", "bei", "bao", "ban", "ben", "bang", "beng",
    "bi", "bie", "biao", "bian", "bin", "bing", "bu",
    // p
    "pa", "po", "pai", "pei", "pao", "pou", "pan", "pen", "pang", "peng",
    "pi", "pie", "piao", "pian", "pin", "ping", "pu",
    // m
    "ma", "mo", "me", "mai", "mei", "mao", "mou", "man", "men", "mang", "meng",
    "mi", "mie", "miao", "miu", "mian", "min", "ming", "mu",
    // f
    "fa", "fo", "fei", "fou", "fan", "fen", "fang", "feng", "fu",
    // d
    "da", "de", "dai", "dei", "dao", "dou", "dan", "den", "dang", "deng", "dong",
    "di", "dia", "die", "diao", "diu", "dian", "ding",
    "du", "duo", "dui", "duan", "dun",
    // t
    "ta", "te", "tai", "tei", "tao", "tou", "tan", "tang", "teng", "tong",
    "ti", "tie", "tiao", "tian", "ting",
    "tu", "tuo", "tui", "tuan", "tun",
    // n
    "na", "ne", "nai", "nei", "nao", "nou", "nan", "nen", "nang", "neng", "nong",
    "ni", "nie", "niao", "niu", "nian", "nin", "niang", "ning",
    "nu", "nuo", "nuan", "nv", "nve",
    // l
    "la", "lo", "le", "lai", "lei", "lao", "lou", "lan", "lang", "leng", "long",
    "li", "lia", "lie", "liao", "liu", "lian", "lin", "liang", "ling",
    "lu", "luo", "luan", "lun", "lv", "lve",
    // g
    "ga", "ge", "gai", "gei", "gao", "gou", "gan", "gen", "gang", "geng", "gong",
    "gu", "gua", "guo", "guai", "gui", "guan", "gun", "guang",
    // k
    "ka", "ke", "kai", "kei", "kao", "kou", "kan", "ken", "kang", "keng", "kong",
    "ku", "kua", "kuo", "kuai", "kui", "kuan", "kun", "kuang",
    // h
    "ha", "he", "hai", "hei", "hao", "hou", "han", "hen", "hang", "heng", "hong",
    "hu", "hua", "huo", "huai", "hui", "huan", "hun", "huang",
    // j
    "ji", "jia", "jie", "jiao", "jiu", "jian", "jin", "jiang", "jing", "jiong",
    "ju", "jue", "juan", "jun",
    // q
    "qi", "qia", "qie", "qiao", "qiu", "qian", "qin", "qiang", "qing", "qiong",
    "qu", "que", "quan", "qun",
    // x
    "xi", "xia", "xie", "xiao", "xiu", "xian", "xin", "xiang", "xing", "xiong",
    "xu", "xue", "xuan", "xun",
    // zh
    "zha", "zhe", "zhi", "zhai", "zhei", "zhao", "zhou", "zhan", "zhen", "zhang", "zheng", "zhong",
    "zhu", "zhua", "zhuo", "zhuai", "zhui", "zhuan", "zhun", "zhuang",
    // ch
    "cha", "che", "chi", "chai", "chao", "chou", "chan", "chen", "chang", "cheng", "chong",
    "chu", "chua", "chuo", "chuai", "chui", "chuan", "chun", "chuang",
    // sh
    "sha", "she", "shi", "shai", "shei", "shao", "shou", "shan", "shen", "shang", "sheng",
    "shu", "shua", "shuo", "shuai", "shui", "shuan", "shun", "shuang",
    // r
    "re", "ri", "rao", "rou", "ran", "ren", "rang", "reng", "rong",
    "ru", "rua", "ruo", "rui", "ruan", "run",
    // z
    "za", "ze", "zi", "zai", "zei", "zao", "zou", "zan", "zen", "zang", "zeng", "zong",
    "zu", "zuo", "zui", "zuan", "zun",
    // c
    "ca", "ce", "ci", "cai", "cao", "cou", "can", "cen", "cang", "ceng", "cong",
    "cu", "cuo", "cui", "cuan", "cun",
    // s
    "sa", "se", "si", "sai", "sao", "sou", "san", "sen", "sang", "seng", "song",
    "su", "suo", "sui", "suan", "sun",
    // y
    "ya", "yai", "yo", "ye", "yi", "yao", "you", "yan", "yin", "yang", "ying", "yong",
    "yu", "yue", "yuan", "yun",
    // w
    "wa", "wo", "wu", "wai", "wei", "wan", "wen", "wang", "weng",
];

#[inline]
pub fn is_valid_xiaohe(code: [u8; 2]) -> bool {
    let s = [code[0].to_ascii_lowercase(), code[1].to_ascii_lowercase()];
    if let Ok(text) = std::str::from_utf8(&s) {
        VALID_XIAOHE_CODES.binary_search(&text).is_ok()
    } else {
        false
    }
}

/// Normalize a full-pinyin syllable (e.g., `lue` -> `lve`, `nue` -> `nve`, `u:`/`ü` -> `v`).
pub fn normalize_pinyin(py: &str) -> Option<String> {
    let mut s = py.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    if s.ends_with(|c: char| c.is_ascii_digit()) {
        s.pop();
    }
    if s.contains("u:") {
        s = s.replace("u:", "v");
    }
    if s.contains('ü') {
        s = s.replace('ü', "v");
    }
    if s.len() >= 2 {
        let bytes = s.as_bytes();
        if matches!(bytes[0], b'j' | b'q' | b'x' | b'y') && bytes[1] == b'v' {
            s = format!("{}u{}", bytes[0] as char, &s[2..]);
        }
    }
    match s.as_str() {
        "lue" => Some("lve".to_string()),
        "nue" => Some("nve".to_string()),
        _ => Some(s),
    }
}

#[inline]
fn final_to_xiaohe_key(final_: &str) -> Option<u8> {
    match final_ {
        "iu" => Some(b'q'),
        "ei" => Some(b'w'),
        "e" => Some(b'e'),
        "uan" => Some(b'r'),
        "ue" | "ve" => Some(b't'),
        "un" => Some(b'y'),
        "u" => Some(b'u'),
        "i" => Some(b'i'),
        "uo" | "o" => Some(b'o'),
        "ie" => Some(b'p'),
        "a" => Some(b'a'),
        "ong" | "iong" => Some(b's'),
        "ai" => Some(b'd'),
        "en" => Some(b'f'),
        "eng" => Some(b'g'),
        "ang" => Some(b'h'),
        "an" => Some(b'j'),
        "uai" | "ing" => Some(b'k'),
        "uang" | "iang" => Some(b'l'),
        "ou" => Some(b'z'),
        "ia" | "ua" => Some(b'x'),
        "ao" => Some(b'c'),
        "ui" | "v" => Some(b'v'),
        "in" => Some(b'b'),
        "iao" => Some(b'n'),
        "ian" => Some(b'm'),
        _ => None,
    }
}

/// Convert a legal Mandarin full-pinyin syllable to its 2-byte Standard Xiaohe code.
pub fn pinyin_to_xiaohe_bytes(py: &str) -> Option<[u8; 2]> {
    let norm = normalize_pinyin(py)?;
    if !is_valid_pinyin(&norm) {
        return None;
    }
    let zero = match norm.as_str() {
        "a" => Some(*b"aa"),
        "o" => Some(*b"oo"),
        "e" => Some(*b"ee"),
        "ai" => Some(*b"ai"),
        "ei" => Some(*b"ei"),
        "ao" => Some(*b"ao"),
        "ou" => Some(*b"ou"),
        "an" => Some(*b"an"),
        "en" => Some(*b"en"),
        "er" => Some(*b"er"),
        "ang" => Some(*b"ah"),
        "eng" => Some(*b"eg"),
        _ => None,
    };
    if let Some(code) = zero {
        return Some(code);
    }

    let (ini_key, final_part) = if let Some(rest) = norm.strip_prefix("zh") {
        (b'v', rest)
    } else if let Some(rest) = norm.strip_prefix("ch") {
        (b'i', rest)
    } else if let Some(rest) = norm.strip_prefix("sh") {
        (b'u', rest)
    } else {
        let first = norm.as_bytes()[0];
        if !matches!(
            first,
            b'b' | b'p' | b'm' | b'f' | b'd' | b't' | b'n' | b'l' | b'g' | b'k' | b'h'
                | b'j' | b'q' | b'x' | b'r' | b'z' | b'c' | b's' | b'y' | b'w'
        ) {
            return None;
        }
        (first, &norm[1..])
    };

    let fin_key = final_to_xiaohe_key(final_part)?;
    Some([ini_key, fin_key])
}

/// Check if `py` is a canonical legal Mandarin pinyin syllable (or `lue`/`nue`).
#[inline]
pub fn is_valid_pinyin(py: &str) -> bool {
    let s = py.to_ascii_lowercase();
    let check = match s.as_str() {
        "lue" => "lve",
        "nue" => "nve",
        other => other,
    };
    VALID_PINYINS.contains(&check)
}

// ============================================================================
// A. Zhuyin / Bopomofo (注音 — Taiwan Standard Daqian Keyboard)
// ============================================================================

/// A single completed Zhuyin syllable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZhuyinSyllable {
    /// 2-byte Xiaohe syllable code (e.g. `*b"ni"`).
    pub code: [u8; 2],
    /// Mandarin tone: `1` (陰平), `2` (陽平), `3` (上聲), `4` (去聲), `5` (輕聲).
    pub tone: u8,
    /// Rendered Bopomofo symbols + tone mark (e.g. `"ㄋㄧˇ"`, `"ㄉㄜ˙"`, `"ㄧㄣ"`).
    pub display: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZhuyinKey {
    Initial(char),
    Medial(char),
    Final(char),
    Tone(u8),
}

/// Map a Taiwan Standard (Daqian) QWERTY key to its Zhuyin component or tone.
#[inline]
fn map_zhuyin_key(ch: char) -> Option<ZhuyinKey> {
    match ch.to_ascii_lowercase() {
        // 21 Initials
        '1' => Some(ZhuyinKey::Initial('ㄅ')),
        'q' => Some(ZhuyinKey::Initial('ㄆ')),
        'a' => Some(ZhuyinKey::Initial('ㄇ')),
        'z' => Some(ZhuyinKey::Initial('ㄈ')),
        '2' => Some(ZhuyinKey::Initial('ㄉ')),
        'w' => Some(ZhuyinKey::Initial('ㄊ')),
        's' => Some(ZhuyinKey::Initial('ㄋ')),
        'x' => Some(ZhuyinKey::Initial('ㄌ')),
        'e' => Some(ZhuyinKey::Initial('ㄍ')),
        'd' => Some(ZhuyinKey::Initial('ㄎ')),
        'c' => Some(ZhuyinKey::Initial('ㄏ')),
        'r' => Some(ZhuyinKey::Initial('ㄐ')),
        'f' => Some(ZhuyinKey::Initial('ㄑ')),
        'v' => Some(ZhuyinKey::Initial('ㄒ')),
        '5' => Some(ZhuyinKey::Initial('ㄓ')),
        't' => Some(ZhuyinKey::Initial('ㄔ')),
        'g' => Some(ZhuyinKey::Initial('ㄕ')),
        'b' => Some(ZhuyinKey::Initial('ㄖ')),
        'y' => Some(ZhuyinKey::Initial('ㄗ')),
        'h' => Some(ZhuyinKey::Initial('ㄘ')),
        'n' => Some(ZhuyinKey::Initial('ㄙ')),
        // 3 Medials
        'u' => Some(ZhuyinKey::Medial('ㄧ')),
        'j' => Some(ZhuyinKey::Medial('ㄨ')),
        'm' => Some(ZhuyinKey::Medial('ㄩ')),
        // 13 Finals
        '8' => Some(ZhuyinKey::Final('ㄚ')),
        'i' => Some(ZhuyinKey::Final('ㄛ')),
        'k' => Some(ZhuyinKey::Final('ㄜ')),
        ',' => Some(ZhuyinKey::Final('ㄝ')),
        '9' => Some(ZhuyinKey::Final('ㄞ')),
        'o' => Some(ZhuyinKey::Final('ㄟ')),
        'l' => Some(ZhuyinKey::Final('ㄠ')),
        '.' => Some(ZhuyinKey::Final('ㄡ')),
        '0' => Some(ZhuyinKey::Final('ㄢ')),
        'p' => Some(ZhuyinKey::Final('ㄣ')),
        ';' => Some(ZhuyinKey::Final('ㄤ')),
        '/' => Some(ZhuyinKey::Final('ㄥ')),
        '-' => Some(ZhuyinKey::Final('ㄦ')),
        // 5 Tones
        ' ' => Some(ZhuyinKey::Tone(1)),
        '6' => Some(ZhuyinKey::Tone(2)),
        '3' => Some(ZhuyinKey::Tone(3)),
        '4' => Some(ZhuyinKey::Tone(4)),
        '7' => Some(ZhuyinKey::Tone(5)),
        _ => None,
    }
}

#[inline]
fn tone_mark(tone: u8) -> &'static str {
    match tone {
        2 => "ˊ",
        3 => "ˇ",
        4 => "ˋ",
        5 => "˙",
        _ => "",
    }
}

/// Convert canonical `(initial, medial, final)` Bopomofo slots to canonical Mandarin pinyin.
///
/// Covers all legal Mandarin syllables (including `zhi/chi/shi/ri/zi/ci/si`, `yi/wu/yu`,
/// `bo/po/mo/fo`, `ju/qu/xu`, `lv/nv/lve/nve`, `er`, `yo`, `lo`, `yai`, and `ê`).
pub fn zhuyin_to_pinyin(
    initial: Option<char>,
    medial: Option<char>,
    final_: Option<char>,
) -> Option<&'static str> {
    let py = match (initial, medial, final_) {
        // Zero-initial (no medial)
        (None, None, Some('ㄚ')) => "a",
        (None, None, Some('ㄛ')) => "o",
        (None, None, Some('ㄜ')) => "e",
        (None, None, Some('ㄝ')) => "e",
        (None, None, Some('ㄞ')) => "ai",
        (None, None, Some('ㄟ')) => "ei",
        (None, None, Some('ㄠ')) => "ao",
        (None, None, Some('ㄡ')) => "ou",
        (None, None, Some('ㄢ')) => "an",
        (None, None, Some('ㄣ')) => "en",
        (None, None, Some('ㄤ')) => "ang",
        (None, None, Some('ㄥ')) => "eng",
        (None, None, Some('ㄦ')) => "er",

        // Zero-initial + ㄧ
        (None, Some('ㄧ'), None) => "yi",
        (None, Some('ㄧ'), Some('ㄚ')) => "ya",
        (None, Some('ㄧ'), Some('ㄛ')) => "yo",
        (None, Some('ㄧ'), Some('ㄝ')) => "ye",
        (None, Some('ㄧ'), Some('ㄞ')) => "yai",
        (None, Some('ㄧ'), Some('ㄠ')) => "yao",
        (None, Some('ㄧ'), Some('ㄡ')) => "you",
        (None, Some('ㄧ'), Some('ㄢ')) => "yan",
        (None, Some('ㄧ'), Some('ㄣ')) => "yin",
        (None, Some('ㄧ'), Some('ㄤ')) => "yang",
        (None, Some('ㄧ'), Some('ㄥ')) => "ying",

        // Zero-initial + ㄨ
        (None, Some('ㄨ'), None) => "wu",
        (None, Some('ㄨ'), Some('ㄚ')) => "wa",
        (None, Some('ㄨ'), Some('ㄛ')) => "wo",
        (None, Some('ㄨ'), Some('ㄞ')) => "wai",
        (None, Some('ㄨ'), Some('ㄟ')) => "wei",
        (None, Some('ㄨ'), Some('ㄢ')) => "wan",
        (None, Some('ㄨ'), Some('ㄣ')) => "wen",
        (None, Some('ㄨ'), Some('ㄤ')) => "wang",
        (None, Some('ㄨ'), Some('ㄥ')) => "weng",

        // Zero-initial + ㄩ
        (None, Some('ㄩ'), None) => "yu",
        (None, Some('ㄩ'), Some('ㄝ')) => "yue",
        (None, Some('ㄩ'), Some('ㄢ')) => "yuan",
        (None, Some('ㄩ'), Some('ㄣ')) => "yun",
        (None, Some('ㄩ'), Some('ㄥ')) => "yong",

        // ㄅ
        (Some('ㄅ'), None, Some('ㄚ')) => "ba",
        (Some('ㄅ'), None, Some('ㄛ')) => "bo",
        (Some('ㄅ'), None, Some('ㄞ')) => "bai",
        (Some('ㄅ'), None, Some('ㄟ')) => "bei",
        (Some('ㄅ'), None, Some('ㄠ')) => "bao",
        (Some('ㄅ'), None, Some('ㄢ')) => "ban",
        (Some('ㄅ'), None, Some('ㄣ')) => "ben",
        (Some('ㄅ'), None, Some('ㄤ')) => "bang",
        (Some('ㄅ'), None, Some('ㄥ')) => "beng",
        (Some('ㄅ'), Some('ㄧ'), None) => "bi",
        (Some('ㄅ'), Some('ㄧ'), Some('ㄝ')) => "bie",
        (Some('ㄅ'), Some('ㄧ'), Some('ㄠ')) => "biao",
        (Some('ㄅ'), Some('ㄧ'), Some('ㄢ')) => "bian",
        (Some('ㄅ'), Some('ㄧ'), Some('ㄣ')) => "bin",
        (Some('ㄅ'), Some('ㄧ'), Some('ㄥ')) => "bing",
        (Some('ㄅ'), Some('ㄨ'), None) => "bu",

        // ㄆ
        (Some('ㄆ'), None, Some('ㄚ')) => "pa",
        (Some('ㄆ'), None, Some('ㄛ')) => "po",
        (Some('ㄆ'), None, Some('ㄞ')) => "pai",
        (Some('ㄆ'), None, Some('ㄟ')) => "pei",
        (Some('ㄆ'), None, Some('ㄠ')) => "pao",
        (Some('ㄆ'), None, Some('ㄡ')) => "pou",
        (Some('ㄆ'), None, Some('ㄢ')) => "pan",
        (Some('ㄆ'), None, Some('ㄣ')) => "pen",
        (Some('ㄆ'), None, Some('ㄤ')) => "pang",
        (Some('ㄆ'), None, Some('ㄥ')) => "peng",
        (Some('ㄆ'), Some('ㄧ'), None) => "pi",
        (Some('ㄆ'), Some('ㄧ'), Some('ㄝ')) => "pie",
        (Some('ㄆ'), Some('ㄧ'), Some('ㄠ')) => "piao",
        (Some('ㄆ'), Some('ㄧ'), Some('ㄢ')) => "pian",
        (Some('ㄆ'), Some('ㄧ'), Some('ㄣ')) => "pin",
        (Some('ㄆ'), Some('ㄧ'), Some('ㄥ')) => "ping",
        (Some('ㄆ'), Some('ㄨ'), None) => "pu",

        // ㄇ
        (Some('ㄇ'), None, Some('ㄚ')) => "ma",
        (Some('ㄇ'), None, Some('ㄛ')) => "mo",
        (Some('ㄇ'), None, Some('ㄜ')) => "me",
        (Some('ㄇ'), None, Some('ㄞ')) => "mai",
        (Some('ㄇ'), None, Some('ㄟ')) => "mei",
        (Some('ㄇ'), None, Some('ㄠ')) => "mao",
        (Some('ㄇ'), None, Some('ㄡ')) => "mou",
        (Some('ㄇ'), None, Some('ㄢ')) => "man",
        (Some('ㄇ'), None, Some('ㄣ')) => "men",
        (Some('ㄇ'), None, Some('ㄤ')) => "mang",
        (Some('ㄇ'), None, Some('ㄥ')) => "meng",
        (Some('ㄇ'), Some('ㄧ'), None) => "mi",
        (Some('ㄇ'), Some('ㄧ'), Some('ㄝ')) => "mie",
        (Some('ㄇ'), Some('ㄧ'), Some('ㄠ')) => "miao",
        (Some('ㄇ'), Some('ㄧ'), Some('ㄡ')) => "miu",
        (Some('ㄇ'), Some('ㄧ'), Some('ㄢ')) => "mian",
        (Some('ㄇ'), Some('ㄧ'), Some('ㄣ')) => "min",
        (Some('ㄇ'), Some('ㄧ'), Some('ㄥ')) => "ming",
        (Some('ㄇ'), Some('ㄨ'), None) => "mu",

        // ㄈ
        (Some('ㄈ'), None, Some('ㄚ')) => "fa",
        (Some('ㄈ'), None, Some('ㄛ')) => "fo",
        (Some('ㄈ'), None, Some('ㄟ')) => "fei",
        (Some('ㄈ'), None, Some('ㄡ')) => "fou",
        (Some('ㄈ'), None, Some('ㄢ')) => "fan",
        (Some('ㄈ'), None, Some('ㄣ')) => "fen",
        (Some('ㄈ'), None, Some('ㄤ')) => "fang",
        (Some('ㄈ'), None, Some('ㄥ')) => "feng",
        (Some('ㄈ'), Some('ㄨ'), None) => "fu",

        // ㄉ
        (Some('ㄉ'), None, Some('ㄚ')) => "da",
        (Some('ㄉ'), None, Some('ㄜ')) => "de",
        (Some('ㄉ'), None, Some('ㄞ')) => "dai",
        (Some('ㄉ'), None, Some('ㄟ')) => "dei",
        (Some('ㄉ'), None, Some('ㄠ')) => "dao",
        (Some('ㄉ'), None, Some('ㄡ')) => "dou",
        (Some('ㄉ'), None, Some('ㄢ')) => "dan",
        (Some('ㄉ'), None, Some('ㄣ')) => "den",
        (Some('ㄉ'), None, Some('ㄤ')) => "dang",
        (Some('ㄉ'), None, Some('ㄥ')) => "deng",
        (Some('ㄉ'), Some('ㄧ'), None) => "di",
        (Some('ㄉ'), Some('ㄧ'), Some('ㄚ')) => "dia",
        (Some('ㄉ'), Some('ㄧ'), Some('ㄝ')) => "die",
        (Some('ㄉ'), Some('ㄧ'), Some('ㄠ')) => "diao",
        (Some('ㄉ'), Some('ㄧ'), Some('ㄡ')) => "diu",
        (Some('ㄉ'), Some('ㄧ'), Some('ㄢ')) => "dian",
        (Some('ㄉ'), Some('ㄧ'), Some('ㄥ')) => "ding",
        (Some('ㄉ'), Some('ㄨ'), None) => "du",
        (Some('ㄉ'), Some('ㄨ'), Some('ㄛ')) => "duo",
        (Some('ㄉ'), Some('ㄨ'), Some('ㄟ')) => "dui",
        (Some('ㄉ'), Some('ㄨ'), Some('ㄢ')) => "duan",
        (Some('ㄉ'), Some('ㄨ'), Some('ㄣ')) => "dun",
        (Some('ㄉ'), Some('ㄨ'), Some('ㄥ')) => "dong",

        // ㄊ
        (Some('ㄊ'), None, Some('ㄚ')) => "ta",
        (Some('ㄊ'), None, Some('ㄜ')) => "te",
        (Some('ㄊ'), None, Some('ㄞ')) => "tai",
        (Some('ㄊ'), None, Some('ㄟ')) => "tei",
        (Some('ㄊ'), None, Some('ㄠ')) => "tao",
        (Some('ㄊ'), None, Some('ㄡ')) => "tou",
        (Some('ㄊ'), None, Some('ㄢ')) => "tan",
        (Some('ㄊ'), None, Some('ㄤ')) => "tang",
        (Some('ㄊ'), None, Some('ㄥ')) => "teng",
        (Some('ㄊ'), Some('ㄧ'), None) => "ti",
        (Some('ㄊ'), Some('ㄧ'), Some('ㄝ')) => "tie",
        (Some('ㄊ'), Some('ㄧ'), Some('ㄠ')) => "tiao",
        (Some('ㄊ'), Some('ㄧ'), Some('ㄢ')) => "tian",
        (Some('ㄊ'), Some('ㄧ'), Some('ㄥ')) => "ting",
        (Some('ㄊ'), Some('ㄨ'), None) => "tu",
        (Some('ㄊ'), Some('ㄨ'), Some('ㄛ')) => "tuo",
        (Some('ㄊ'), Some('ㄨ'), Some('ㄟ')) => "tui",
        (Some('ㄊ'), Some('ㄨ'), Some('ㄢ')) => "tuan",
        (Some('ㄊ'), Some('ㄨ'), Some('ㄣ')) => "tun",
        (Some('ㄊ'), Some('ㄨ'), Some('ㄥ')) => "tong",

        // ㄋ
        (Some('ㄋ'), None, Some('ㄚ')) => "na",
        (Some('ㄋ'), None, Some('ㄜ')) => "ne",
        (Some('ㄋ'), None, Some('ㄞ')) => "nai",
        (Some('ㄋ'), None, Some('ㄟ')) => "nei",
        (Some('ㄋ'), None, Some('ㄠ')) => "nao",
        (Some('ㄋ'), None, Some('ㄡ')) => "nou",
        (Some('ㄋ'), None, Some('ㄢ')) => "nan",
        (Some('ㄋ'), None, Some('ㄣ')) => "nen",
        (Some('ㄋ'), None, Some('ㄤ')) => "nang",
        (Some('ㄋ'), None, Some('ㄥ')) => "neng",
        (Some('ㄋ'), Some('ㄧ'), None) => "ni",
        (Some('ㄋ'), Some('ㄧ'), Some('ㄝ')) => "nie",
        (Some('ㄋ'), Some('ㄧ'), Some('ㄠ')) => "niao",
        (Some('ㄋ'), Some('ㄧ'), Some('ㄡ')) => "niu",
        (Some('ㄋ'), Some('ㄧ'), Some('ㄢ')) => "nian",
        (Some('ㄋ'), Some('ㄧ'), Some('ㄣ')) => "nin",
        (Some('ㄋ'), Some('ㄧ'), Some('ㄤ')) => "niang",
        (Some('ㄋ'), Some('ㄧ'), Some('ㄥ')) => "ning",
        (Some('ㄋ'), Some('ㄨ'), None) => "nu",
        (Some('ㄋ'), Some('ㄨ'), Some('ㄛ')) => "nuo",
        (Some('ㄋ'), Some('ㄨ'), Some('ㄢ')) => "nuan",
        (Some('ㄋ'), Some('ㄨ'), Some('ㄥ')) => "nong",
        (Some('ㄋ'), Some('ㄩ'), None) => "nv",
        (Some('ㄋ'), Some('ㄩ'), Some('ㄝ')) => "nve",

        // ㄌ
        (Some('ㄌ'), None, Some('ㄚ')) => "la",
        (Some('ㄌ'), None, Some('ㄛ')) => "lo",
        (Some('ㄌ'), None, Some('ㄜ')) => "le",
        (Some('ㄌ'), None, Some('ㄞ')) => "lai",
        (Some('ㄌ'), None, Some('ㄟ')) => "lei",
        (Some('ㄌ'), None, Some('ㄠ')) => "lao",
        (Some('ㄌ'), None, Some('ㄡ')) => "lou",
        (Some('ㄌ'), None, Some('ㄢ')) => "lan",
        (Some('ㄌ'), None, Some('ㄤ')) => "lang",
        (Some('ㄌ'), None, Some('ㄥ')) => "leng",
        (Some('ㄌ'), Some('ㄧ'), None) => "li",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄚ')) => "lia",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄝ')) => "lie",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄠ')) => "liao",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄡ')) => "liu",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄢ')) => "lian",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄣ')) => "lin",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄤ')) => "liang",
        (Some('ㄌ'), Some('ㄧ'), Some('ㄥ')) => "ling",
        (Some('ㄌ'), Some('ㄨ'), None) => "lu",
        (Some('ㄌ'), Some('ㄨ'), Some('ㄛ')) => "luo",
        (Some('ㄌ'), Some('ㄨ'), Some('ㄢ')) => "luan",
        (Some('ㄌ'), Some('ㄨ'), Some('ㄣ')) => "lun",
        (Some('ㄌ'), Some('ㄨ'), Some('ㄥ')) => "long",
        (Some('ㄌ'), Some('ㄩ'), None) => "lv",
        (Some('ㄌ'), Some('ㄩ'), Some('ㄝ')) => "lve",

        // ㄍ
        (Some('ㄍ'), None, Some('ㄚ')) => "ga",
        (Some('ㄍ'), None, Some('ㄜ')) => "ge",
        (Some('ㄍ'), None, Some('ㄞ')) => "gai",
        (Some('ㄍ'), None, Some('ㄟ')) => "gei",
        (Some('ㄍ'), None, Some('ㄠ')) => "gao",
        (Some('ㄍ'), None, Some('ㄡ')) => "gou",
        (Some('ㄍ'), None, Some('ㄢ')) => "gan",
        (Some('ㄍ'), None, Some('ㄣ')) => "gen",
        (Some('ㄍ'), None, Some('ㄤ')) => "gang",
        (Some('ㄍ'), None, Some('ㄥ')) => "geng",
        (Some('ㄍ'), Some('ㄨ'), None) => "gu",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄚ')) => "gua",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄛ')) => "guo",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄞ')) => "guai",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄟ')) => "gui",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄢ')) => "guan",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄣ')) => "gun",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄤ')) => "guang",
        (Some('ㄍ'), Some('ㄨ'), Some('ㄥ')) => "gong",

        // ㄎ
        (Some('ㄎ'), None, Some('ㄚ')) => "ka",
        (Some('ㄎ'), None, Some('ㄜ')) => "ke",
        (Some('ㄎ'), None, Some('ㄞ')) => "kai",
        (Some('ㄎ'), None, Some('ㄟ')) => "kei",
        (Some('ㄎ'), None, Some('ㄠ')) => "kao",
        (Some('ㄎ'), None, Some('ㄡ')) => "kou",
        (Some('ㄎ'), None, Some('ㄢ')) => "kan",
        (Some('ㄎ'), None, Some('ㄣ')) => "ken",
        (Some('ㄎ'), None, Some('ㄤ')) => "kang",
        (Some('ㄎ'), None, Some('ㄥ')) => "keng",
        (Some('ㄎ'), Some('ㄨ'), None) => "ku",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄚ')) => "kua",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄛ')) => "kuo",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄞ')) => "kuai",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄟ')) => "kui",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄢ')) => "kuan",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄣ')) => "kun",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄤ')) => "kuang",
        (Some('ㄎ'), Some('ㄨ'), Some('ㄥ')) => "kong",

        // ㄏ
        (Some('ㄏ'), None, Some('ㄚ')) => "ha",
        (Some('ㄏ'), None, Some('ㄜ')) => "he",
        (Some('ㄏ'), None, Some('ㄞ')) => "hai",
        (Some('ㄏ'), None, Some('ㄟ')) => "hei",
        (Some('ㄏ'), None, Some('ㄠ')) => "hao",
        (Some('ㄏ'), None, Some('ㄡ')) => "hou",
        (Some('ㄏ'), None, Some('ㄢ')) => "han",
        (Some('ㄏ'), None, Some('ㄣ')) => "hen",
        (Some('ㄏ'), None, Some('ㄤ')) => "hang",
        (Some('ㄏ'), None, Some('ㄥ')) => "heng",
        (Some('ㄏ'), Some('ㄨ'), None) => "hu",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄚ')) => "hua",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄛ')) => "huo",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄞ')) => "huai",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄟ')) => "hui",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄢ')) => "huan",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄣ')) => "hun",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄤ')) => "huang",
        (Some('ㄏ'), Some('ㄨ'), Some('ㄥ')) => "hong",

        // ㄐ
        (Some('ㄐ'), Some('ㄧ'), None) => "ji",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄚ')) => "jia",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄝ')) => "jie",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄠ')) => "jiao",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄡ')) => "jiu",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄢ')) => "jian",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄣ')) => "jin",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄤ')) => "jiang",
        (Some('ㄐ'), Some('ㄧ'), Some('ㄥ')) => "jing",
        (Some('ㄐ'), Some('ㄩ'), None) => "ju",
        (Some('ㄐ'), Some('ㄩ'), Some('ㄝ')) => "jue",
        (Some('ㄐ'), Some('ㄩ'), Some('ㄢ')) => "juan",
        (Some('ㄐ'), Some('ㄩ'), Some('ㄣ')) => "jun",
        (Some('ㄐ'), Some('ㄩ'), Some('ㄥ')) => "jiong",

        // ㄑ
        (Some('ㄑ'), Some('ㄧ'), None) => "qi",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄚ')) => "qia",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄝ')) => "qie",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄠ')) => "qiao",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄡ')) => "qiu",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄢ')) => "qian",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄣ')) => "qin",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄤ')) => "qiang",
        (Some('ㄑ'), Some('ㄧ'), Some('ㄥ')) => "qing",
        (Some('ㄑ'), Some('ㄩ'), None) => "qu",
        (Some('ㄑ'), Some('ㄩ'), Some('ㄝ')) => "que",
        (Some('ㄑ'), Some('ㄩ'), Some('ㄢ')) => "quan",
        (Some('ㄑ'), Some('ㄩ'), Some('ㄣ')) => "qun",
        (Some('ㄑ'), Some('ㄩ'), Some('ㄥ')) => "qiong",

        // ㄒ
        (Some('ㄒ'), Some('ㄧ'), None) => "xi",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄚ')) => "xia",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄝ')) => "xie",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄠ')) => "xiao",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄡ')) => "xiu",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄢ')) => "xian",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄣ')) => "xin",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄤ')) => "xiang",
        (Some('ㄒ'), Some('ㄧ'), Some('ㄥ')) => "xing",
        (Some('ㄒ'), Some('ㄩ'), None) => "xu",
        (Some('ㄒ'), Some('ㄩ'), Some('ㄝ')) => "xue",
        (Some('ㄒ'), Some('ㄩ'), Some('ㄢ')) => "xuan",
        (Some('ㄒ'), Some('ㄩ'), Some('ㄣ')) => "xun",
        (Some('ㄒ'), Some('ㄩ'), Some('ㄥ')) => "xiong",

        // ㄓ
        (Some('ㄓ'), None, None) => "zhi",
        (Some('ㄓ'), None, Some('ㄚ')) => "zha",
        (Some('ㄓ'), None, Some('ㄜ')) => "zhe",
        (Some('ㄓ'), None, Some('ㄞ')) => "zhai",
        (Some('ㄓ'), None, Some('ㄟ')) => "zhei",
        (Some('ㄓ'), None, Some('ㄠ')) => "zhao",
        (Some('ㄓ'), None, Some('ㄡ')) => "zhou",
        (Some('ㄓ'), None, Some('ㄢ')) => "zhan",
        (Some('ㄓ'), None, Some('ㄣ')) => "zhen",
        (Some('ㄓ'), None, Some('ㄤ')) => "zhang",
        (Some('ㄓ'), None, Some('ㄥ')) => "zheng",
        (Some('ㄓ'), Some('ㄨ'), None) => "zhu",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄚ')) => "zhua",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄛ')) => "zhuo",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄞ')) => "zhuai",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄟ')) => "zhui",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄢ')) => "zhuan",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄣ')) => "zhun",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄤ')) => "zhuang",
        (Some('ㄓ'), Some('ㄨ'), Some('ㄥ')) => "zhong",

        // ㄔ
        (Some('ㄔ'), None, None) => "chi",
        (Some('ㄔ'), None, Some('ㄚ')) => "cha",
        (Some('ㄔ'), None, Some('ㄜ')) => "che",
        (Some('ㄔ'), None, Some('ㄞ')) => "chai",
        (Some('ㄔ'), None, Some('ㄠ')) => "chao",
        (Some('ㄔ'), None, Some('ㄡ')) => "chou",
        (Some('ㄔ'), None, Some('ㄢ')) => "chan",
        (Some('ㄔ'), None, Some('ㄣ')) => "chen",
        (Some('ㄔ'), None, Some('ㄤ')) => "chang",
        (Some('ㄔ'), None, Some('ㄥ')) => "cheng",
        (Some('ㄔ'), Some('ㄨ'), None) => "chu",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄚ')) => "chua",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄛ')) => "chuo",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄞ')) => "chuai",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄟ')) => "chui",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄢ')) => "chuan",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄣ')) => "chun",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄤ')) => "chuang",
        (Some('ㄔ'), Some('ㄨ'), Some('ㄥ')) => "chong",

        // ㄕ
        (Some('ㄕ'), None, None) => "shi",
        (Some('ㄕ'), None, Some('ㄚ')) => "sha",
        (Some('ㄕ'), None, Some('ㄜ')) => "she",
        (Some('ㄕ'), None, Some('ㄞ')) => "shai",
        (Some('ㄕ'), None, Some('ㄟ')) => "shei",
        (Some('ㄕ'), None, Some('ㄠ')) => "shao",
        (Some('ㄕ'), None, Some('ㄡ')) => "shou",
        (Some('ㄕ'), None, Some('ㄢ')) => "shan",
        (Some('ㄕ'), None, Some('ㄣ')) => "shen",
        (Some('ㄕ'), None, Some('ㄤ')) => "shang",
        (Some('ㄕ'), None, Some('ㄥ')) => "sheng",
        (Some('ㄕ'), Some('ㄨ'), None) => "shu",
        (Some('ㄕ'), Some('ㄨ'), Some('ㄚ')) => "shua",
        (Some('ㄕ'), Some('ㄨ'), Some('ㄛ')) => "shuo",
        (Some('ㄕ'), Some('ㄨ'), Some('ㄞ')) => "shuai",
        (Some('ㄕ'), Some('ㄨ'), Some('ㄟ')) => "shui",
        (Some('ㄕ'), Some('ㄨ'), Some('ㄢ')) => "shuan",
        (Some('ㄕ'), Some('ㄨ'), Some('ㄣ')) => "shun",
        (Some('ㄕ'), Some('ㄨ'), Some('ㄤ')) => "shuang",

        // ㄖ
        (Some('ㄖ'), None, None) => "ri",
        (Some('ㄖ'), None, Some('ㄜ')) => "re",
        (Some('ㄖ'), None, Some('ㄠ')) => "rao",
        (Some('ㄖ'), None, Some('ㄡ')) => "rou",
        (Some('ㄖ'), None, Some('ㄢ')) => "ran",
        (Some('ㄖ'), None, Some('ㄣ')) => "ren",
        (Some('ㄖ'), None, Some('ㄤ')) => "rang",
        (Some('ㄖ'), None, Some('ㄥ')) => "reng",
        (Some('ㄖ'), Some('ㄨ'), None) => "ru",
        (Some('ㄖ'), Some('ㄨ'), Some('ㄚ')) => "rua",
        (Some('ㄖ'), Some('ㄨ'), Some('ㄛ')) => "ruo",
        (Some('ㄖ'), Some('ㄨ'), Some('ㄟ')) => "rui",
        (Some('ㄖ'), Some('ㄨ'), Some('ㄢ')) => "ruan",
        (Some('ㄖ'), Some('ㄨ'), Some('ㄣ')) => "run",
        (Some('ㄖ'), Some('ㄨ'), Some('ㄥ')) => "rong",

        // ㄗ
        (Some('ㄗ'), None, None) => "zi",
        (Some('ㄗ'), None, Some('ㄚ')) => "za",
        (Some('ㄗ'), None, Some('ㄜ')) => "ze",
        (Some('ㄗ'), None, Some('ㄞ')) => "zai",
        (Some('ㄗ'), None, Some('ㄟ')) => "zei",
        (Some('ㄗ'), None, Some('ㄠ')) => "zao",
        (Some('ㄗ'), None, Some('ㄡ')) => "zou",
        (Some('ㄗ'), None, Some('ㄢ')) => "zan",
        (Some('ㄗ'), None, Some('ㄣ')) => "zen",
        (Some('ㄗ'), None, Some('ㄤ')) => "zang",
        (Some('ㄗ'), None, Some('ㄥ')) => "zeng",
        (Some('ㄗ'), Some('ㄨ'), None) => "zu",
        (Some('ㄗ'), Some('ㄨ'), Some('ㄛ')) => "zuo",
        (Some('ㄗ'), Some('ㄨ'), Some('ㄟ')) => "zui",
        (Some('ㄗ'), Some('ㄨ'), Some('ㄢ')) => "zuan",
        (Some('ㄗ'), Some('ㄨ'), Some('ㄣ')) => "zun",
        (Some('ㄗ'), Some('ㄨ'), Some('ㄥ')) => "zong",

        // ㄘ
        (Some('ㄘ'), None, None) => "ci",
        (Some('ㄘ'), None, Some('ㄚ')) => "ca",
        (Some('ㄘ'), None, Some('ㄜ')) => "ce",
        (Some('ㄘ'), None, Some('ㄞ')) => "cai",
        (Some('ㄘ'), None, Some('ㄠ')) => "cao",
        (Some('ㄘ'), None, Some('ㄡ')) => "cou",
        (Some('ㄘ'), None, Some('ㄢ')) => "can",
        (Some('ㄘ'), None, Some('ㄣ')) => "cen",
        (Some('ㄘ'), None, Some('ㄤ')) => "cang",
        (Some('ㄘ'), None, Some('ㄥ')) => "ceng",
        (Some('ㄘ'), Some('ㄨ'), None) => "cu",
        (Some('ㄘ'), Some('ㄨ'), Some('ㄛ')) => "cuo",
        (Some('ㄘ'), Some('ㄨ'), Some('ㄟ')) => "cui",
        (Some('ㄘ'), Some('ㄨ'), Some('ㄢ')) => "cuan",
        (Some('ㄘ'), Some('ㄨ'), Some('ㄣ')) => "cun",
        (Some('ㄘ'), Some('ㄨ'), Some('ㄥ')) => "cong",

        // ㄙ
        (Some('ㄙ'), None, None) => "si",
        (Some('ㄙ'), None, Some('ㄚ')) => "sa",
        (Some('ㄙ'), None, Some('ㄜ')) => "se",
        (Some('ㄙ'), None, Some('ㄞ')) => "sai",
        (Some('ㄙ'), None, Some('ㄠ')) => "sao",
        (Some('ㄙ'), None, Some('ㄡ')) => "sou",
        (Some('ㄙ'), None, Some('ㄢ')) => "san",
        (Some('ㄙ'), None, Some('ㄣ')) => "sen",
        (Some('ㄙ'), None, Some('ㄤ')) => "sang",
        (Some('ㄙ'), None, Some('ㄥ')) => "seng",
        (Some('ㄙ'), Some('ㄨ'), None) => "su",
        (Some('ㄙ'), Some('ㄨ'), Some('ㄛ')) => "suo",
        (Some('ㄙ'), Some('ㄨ'), Some('ㄟ')) => "sui",
        (Some('ㄙ'), Some('ㄨ'), Some('ㄢ')) => "suan",
        (Some('ㄙ'), Some('ㄨ'), Some('ㄣ')) => "sun",
        (Some('ㄙ'), Some('ㄨ'), Some('ㄥ')) => "song",

        _ => return None,
    };
    Some(py)
}

/// Convert canonical `(initial, medial, final)` Bopomofo slots directly to 2-byte Xiaohe code.
pub fn zhuyin_to_xiaohe(
    initial: Option<char>,
    medial: Option<char>,
    final_: Option<char>,
) -> Option<[u8; 2]> {
    let py = zhuyin_to_pinyin(initial, medial, final_)?;
    pinyin_to_xiaohe_bytes(py)
}

#[derive(Default)]
struct PendingZhuyin {
    initial: Option<char>,
    medial: Option<char>,
    final_: Option<char>,
}

impl PendingZhuyin {
    #[inline]
    fn is_empty(&self) -> bool {
        self.initial.is_none() && self.medial.is_none() && self.final_.is_none()
    }

    #[inline]
    fn clear(&mut self) {
        self.initial = None;
        self.medial = None;
        self.final_ = None;
    }

    fn render(&self) -> String {
        let mut s = String::with_capacity(12);
        if let Some(c) = self.initial {
            s.push(c);
        }
        if let Some(c) = self.medial {
            s.push(c);
        }
        if let Some(c) = self.final_ {
            s.push(c);
        }
        s
    }
}

/// Parse a continuous Taiwan Standard Zhuyin keystream into completed syllables
/// plus any incomplete pending Bopomofo display string.
///
/// Supports out-of-order key entry within a syllable (e.g. `u` before `1` or `1` before `u`)
/// and slot replacement if corrected before pressing a tone key.
pub fn parse_zhuyin_stream(keys: &str) -> (Vec<ZhuyinSyllable>, String) {
    let (with_spans, pending) = parse_zhuyin_stream_with_spans(keys);
    let syls = with_spans.into_iter().map(|(s, _)| s).collect();
    (syls, pending)
}

/// Same as `parse_zhuyin_stream`, also returning the end byte offset in `keys` for each syllable.
pub fn parse_zhuyin_stream_with_spans(keys: &str) -> (Vec<(ZhuyinSyllable, usize)>, String) {
    parse_zhuyin_stream_with_options(keys, false, false)
}

/// Extended Zhuyin parser supporting optional toneless syllable splitting
/// (e.g. `sucl` -> `ni(0) + hao(0)`) and finalizing a valid trailing syllable.
pub fn parse_zhuyin_stream_with_options(
    keys: &str,
    allow_toneless_split: bool,
    finalize_pending: bool,
) -> (Vec<(ZhuyinSyllable, usize)>, String) {
    let mut syllables = Vec::new();
    let mut pending = PendingZhuyin::default();

    let flush_toneless = |pending: &mut PendingZhuyin,
                          end_byte: usize,
                          syllables: &mut Vec<(ZhuyinSyllable, usize)>| {
        if let Some(code) = zhuyin_to_xiaohe(pending.initial, pending.medial, pending.final_) {
            let display = pending.render();
            syllables.push((
                ZhuyinSyllable {
                    code,
                    tone: 0,
                    display,
                },
                end_byte,
            ));
            pending.clear();
            true
        } else {
            false
        }
    };

    for (idx, ch) in keys.char_indices() {
        let Some(mapped) = map_zhuyin_key(ch) else {
            continue;
        };
        match mapped {
            ZhuyinKey::Initial(sym) => {
                if allow_toneless_split && !pending.is_empty() {
                    let can_merge = pending.initial.is_none()
                        && zhuyin_to_xiaohe(Some(sym), pending.medial, pending.final_).is_some();
                    if !can_merge {
                        let _ = flush_toneless(&mut pending, idx, &mut syllables);
                    }
                }
                pending.initial = Some(sym);
            }
            ZhuyinKey::Medial(sym) => {
                if allow_toneless_split && !pending.is_empty() {
                    let can_merge = pending.medial.is_none()
                        && zhuyin_to_xiaohe(pending.initial, Some(sym), pending.final_).is_some();
                    if !can_merge {
                        let _ = flush_toneless(&mut pending, idx, &mut syllables);
                    }
                }
                pending.medial = Some(sym);
            }
            ZhuyinKey::Final(sym) => {
                if allow_toneless_split && !pending.is_empty() {
                    let can_merge = pending.final_.is_none()
                        && zhuyin_to_xiaohe(pending.initial, pending.medial, Some(sym)).is_some();
                    if !can_merge {
                        let _ = flush_toneless(&mut pending, idx, &mut syllables);
                    }
                }
                pending.final_ = Some(sym);
            }
            ZhuyinKey::Tone(tone) => {
                if pending.is_empty() {
                    continue;
                }
                if let Some(code) = zhuyin_to_xiaohe(pending.initial, pending.medial, pending.final_)
                {
                    let mut display = pending.render();
                    display.push_str(tone_mark(tone));
                    syllables.push((
                        ZhuyinSyllable {
                            code,
                            tone,
                            display,
                        },
                        idx + ch.len_utf8(),
                    ));
                }
                pending.clear();
            }
        }
    }

    if finalize_pending && !pending.is_empty() {
        let _ = flush_toneless(&mut pending, keys.len(), &mut syllables);
    }

    (syllables, pending.render())
}

// ============================================================================
// B. Quanpin / Full Pinyin (全拼 — DP / Prefix-DAG Segmenter)
// ============================================================================

/// Return true if `s` (already normalized lowercase) is a prefix of at least one legal pinyin.
pub fn is_valid_pinyin_prefix(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let norm = match s {
        "lue" => "lve",
        "nue" => "nve",
        other => other,
    };
    VALID_PINYINS.iter().any(|py| py.starts_with(norm))
}

#[derive(Clone)]
struct SegCandidate {
    codes: Vec<[u8; 2]>,
    rem: String,
    first_len: usize,
}

fn segment_chunk_top_k(chunk: &str, max_paths: usize) -> Vec<SegCandidate> {
    let n = chunk.len();
    if n == 0 {
        return vec![SegCandidate {
            codes: Vec::new(),
            rem: String::new(),
            first_len: 0,
        }];
    }
    if !chunk.bytes().all(|b| b.is_ascii_lowercase()) {
        return Vec::new();
    }

    // Standard full pinyin syllables are 1..=6 bytes long (e.g. "zhuang").
    let max_syl_len = 6usize;
    let keep_k = max_paths.max(8);

    // dp[i] holds up to `keep_k` best paths covering chunk[0..i].
    let mut dp: Vec<Vec<(Vec<[u8; 2]>, usize)>> = vec![Vec::new(); n + 1];
    dp[0].push((Vec::new(), 0));

    for i in 0..n {
        if dp[i].is_empty() {
            continue;
        }
        let max_j = (i + max_syl_len).min(n);
        // Iterate longer spans first so greedy-leftmost-longest paths are favored on ties.
        for j in (i + 1)..=max_j {
            let sub = &chunk[i..j];
            let Some(code) = pinyin_to_xiaohe_bytes(sub) else {
                continue;
            };
            let existing_snapshot = dp[i].clone();
            for (path, first_len) in existing_snapshot {
                let mut next = path;
                next.push(code);
                let next_first = if first_len == 0 { j - i } else { first_len };
                dp[j].push((next, next_first));
            }
            if dp[j].len() > keep_k * 2 {
                dp[j].sort_by(|a, b| {
                    a.0.len()
                        .cmp(&b.0.len())
                        .then_with(|| b.1.cmp(&a.1))
                });
                dp[j].truncate(keep_k);
            }
        }
    }

    if !dp[n].is_empty() {
        let mut complete: Vec<SegCandidate> = dp[n]
            .iter()
            .map(|(codes, first_len)| SegCandidate {
                codes: codes.clone(),
                rem: String::new(),
                first_len: *first_len,
            })
            .collect();
        complete.sort_by(|a, b| {
            a.codes
                .len()
                .cmp(&b.codes.len())
                .then_with(|| b.first_len.cmp(&a.first_len))
        });
        // Deduplicate identical code sequences while preserving rank order.
        let mut seen = HashSet::new();
        complete.retain(|c| seen.insert(c.codes.clone()));
        complete.truncate(max_paths);
        return complete;
    }

    // No complete cover: check partial trailing prefixes chunk[k..n] (largest k, fewest syls).
    let mut partials: Vec<SegCandidate> = Vec::new();
    for k in (0..n).rev() {
        if dp[k].is_empty() {
            continue;
        }
        let rem = &chunk[k..n];
        if !is_valid_pinyin_prefix(rem) {
            continue;
        }
        for (codes, first_len) in &dp[k] {
            partials.push(SegCandidate {
                codes: codes.clone(),
                rem: rem.to_string(),
                first_len: *first_len,
            });
        }
    }

    partials.sort_by(|a, b| {
        a.codes
            .len()
            .cmp(&b.codes.len())
            .then_with(|| a.rem.len().cmp(&b.rem.len()))
            .then_with(|| b.first_len.cmp(&a.first_len))
    });
    let mut seen = HashSet::new();
    partials.retain(|c| seen.insert((c.codes.clone(), c.rem.clone())));
    partials.truncate(max_paths);
    partials
}

/// Segment a full-pinyin keystream into top-K candidate Xiaohe code sequences
/// plus any trailing incomplete pinyin prefix.
///
/// Supports `'` manual syllable separator (e.g. `"xi'an"`, `"fang'an"`).
pub fn segment_quanpin_top_paths(
    keys: &str,
    max_paths: usize,
) -> Vec<(Vec<[u8; 2]>, String)> {
    if max_paths == 0 {
        return Vec::new();
    }
    let cleaned = keys.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        return vec![(Vec::new(), String::new())];
    }
    if !cleaned
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b == b'\'')
    {
        return Vec::new();
    }

    let parts: Vec<&str> = cleaned.split('\'').collect();
    let mut acc: Vec<SegCandidate> = vec![SegCandidate {
        codes: Vec::new(),
        rem: String::new(),
        first_len: 0,
    }];

    for (idx, part) in parts.iter().enumerate() {
        let is_last = idx + 1 == parts.len();
        if part.is_empty() {
            continue;
        }
        let chunk_cands = segment_chunk_top_k(part, max_paths.max(4));
        if chunk_cands.is_empty() {
            return Vec::new();
        }
        let mut next_acc: Vec<SegCandidate> = Vec::new();
        for base in &acc {
            if !base.rem.is_empty() {
                // Non-final chunk must be a complete syllable sequence before `'`.
                continue;
            }
            for c in &chunk_cands {
                if !is_last && !c.rem.is_empty() {
                    continue;
                }
                let mut combined = base.codes.clone();
                combined.extend_from_slice(&c.codes);
                next_acc.push(SegCandidate {
                    codes: combined,
                    rem: c.rem.clone(),
                    first_len: if base.first_len == 0 {
                        c.first_len
                    } else {
                        base.first_len
                    },
                });
            }
        }
        if next_acc.is_empty() {
            return Vec::new();
        }
        next_acc.sort_by(|a, b| {
            a.rem
                .is_empty()
                .cmp(&b.rem.is_empty())
                .reverse()
                .then_with(|| a.codes.len().cmp(&b.codes.len()))
                .then_with(|| a.rem.len().cmp(&b.rem.len()))
                .then_with(|| b.first_len.cmp(&a.first_len))
        });
        let mut seen = HashSet::new();
        next_acc.retain(|c| seen.insert((c.codes.clone(), c.rem.clone())));
        next_acc.truncate(max_paths);
        acc = next_acc;
    }

    acc.into_iter().map(|c| (c.codes, c.rem)).collect()
}

/// Segment a full-pinyin keystream into its best Xiaohe code sequence plus any
/// trailing incomplete prefix.
///
/// If the keystream contains illegal pinyin sequences (e.g. `"rust"`, `"docker"`),
/// returns `(Vec::new(), keys_lower)`.
pub fn segment_quanpin(keys: &str) -> (Vec<[u8; 2]>, String) {
    let cleaned = keys.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        return (Vec::new(), String::new());
    }
    let paths = segment_quanpin_top_paths(&cleaned, 1);
    if let Some(best) = paths.into_iter().next() {
        best
    } else {
        (Vec::new(), cleaned)
    }
}

/// Segment full-pinyin keystream returning `(xiaohe_code, end_byte_offset_in_cleaned)` pairs.
pub fn segment_quanpin_with_spans(keys: &str) -> (Vec<([u8; 2], usize)>, String) {
    let cleaned = keys.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        return (Vec::new(), String::new());
    }
    let (codes, rem) = segment_quanpin(&cleaned);
    if codes.is_empty() {
        return (Vec::new(), rem);
    }
    // Recover greedy syllable end byte offsets matching `codes` in `cleaned`.
    let complete_part = &cleaned[..cleaned.len().saturating_sub(rem.len())];
    let mut spans = Vec::with_capacity(codes.len());
    let mut pos = 0usize;
    let bytes = complete_part.as_bytes();
    for (idx, &code) in codes.iter().enumerate() {
        while pos < bytes.len() && bytes[pos] == b'\'' {
            pos += 1;
        }
        let mut found_end = None;
        let max_j = (pos + 6).min(bytes.len());
        // Try longest span matching `code` whose remainder can still produce the remaining codes.
        for j in (pos + 1)..=max_j {
            if bytes[pos..j].contains(&b'\'') {
                break;
            }
            if pinyin_to_xiaohe_bytes(&complete_part[pos..j]) == Some(code) {
                let tail = &complete_part[j..];
                if idx + 1 == codes.len() {
                    if tail.trim_matches('\'').is_empty() {
                        found_end = Some(j);
                        break;
                    }
                } else {
                    let (rest_codes, rest_rem) = segment_quanpin(tail);
                    if rest_rem.is_empty() && rest_codes == codes[idx + 1..] {
                        found_end = Some(j);
                        break;
                    }
                }
            }
        }
        let end = found_end.unwrap_or_else(|| (pos + 1).min(complete_part.len()));
        spans.push((code, end));
        pos = end;
    }
    (spans, rem)
}

/// Return true if `keys` can be parsed as zero or more valid full-pinyin syllables
/// plus an optional valid trailing pinyin prefix (e.g. `"jint"` -> true, `"rust"` -> false).
pub fn is_valid_quanpin_stream(keys: &str) -> bool {
    let cleaned = keys.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        return true;
    }
    !segment_quanpin_top_paths(&cleaned, 1).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_411_xiaohe_codes_covered_by_zhuyin_and_pinyin() {
        // Every legal pinyin in VALID_PINYINS must map to a valid Xiaohe code.
        for &py in VALID_PINYINS {
            let code = pinyin_to_xiaohe_bytes(py)
                .unwrap_or_else(|| panic!("Failed pinyin_to_xiaohe_bytes({py:?})"));
            assert!(is_valid_xiaohe(code), "Invalid Xiaohe for {py:?}");
        }

        // Enumerate every Zhuyin (initial, medial, final) combination and verify roundtrip.
        let initials: [Option<char>; 22] = [
            None,
            Some('ㄅ'), Some('ㄆ'), Some('ㄇ'), Some('ㄈ'),
            Some('ㄉ'), Some('ㄊ'), Some('ㄋ'), Some('ㄌ'),
            Some('ㄍ'), Some('ㄎ'), Some('ㄏ'),
            Some('ㄐ'), Some('ㄑ'), Some('ㄒ'),
            Some('ㄓ'), Some('ㄔ'), Some('ㄕ'), Some('ㄖ'),
            Some('ㄗ'), Some('ㄘ'), Some('ㄙ'),
        ];
        let medials: [Option<char>; 4] = [None, Some('ㄧ'), Some('ㄨ'), Some('ㄩ')];
        let finals: [Option<char>; 14] = [
            None,
            Some('ㄚ'), Some('ㄛ'), Some('ㄜ'), Some('ㄝ'),
            Some('ㄞ'), Some('ㄟ'), Some('ㄠ'), Some('ㄡ'),
            Some('ㄢ'), Some('ㄣ'), Some('ㄤ'), Some('ㄥ'),
            Some('ㄦ'),
        ];

        let mut covered_pinyins = HashSet::new();
        let mut covered_xiaohe = HashSet::new();
        for &ini in &initials {
            for &med in &medials {
                for &fin in &finals {
                    if let Some(py) = zhuyin_to_pinyin(ini, med, fin) {
                        assert!(is_valid_pinyin(py), "Zhuyin mapped to invalid pinyin {py:?}");
                        let code = zhuyin_to_xiaohe(ini, med, fin)
                            .unwrap_or_else(|| panic!("No xiaohe for {py:?}"));
                        let code_str = std::str::from_utf8(&code).unwrap().to_string();
                        assert!(
                            VALID_XIAOHE_CODES.contains(&code_str.as_str()),
                            "Unknown xiaohe {code_str:?}"
                        );
                        covered_pinyins.insert(py);
                        covered_xiaohe.insert(code_str);
                    }
                }
            }
        }

        // All 409 legal Mandarin pinyins and all 411 Xiaohe codes must be covered!
        for &py in VALID_PINYINS {
            assert!(
                covered_pinyins.contains(py),
                "Missing Zhuyin mapping for legal pinyin {py:?}"
            );
        }
        for &code in &VALID_XIAOHE_CODES {
            assert!(
                covered_xiaohe.contains(code),
                "Missing Zhuyin coverage for Xiaohe code {code:?}"
            );
        }
        assert_eq!(covered_xiaohe.len(), 411);
    }

    #[test]
    fn test_zhuyin_keystream_examples_and_out_of_order() {
        // "su3cl3" -> 你好
        let (syls, rem) = parse_zhuyin_stream("su3cl3");
        assert!(rem.is_empty());
        assert_eq!(
            syls,
            vec![
                ZhuyinSyllable { code: *b"ni", tone: 3, display: "ㄋㄧˇ".to_string() },
                ZhuyinSyllable { code: *b"hc", tone: 3, display: "ㄏㄠˇ".to_string() },
            ]
        );

        // "ji3" -> 我 (ㄨㄛˇ)
        let (syls, rem) = parse_zhuyin_stream("ji3");
        assert!(rem.is_empty());
        assert_eq!(syls, vec![ZhuyinSyllable { code: *b"wo", tone: 3, display: "ㄨㄛˇ".to_string() }]);

        // "2k7" -> 的 (ㄉㄜ˙)
        let (syls, rem) = parse_zhuyin_stream("2k7");
        assert!(rem.is_empty());
        assert_eq!(syls, vec![ZhuyinSyllable { code: *b"de", tone: 5, display: "ㄉㄜ˙".to_string() }]);

        // "5k4" -> 這 (ㄓㄜˋ)
        let (syls, rem) = parse_zhuyin_stream("5k4");
        assert!(rem.is_empty());
        assert_eq!(syls, vec![ZhuyinSyllable { code: *b"ve", tone: 4, display: "ㄓㄜˋ".to_string() }]);

        // "5j4up " -> 注音 (ㄓㄨˋ ㄧㄣ)
        let (syls, rem) = parse_zhuyin_stream("5j4up ");
        assert!(rem.is_empty());
        assert_eq!(
            syls,
            vec![
                ZhuyinSyllable { code: *b"vu", tone: 4, display: "ㄓㄨˋ".to_string() },
                ZhuyinSyllable { code: *b"yb", tone: 1, display: "ㄧㄣ".to_string() },
            ]
        );

        // "54" -> ㄓˋ (zhi4), whereas "5u4" -> invalid (ㄓ doesn't take ㄧ)
        let (syls, rem) = parse_zhuyin_stream("54");
        assert!(rem.is_empty());
        assert_eq!(syls, vec![ZhuyinSyllable { code: *b"vi", tone: 4, display: "ㄓˋ".to_string() }]);
        let (invalid, rem) = parse_zhuyin_stream("5u4");
        assert!(invalid.is_empty());
        assert!(rem.is_empty());

        // "ek4" -> 個 (ㄍㄜˋ), whereas "e4" is invalid (ㄍ alone has no vowel)
        let (syls, _) = parse_zhuyin_stream("ek4");
        assert_eq!(syls, vec![ZhuyinSyllable { code: *b"ge", tone: 4, display: "ㄍㄜˋ".to_string() }]);
        let (invalid_e4, _) = parse_zhuyin_stream("e4");
        assert!(invalid_e4.is_empty());

        // Out-of-order normalization & slot correction + pending preedit
        let (syls, rem) = parse_zhuyin_stream("us3l2c");
        assert_eq!(syls, vec![ZhuyinSyllable { code: *b"ni", tone: 3, display: "ㄋㄧˇ".to_string() }]);
        // 'l' (ㄠ) then '2' (ㄉ) then 'c' (ㄏ overrides ㄉ) -> pending "ㄏㄠ"
        assert_eq!(rem, "ㄏㄠ");

        // Special Zhuyin syllables: ong = ㄨ+ㄥ, jiong = ㄐ+ㄩ+ㄥ, yong = ㄩ+ㄥ, er = ㄦ, yai = ㄧ+ㄞ
        let (specials, rem) = parse_zhuyin_stream("2j/4rm/6m/4-4u96");
        assert!(rem.is_empty());
        let codes: Vec<[u8; 2]> = specials.iter().map(|s| s.code).collect();
        assert_eq!(codes, vec![*b"ds", *b"js", *b"ys", *b"er", *b"yd"]);
    }

    #[test]
    fn test_quanpin_segmentation_and_ambiguity() {
        let (codes, rem) = segment_quanpin("jintiantianqihenhao");
        assert!(rem.is_empty());
        assert_eq!(codes, vec![*b"jb", *b"tm", *b"tm", *b"qi", *b"hf", *b"hc"]);

        let (codes, rem) = segment_quanpin("zhongwen");
        assert!(rem.is_empty());
        assert_eq!(codes, vec![*b"vs", *b"wf"]);

        let (codes, rem) = segment_quanpin("shuangpin");
        assert!(rem.is_empty());
        assert_eq!(codes, vec![*b"ul", *b"pb"]);

        let (codes, rem) = segment_quanpin("nvren");
        assert!(rem.is_empty());
        assert_eq!(codes, vec![*b"nv", *b"rf"]);

        let (codes, rem) = segment_quanpin("lve");
        assert!(rem.is_empty());
        assert_eq!(codes, vec![*b"lt"]);

        // Manual apostrophe separators
        let (codes, rem) = segment_quanpin("xi'an");
        assert!(rem.is_empty());
        assert_eq!(codes, vec![*b"xi", *b"an"]);

        let (codes, rem) = segment_quanpin("fang'an");
        assert!(rem.is_empty());
        assert_eq!(codes, vec![*b"fh", *b"an"]);

        // Ambiguity top paths
        let xian_paths = segment_quanpin_top_paths("xian", 4);
        assert!(xian_paths.iter().any(|(c, r)| c == &[*b"xm"] && r.is_empty()));
        assert!(xian_paths.iter().any(|(c, r)| c == &[*b"xi", *b"an"] && r.is_empty()));
        assert_eq!(xian_paths[0].0, vec![*b"xm"]); // 1 syllable beats 2 syllables

        let fangan_paths = segment_quanpin_top_paths("fangan", 4);
        assert!(fangan_paths.iter().any(|(c, r)| c == &[*b"fh", *b"an"] && r.is_empty()));
        assert!(fangan_paths.iter().any(|(c, r)| c == &[*b"fj", *b"gj"] && r.is_empty()));

        // Partial trailing prefixes
        assert_eq!(segment_quanpin("jint"), (vec![*b"jb"], "t".to_string()));
        assert_eq!(segment_quanpin("zhongw"), (vec![*b"vs"], "w".to_string()));
        assert_eq!(segment_quanpin("zhon"), (vec![], "zhon".to_string()));
        assert!(is_valid_quanpin_stream("jint"));
        assert!(is_valid_quanpin_stream("zhongw"));
        assert!(is_valid_quanpin_stream("zhon"));

        // Non-pinyin English words must fail Quanpin validation
        assert!(!is_valid_quanpin_stream("rust"));
        assert!(!is_valid_quanpin_stream("docker"));
        assert!(!is_valid_quanpin_stream("python"));
        assert_eq!(segment_quanpin("rust"), (vec![], "rust".to_string()));
    }
}
