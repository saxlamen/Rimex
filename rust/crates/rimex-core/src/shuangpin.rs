//! Standard Xiaohe Shuangpin syllable validation and QWERTY typo expansion.

const VALID_XIAOHE_CODES: [&str; 405] = [
    "aa", "ah", "ai", "an", "ao",
    "ba", "bd", "bf", "bg", "bh", "bi", "bj", "bk", "bm", "bn", "bo", "bp", "bu",
    "ca", "cc", "cd", "cf", "cg", "ch", "ci", "cj", "co", "cr", "cs", "cu", "cv", "cy", "cz",
    "da", "dc", "dd", "de", "df", "dg", "dh", "di", "dj", "dk", "dm", "dn", "do", "dp", "dq", "dr", "ds", "du", "dv", "dw", "dx", "dy", "dz",
    "ee", "eg", "ei", "en", "er",
    "fa", "ff", "fg", "fh", "fj", "fo", "fu", "fw", "fz",
    "ga", "gc", "gd", "ge", "gf", "gg", "gh", "gj", "gk", "gl", "go", "gr", "gs", "gu", "gv", "gw", "gx", "gy", "gz",
    "ha", "hc", "hd", "he", "hf", "hg", "hh", "hj", "hk", "hl", "ho", "hr", "hs", "hu", "hv", "hw", "hx", "hy", "hz",
    "ia", "ic", "id", "ie", "if", "ig", "ih", "ii", "ij", "ik", "il", "io", "ir", "is", "iu", "iv", "ix", "iy", "iz",
    "ji", "jj", "jk", "jl", "jm", "jn", "jp", "jq", "jr", "js", "jt", "ju", "jx", "jy",
    "ka", "kc", "kd", "ke", "kf", "kg", "kh", "kj", "kk", "kl", "ko", "kr", "ks", "ku", "kv", "kw", "kx", "ky", "kz",
    "la", "lc", "ld", "le", "lg", "lh", "li", "lj", "lk", "ll", "lm", "ln", "lo", "lp", "lq", "lr", "ls", "lt", "lu", "lv", "lw", "lx", "ly", "lz",
    "ma", "mb", "mc", "md", "me", "mf", "mg", "mh", "mi", "mj", "mk", "mm", "mn", "mo", "mp", "mq", "mu", "mw", "mz",
    "na", "nb", "nc", "nd", "ne", "nf", "ng", "nh", "ni", "nj", "nk", "nl", "nm", "nn", "no", "np", "nq", "nr", "ns", "nt", "nu", "nv", "nw", "nz",
    "oo", "ou",
    "pa", "pb", "pc", "pd", "pf", "pg", "ph", "pi", "pj", "pk", "pm", "pn", "po", "pp", "pu", "pw", "pz",
    "qi", "qj", "qk", "ql", "qm", "qn", "qp", "qq", "qr", "qs", "qt", "qu", "qx", "qy",
    "rc", "re", "rf", "rg", "rh", "ri", "rj", "ro", "rr", "rs", "ru", "rv", "rx", "ry", "rz",
    "sa", "sc", "sd", "se", "sf", "sg", "sh", "si", "sj", "so", "sr", "ss", "su", "sv", "sy", "sz",
    "ta", "tc", "td", "te", "tg", "th", "ti", "tj", "tk", "tm", "tn", "to", "tp", "tr", "ts", "tu", "tv", "tw", "ty", "tz",
    "ua", "uc", "ud", "ue", "uf", "ug", "uh", "ui", "uj", "uk", "ul", "uo", "ur", "uu", "uv", "uw", "ux", "uy", "uz",
    "va", "vc", "vd", "ve", "vf", "vg", "vh", "vi", "vj", "vk", "vl", "vo", "vr", "vs", "vu", "vv", "vw", "vx", "vy", "vz",
    "wa", "wd", "wf", "wg", "wh", "wj", "wo", "wu", "ww",
    "xi", "xj", "xk", "xl", "xm", "xn", "xp", "xq", "xr", "xs", "xt", "xu", "xx", "xy",
    "ya", "yb", "yc", "yd", "ye", "yh", "yi", "yj", "yk", "yo", "yr", "ys", "yt", "yu", "yy", "yz",
    "za", "zc", "zd", "ze", "zf", "zg", "zh", "zi", "zj", "zo", "zr", "zs", "zu", "zv", "zw", "zz",
];

pub const SAME_ROW_TYPO_PENALTY: f32 = -2.5;
pub const CROSS_ROW_TYPO_PENALTY: f32 = -3.5;

#[inline]
pub fn is_valid_xiaohe(code: [u8; 2]) -> bool {
    let s = [code[0].to_ascii_lowercase(), code[1].to_ascii_lowercase()];
    if let Ok(text) = std::str::from_utf8(&s) {
        VALID_XIAOHE_CODES.binary_search(&text).is_ok()
    } else {
        false
    }
}

pub fn segment_xiaohe(keys: &str) -> Result<Vec<[u8; 2]>, String> {
    let cleaned = keys.trim();
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    if !cleaned.is_ascii() || !cleaned.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(format!("Xiaohe keystream must contain only ASCII letters: {keys:?}"));
    }
    let bytes = cleaned.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err(format!("Xiaohe keystream length must be even, got {}", bytes.len()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        out.push([chunk[0].to_ascii_lowercase(), chunk[1].to_ascii_lowercase()]);
    }
    Ok(out)
}

#[inline]
fn same_row_neighbors(ch: u8) -> &'static [u8] {
    match ch {
        b'q' => b"w", b'w' => b"qe", b'e' => b"wr", b'r' => b"et", b't' => b"ry",
        b'y' => b"tu", b'u' => b"yi", b'i' => b"uo", b'o' => b"ip", b'p' => b"o",
        b'a' => b"s", b's' => b"ad", b'd' => b"sf", b'f' => b"dg", b'g' => b"fh",
        b'h' => b"gj", b'j' => b"hk", b'k' => b"jl", b'l' => b"k",
        b'z' => b"x", b'x' => b"zc", b'c' => b"xv", b'v' => b"cb", b'b' => b"vn",
        b'n' => b"bm", b'm' => b"n",
        _ => b"",
    }
}

#[inline]
fn cross_row_neighbors(ch: u8) -> &'static [u8] {
    match ch {
        b'q' => b"as", b'w' => b"as", b'e' => b"sd", b'r' => b"df", b't' => b"fg",
        b'y' => b"gh", b'u' => b"hj", b'i' => b"jk", b'o' => b"kl", b'p' => b"l",
        b'a' => b"qwz", b's' => b"qwezx", b'd' => b"werxc", b'f' => b"ertcv",
        b'g' => b"rtyvb", b'h' => b"tyubn", b'j' => b"yuinm", b'k' => b"uiom",
        b'l' => b"iop", b'z' => b"as", b'x' => b"sd", b'c' => b"df", b'v' => b"fg",
        b'b' => b"gh", b'n' => b"hj", b'm' => b"jk",
        _ => b"",
    }
}

pub fn get_adjacent_key_variants(code: [u8; 2]) -> Vec<([u8; 2], f32)> {
    let c0 = code[0].to_ascii_lowercase();
    let c1 = code[1].to_ascii_lowercase();
    if !c0.is_ascii_alphabetic() || !c1.is_ascii_alphabetic() {
        return Vec::new();
    }

    let mut variants: Vec<([u8; 2], f32)> = Vec::new();
    let mut push_or_max = |cand: [u8; 2], score: f32| {
        if !is_valid_xiaohe(cand) {
            return;
        }
        if let Some(existing) = variants.iter_mut().find(|(k, _)| *k == cand) {
            if score > existing.1 {
                existing.1 = score;
            }
        } else {
            variants.push((cand, score));
        }
    };

    push_or_max([c0, c1], 0.0);
    for &nb in same_row_neighbors(c0) {
        push_or_max([nb, c1], SAME_ROW_TYPO_PENALTY);
    }
    for &nb in same_row_neighbors(c1) {
        push_or_max([c0, nb], SAME_ROW_TYPO_PENALTY);
    }
    for &nb in cross_row_neighbors(c0) {
        push_or_max([nb, c1], CROSS_ROW_TYPO_PENALTY);
    }
    for &nb in cross_row_neighbors(c1) {
        push_or_max([c0, nb], CROSS_ROW_TYPO_PENALTY);
    }

    variants.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    variants
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_xiaohe_and_segment() {
        assert!(is_valid_xiaohe(*b"mw"));
        assert!(is_valid_xiaohe(*b"oo"));
        assert!(is_valid_xiaohe(*b"yd"));
        assert!(!is_valid_xiaohe(*b"fi"));
        let segs = segment_xiaohe("mwyzoohvbuqi").unwrap();
        assert_eq!(segs.len(), 6);
        assert_eq!(&segs[0], b"mw");
        assert_eq!(&segs[5], b"qi");
        assert!(segment_xiaohe("mwy").is_err());
    }

    #[test]
    fn test_typo_variants() {
        let vars = get_adjacent_key_variants(*b"fi");
        assert!(vars.iter().any(|(c, s)| c == b"fu" && *s == SAME_ROW_TYPO_PENALTY));
        assert!(vars.iter().any(|(c, s)| c == b"vi" && *s == CROSS_ROW_TYPO_PENALTY));
    }
}
