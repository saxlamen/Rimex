//! Windows system tray icon (`Shell_NotifyIconW`) + right-click popup menu (zero external crates).

use std::path::Path;

use rimex_core::schemes::InputScheme;

use crate::config::ToggleKey;
use crate::win32::*;

pub const WM_TRAY_CALLBACK: UINT = WM_USER + 1;
pub const TRAY_ICON_ID: UINT = 1;

pub const IDM_TOGGLE_MODE: usize = 1001;
pub const IDM_TOGGLE_TYPO: usize = 1002;
pub const IDM_TOGGLE_INCOGNITO: usize = 1003;
pub const IDM_TOGGLE_THEME: usize = 1004;
pub const IDM_CLEAR_CTX: usize = 1005;
pub const IDM_TOGGLE_AUTO_SPACE: usize = 1006;
pub const IDM_TOGGLE_ZHUYIN_FUZZY: usize = 1007;
pub const IDM_TOGGLE_KEY_SHIFT: usize = 1010;
pub const IDM_TOGGLE_KEY_CTRL_SPACE: usize = 1011;
pub const IDM_TOGGLE_KEY_BOTH: usize = 1012;
pub const IDM_SCHEME_XIAOHE: usize = 1020;
pub const IDM_SCHEME_ZHUYIN: usize = 1021;
pub const IDM_SCHEME_QUANPIN: usize = 1022;
pub const IDM_SCHEME_BOSHIAMI: usize = 1023;
pub const IDM_RELOAD_BOSHIAMIY: usize = 1024;
pub const IDM_EXIT: usize = 1099;
pub const IDM_MODEL_BASE: usize = 2000;

#[derive(Copy, Clone)]
pub struct TrayIcon {
    pub hwnd: HWND,
    pub hicon_zh: HICON,
    pub hicon_en: HICON,
}

impl TrayIcon {
    pub fn create(hinst: HINSTANCE, hwnd: HWND, tip: &str, ascii_mode: bool) -> Self {
        let glyph_r: [&[u8; 7]; 9] = [
            b"1111100",
            b"1000010",
            b"1000010",
            b"1000010",
            b"1111100",
            b"1001000",
            b"1000100",
            b"1000010",
            b"1000010",
        ];
        let glyph_e: [&[u8; 7]; 9] = [
            b"1111110",
            b"1000000",
            b"1000000",
            b"1000000",
            b"1111100",
            b"1000000",
            b"1000000",
            b"1000000",
            b"1111110",
        ];
        // Blue #2D6CDF for 中文 ("R"), Slate-Gray #5A6270 for 英文 ("E")
        let hicon_zh = Self::create_badge_icon(hinst, &glyph_r, (45, 108, 223));
        let hicon_en = Self::create_badge_icon(hinst, &glyph_e, (90, 98, 112));

        let init_icon = if ascii_mode { hicon_en } else { hicon_zh };
        let nid = Self::build_nid(hwnd, init_icon, tip);
        unsafe {
            Shell_NotifyIconW(NIM_ADD, &nid);
        }
        Self {
            hwnd,
            hicon_zh,
            hicon_en,
        }
    }

    pub fn update_status(&self, tip: &str, ascii_mode: bool) {
        let hicon = if ascii_mode {
            self.hicon_en
        } else {
            self.hicon_zh
        };
        let nid = Self::build_nid(self.hwnd, hicon, tip);
        unsafe {
            Shell_NotifyIconW(NIM_MODIFY, &nid);
        }
    }

    pub fn remove(&self) {
        let nid = Self::build_nid(self.hwnd, self.hicon_zh, "");
        unsafe {
            Shell_NotifyIconW(NIM_DELETE, &nid);
            if self.hicon_zh != 0 {
                DestroyIcon(self.hicon_zh);
            }
            if self.hicon_en != 0 {
                DestroyIcon(self.hicon_en);
            }
        }
    }

    fn build_nid(hwnd: HWND, hicon: HICON, tip: &str) -> NOTIFYICONDATAW {
        let mut sz_tip = [0u16; 128];
        for (dst, u) in sz_tip.iter_mut().zip(tip.encode_utf16().take(127)) {
            *dst = u;
        }
        NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as DWORD,
            hWnd: hwnd,
            uID: TRAY_ICON_ID,
            uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage: WM_TRAY_CALLBACK,
            hIcon: hicon,
            szTip: sz_tip,
            dwState: 0,
            dwStateMask: 0,
            szInfo: [0; 256],
            uTimeoutOrVersion: 0,
            szInfoTitle: [0; 64],
            dwInfoFlags: 0,
            guidItem: GUID::default(),
            hBalloonIcon: 0,
        }
    }

    /// Generates a crisp 16x16 rounded badge with a white 7x9 glyph in memory.
    fn create_badge_icon(hinst: HINSTANCE, glyph: &[&[u8; 7]; 9], bg_rgb: (u8, u8, u8)) -> HICON {
        const W: usize = 16;
        const H: usize = 16;
        let mut xor_bits = [0u8; W * H * 4];
        let mut and_bits = [0u8; (W / 8) * H];

        for y in 0..H {
            for x in 0..W {
                let corner = (x == 0 || x == 15) && (y == 0 || y == 15);
                if corner {
                    and_bits[y * 2 + (x / 8)] |= 1 << (7 - (x % 8));
                    continue;
                }
                let in_glyph = (3..12).contains(&y)
                    && (4..11).contains(&x)
                    && glyph[y - 3][x - 4] == b'1';
                let off = (y * W + x) * 4;
                if in_glyph {
                    xor_bits[off] = 255;     // B
                    xor_bits[off + 1] = 255; // G
                    xor_bits[off + 2] = 255; // R
                    xor_bits[off + 3] = 255; // A
                } else {
                    xor_bits[off] = bg_rgb.2; // B
                    xor_bits[off + 1] = bg_rgb.1; // G
                    xor_bits[off + 2] = bg_rgb.0; // R
                    xor_bits[off + 3] = 255; // A
                }
            }
        }

        unsafe {
            CreateIcon(
                hinst,
                W as i32,
                H as i32,
                1,
                32,
                and_bits.as_ptr(),
                xor_bits.as_ptr(),
            )
        }
    }
}

pub fn discover_models(exe_dir: &Path) -> Vec<String> {
    let mut models = Vec::new();
    if let Ok(entries) = std::fs::read_dir(exe_dir) {
        for ent in entries.flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            if name.ends_with(".rmx") && name != "assets.rmx" {
                models.push(name);
            }
        }
    }
    models.sort();
    models
}

/// Human label for a model file (e.g. `rimex_8m_q8.rmx` -> `8M Q8（快）`).
pub fn model_label(name: &str) -> String {
    let stem = name.strip_suffix(".rmx").unwrap_or(name);
    let mut parts = stem.rsplit('_');
    let quant = parts.next().and_then(|q| q.strip_prefix('q'));
    let size = parts.next().and_then(|sz| sz.strip_suffix('m'));
    match (size, quant) {
        (Some(size), Some(quant)) if !size.is_empty() && !quant.is_empty() => {
            let speed = if size.parse::<u32>().unwrap_or(0) <= 8 {
                "快"
            } else {
                "準"
            };
            format!("{size}M Q{quant}（{speed}）")
        }
        _ => name.to_string(),
    }
}

/// Menu flags for a checked radio/toggle item, optionally greyed out.
fn item_flags(active: bool, greyed: bool) -> UINT {
    MF_STRING
        | if active { MF_CHECKED } else { 0 }
        | if greyed { MF_GRAYED } else { 0 }
}

pub fn show_context_menu(
    hwnd: HWND,
    ascii_mode: bool,
    scheme: InputScheme,
    auto_space_en: bool,
    zhuyin_tone_fuzzy: bool,
    typo: bool,
    incognito: bool,
    dark_theme: bool,
    toggle_key: ToggleKey,
    active_model: &str,
    available_models: &[String],
) {
    // Flat menu (no MF_POPUP submenus): on this Windows 11 build MF_POPUP
    // items rendered as side-by-side columns instead of flyouts, so the
    // menu stays flat with section separators instead.
    let menu = unsafe { CreatePopupMenu() };
    if menu == 0 {
        return;
    }

    let mode_label = if ascii_mode {
        "切換為中文模式"
    } else {
        "切換為英文模式"
    };
    unsafe {
        AppendMenuW(menu, MF_STRING, IDM_TOGGLE_MODE, to_wide_null(mode_label).as_ptr());
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
    }

    // 輸入方案 (order: 小鶴 -> 嘸蝦米 -> 注音 -> 全拼)
    unsafe {
        AppendMenuW(
            menu,
            item_flags(scheme == InputScheme::Xiaohe, false),
            IDM_SCHEME_XIAOHE,
            to_wide_null("輸入方案: 小鶴雙拼 (Xiaohe)").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(scheme == InputScheme::Boshiamy, false),
            IDM_SCHEME_BOSHIAMI,
            to_wide_null("輸入方案: 嘸蝦米 (Boshiamy)").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(scheme == InputScheme::Zhuyin, false),
            IDM_SCHEME_ZHUYIN,
            to_wide_null("輸入方案: 注音 (Zhuyin)").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(scheme == InputScheme::Quanpin, false),
            IDM_SCHEME_QUANPIN,
            to_wide_null("輸入方案: 全拼 (Quanpin)").as_ptr(),
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
    }

    // 切換鍵 (order: Ctrl+Space -> Shift -> Both)
    unsafe {
        AppendMenuW(
            menu,
            item_flags(toggle_key == ToggleKey::CtrlSpace, false),
            IDM_TOGGLE_KEY_CTRL_SPACE,
            to_wide_null("切換鍵: Ctrl+Space").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(toggle_key == ToggleKey::Shift, false),
            IDM_TOGGLE_KEY_SHIFT,
            to_wide_null("切換鍵: Shift").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(toggle_key == ToggleKey::Both, false),
            IDM_TOGGLE_KEY_BOTH,
            to_wide_null("切換鍵: Shift + Ctrl+Space").as_ptr(),
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
    }

    // 模型 (human labels instead of raw file names)
    for (idx, m) in available_models.iter().enumerate() {
        unsafe {
            AppendMenuW(
                menu,
                item_flags(m == active_model, false),
                IDM_MODEL_BASE + idx,
                to_wide_null(&model_label(m)).as_ptr(),
            );
        }
    }
    if !available_models.is_empty() {
        unsafe {
            AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
        }
    }

    // Toggles (greyed when the current scheme cannot use them)
    let typo_greyed = !matches!(scheme, InputScheme::Xiaohe | InputScheme::Quanpin);
    let zy_greyed = scheme != InputScheme::Zhuyin;
    unsafe {
        AppendMenuW(
            menu,
            item_flags(auto_space_en, false),
            IDM_TOGGLE_AUTO_SPACE,
            to_wide_null("中英自動補空白").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(typo, typo_greyed),
            IDM_TOGGLE_TYPO,
            to_wide_null("容錯模式（小鶴／全拼）").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(zhuyin_tone_fuzzy, zy_greyed),
            IDM_TOGGLE_ZHUYIN_FUZZY,
            to_wide_null("注音聲調容錯（僅注音）").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(incognito, false),
            IDM_TOGGLE_INCOGNITO,
            to_wide_null("無痕模式 (不寫入硬碟)").as_ptr(),
        );
        AppendMenuW(
            menu,
            item_flags(dark_theme, false),
            IDM_TOGGLE_THEME,
            to_wide_null("深色主題").as_ptr(),
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
        AppendMenuW(
            menu,
            MF_STRING,
            IDM_CLEAR_CTX,
            to_wide_null("清空 128 字上下文").as_ptr(),
        );
        if scheme == InputScheme::Boshiamy {
            AppendMenuW(
                menu,
                MF_STRING,
                IDM_RELOAD_BOSHIAMIY,
                to_wide_null("重新載入無蝦米碼表").as_ptr(),
            );
        }
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
        AppendMenuW(
            menu,
            MF_STRING,
            IDM_EXIT,
            to_wide_null("結束 Rimex").as_ptr(),
        );

        let mut pt = POINT::default();
        GetCursorPos(&mut pt);
        SetForegroundWindow(hwnd);
        TrackPopupMenu(
            menu,
            TPM_RIGHTALIGN | TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            0,
            hwnd,
            std::ptr::null(),
        );
        DestroyMenu(menu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_label() {
        assert_eq!(model_label("rimex_8m_q8.rmx"), "8M Q8（快）");
        assert_eq!(model_label("rimex_26m_q4.rmx"), "26M Q4（準）");
        assert_eq!(model_label("rimex_26m_q8.rmx"), "26M Q8（準）");
        assert_eq!(model_label("custom.rmx"), "custom.rmx");
        assert_eq!(model_label("assets.rmx"), "assets.rmx");
    }
}
