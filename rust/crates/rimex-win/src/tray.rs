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
    let menu = unsafe { CreatePopupMenu() };
    if menu == 0 {
        return;
    }

    let mode_label = if ascii_mode {
        "切換為中文模式"
    } else {
        "切換為英文模式"
    };
    let w_mode = to_wide_null(mode_label);
    let w_sc_zy = to_wide_null("輸入方案: 注音 (Zhuyin)");
    let w_sc_xh = to_wide_null("輸入方案: 小鶴雙拼 (Xiaohe)");
    let w_sc_qp = to_wide_null("輸入方案: 全拼 (Quanpin)");
    unsafe {
        AppendMenuW(menu, MF_STRING, IDM_TOGGLE_MODE, w_mode.as_ptr());
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
        AppendMenuW(
            menu,
            MF_STRING | if scheme == InputScheme::Zhuyin { MF_CHECKED } else { 0 },
            IDM_SCHEME_ZHUYIN,
            w_sc_zy.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if scheme == InputScheme::Xiaohe { MF_CHECKED } else { 0 },
            IDM_SCHEME_XIAOHE,
            w_sc_xh.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if scheme == InputScheme::Quanpin { MF_CHECKED } else { 0 },
            IDM_SCHEME_QUANPIN,
            w_sc_qp.as_ptr(),
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
    }

    let w_tk_shift = to_wide_null("切換鍵: Shift");
    let w_tk_ctrl = to_wide_null("切換鍵: Ctrl+Space");
    let w_tk_both = to_wide_null("切換鍵: Shift + Ctrl+Space");
    unsafe {
        AppendMenuW(
            menu,
            MF_STRING | if toggle_key == ToggleKey::Shift { MF_CHECKED } else { 0 },
            IDM_TOGGLE_KEY_SHIFT,
            w_tk_shift.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if toggle_key == ToggleKey::CtrlSpace { MF_CHECKED } else { 0 },
            IDM_TOGGLE_KEY_CTRL_SPACE,
            w_tk_ctrl.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if toggle_key == ToggleKey::Both { MF_CHECKED } else { 0 },
            IDM_TOGGLE_KEY_BOTH,
            w_tk_both.as_ptr(),
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
    }

    for (idx, m) in available_models.iter().enumerate() {
        let label = format!("模型: {m}");
        let w = to_wide_null(&label);
        let flags = if m == active_model {
            MF_STRING | MF_CHECKED
        } else {
            MF_STRING
        };
        unsafe {
            AppendMenuW(menu, flags, IDM_MODEL_BASE + idx, w.as_ptr());
        }
    }
    if !available_models.is_empty() {
        unsafe {
            AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
        }
    }

    let w_auto_sp = to_wide_null("中英自動補空白");
    let w_zy_fuzzy = to_wide_null("注音聲調容錯 (含免聲調連打)");
    let w_typo = to_wide_null("容錯模式 (鄰近鍵糾錯)");
    let w_incog = to_wide_null("無痕模式 (不寫入硬碟)");
    let w_theme = to_wide_null("深色主題");
    let w_clear = to_wide_null("清空 128 字上下文");
    let w_exit = to_wide_null("結束 Rimex");

    unsafe {
        AppendMenuW(
            menu,
            MF_STRING | if auto_space_en { MF_CHECKED } else { 0 },
            IDM_TOGGLE_AUTO_SPACE,
            w_auto_sp.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if zhuyin_tone_fuzzy { MF_CHECKED } else { 0 },
            IDM_TOGGLE_ZHUYIN_FUZZY,
            w_zy_fuzzy.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if typo { MF_CHECKED } else { 0 },
            IDM_TOGGLE_TYPO,
            w_typo.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if incognito { MF_CHECKED } else { 0 },
            IDM_TOGGLE_INCOGNITO,
            w_incog.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING | if dark_theme { MF_CHECKED } else { 0 },
            IDM_TOGGLE_THEME,
            w_theme.as_ptr(),
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
        AppendMenuW(menu, MF_STRING, IDM_CLEAR_CTX, w_clear.as_ptr());
        AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
        AppendMenuW(menu, MF_STRING, IDM_EXIT, w_exit.as_ptr());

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
