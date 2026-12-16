//! High-DPI GDI floating candidate bar (`WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`).

use rimex_core::schemes::InputScheme;
use rimex_core::session::{SessionContext, SessionStatus};

use crate::win32::*;

#[derive(Clone, Default)]
pub struct CandidateBarState {
    pub visible: bool,
    pub preedit: String,
    pub raw_keys: String,
    pub page: usize,
    pub page_size: usize,
    pub total_candidates: usize,
    pub highlighted: usize,
    pub candidates: Vec<(String, bool)>,
    pub ascii_mode: bool,
    pub incognito: bool,
    pub typo_tolerance: bool,
    pub scheme: InputScheme,
    pub selecting_candidates: bool,
    pub dark_theme: bool,
    pub model_label: String,
    pub uia_fg_hwnd: HWND,
    pub uia_caret_rect: Option<(i32, i32, i32, i32)>,
}

impl CandidateBarState {
    pub fn update_from(&mut self, ctx: &SessionContext, st: &SessionStatus, dark_theme: bool, model_label: &str) {
        self.visible = st.composing;
        self.preedit = ctx.preedit.clone();
        self.raw_keys = ctx.raw_keys.clone();
        self.page = ctx.page;
        self.page_size = ctx.page_size;
        self.total_candidates = ctx.total_candidates;
        self.highlighted = ctx.highlighted;
        self.candidates = ctx.candidates.clone();
        self.ascii_mode = st.ascii_mode;
        self.incognito = st.incognito;
        self.typo_tolerance = st.typo_tolerance;
        self.scheme = st.scheme;
        self.selecting_candidates = st.selecting_candidates;
        self.dark_theme = dark_theme;
        self.model_label = model_label.to_string();
    }
}

#[derive(Copy, Clone)]
pub struct CandidateWindow {
    pub hwnd: HWND,
    pub font_main: HFONT,
    pub font_small: HFONT,
    pub dpi_scale: f32,
}

impl CandidateWindow {
    pub fn create(hinst: HINSTANCE, wnd_proc: WNDPROC) -> Result<Self, String> {
        let cls_name = to_wide_null("RimexCandidateBarWnd");
        let wcx = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as UINT,
            style: 0,
            lpfnWndProc: Some(wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: 0,
            hCursor: 0,
            hbrBackground: 0,
            lpszMenuName: std::ptr::null(),
            lpszClassName: cls_name.as_ptr(),
            hIconSm: 0,
        };
        unsafe {
            RegisterClassExW(&wcx);
        }

        let title = to_wide_null("Rimex");
        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                cls_name.as_ptr(),
                title.as_ptr(),
                WS_POPUP,
                0,
                0,
                320,
                76,
                0,
                0,
                hinst,
                std::ptr::null_mut(),
            )
        };
        if hwnd == 0 {
            return Err("CreateWindowExW failed for candidate window".to_string());
        }

        let hdc = unsafe { GetDC(hwnd) };
        let dpi = if hdc != 0 {
            let d = unsafe { GetDeviceCaps(hdc, LOGPIXELSY) };
            unsafe { ReleaseDC(hwnd, hdc) };
            d.max(96) as f32
        } else {
            96.0
        };
        let scale = dpi / 96.0;

        let face = to_wide_null("Microsoft JhengHei UI");
        let font_main = unsafe {
            CreateFontW(
                -((16.0 * scale) as i32),
                0,
                0,
                0,
                FW_NORMAL,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                0,
                0,
                CLEARTYPE_QUALITY,
                0,
                face.as_ptr(),
            )
        };
        let font_small = unsafe {
            CreateFontW(
                -((13.0 * scale) as i32),
                0,
                0,
                0,
                FW_BOLD,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                0,
                0,
                CLEARTYPE_QUALITY,
                0,
                face.as_ptr(),
            )
        };

        Ok(Self {
            hwnd,
            font_main,
            font_small,
            dpi_scale: scale,
        })
    }

    pub fn hide(&self) {
        unsafe {
            ShowWindow(self.hwnd, SW_HIDE);
        }
    }

    pub fn ensure_topmost(&self) {
        unsafe {
            SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            );
        }
    }

    pub fn update_position_and_show(&self, state: &CandidateBarState) {
        if !state.visible {
            self.hide();
            return;
        }

        let (win_w, win_h) = self.measure_window_size(state);
        let (x, y) = self.compute_safe_position(win_w, win_h, state);

        unsafe {
            // Show first, then promote to the top of the TOPMOST Z-order band.
            ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
            SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                x,
                y,
                win_w,
                win_h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
            );
            InvalidateRect(self.hwnd, std::ptr::null(), 1);
            UpdateWindow(self.hwnd);
        }
    }

    fn measure_text(&self, hdc: HDC, font: HFONT, text: &str) -> (i32, i32) {
        if text.is_empty() {
            return (0, 0);
        }
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut sz = POINT::default();
        unsafe {
            let old = SelectObject(hdc, font);
            GetTextExtentPoint32W(hdc, wide.as_ptr(), wide.len() as i32, &mut sz);
            SelectObject(hdc, old);
        }
        (sz.x, sz.y)
    }

    fn should_use_vertical(&self, state: &CandidateBarState, hdc: HDC) -> (bool, i32, i32, i32) {
        let s = self.dpi_scale;
        let mut horiz_w = 0i32;
        let mut max_chip_w = 0i32;
        let mut row_h = (24.0 * s) as i32;
        let mut any_long = false;

        for (i, (txt, rare)) in state.candidates.iter().enumerate() {
            if txt.chars().count() >= 6 {
                any_long = true;
            }
            let mark = if *rare { "*" } else { "" };
            let chip = format!("{}.{txt}{mark}", i + 1);
            let (cw, ch) = self.measure_text(hdc, self.font_main, &chip);
            horiz_w += cw + (18.0 * s) as i32;
            max_chip_w = max_chip_w.max(cw + (16.0 * s) as i32);
            row_h = row_h.max(ch + (6.0 * s) as i32);
        }
        if state.candidates.is_empty() {
            horiz_w = (120.0 * s) as i32;
            max_chip_w = (120.0 * s) as i32;
        }
        let vertical = !state.candidates.is_empty() && (any_long || horiz_w > (720.0 * s) as i32);
        (vertical, horiz_w, max_chip_w, row_h)
    }

    fn measure_window_size(&self, state: &CandidateBarState) -> (i32, i32) {
        let s = self.dpi_scale;
        let pad_x = (12.0 * s) as i32;
        let pad_y = (8.0 * s) as i32;
        let gap = (6.0 * s) as i32;
        let row_gap = (3.0 * s) as i32;

        let hdc = unsafe { GetDC(self.hwnd) };
        if hdc == 0 {
            return ((320.0 * s) as i32, (64.0 * s) as i32);
        }
        let header_line = self.format_header_text(state);
        let (hw, hh) = self.measure_text(hdc, self.font_small, &header_line);
        let (vertical, horiz_w, max_chip_w, row_h) = self.should_use_vertical(state, hdc);
        unsafe {
            ReleaseDC(self.hwnd, hdc);
        }

        let hdr_h = hh.max((18.0 * s) as i32);
        if vertical {
            let n = state.candidates.len() as i32;
            let content_w = hw.max(max_chip_w) + pad_x * 2;
            let w = content_w.clamp((260.0 * s) as i32, (920.0 * s) as i32);
            let h = pad_y * 2 + hdr_h + gap + n * row_h + (n - 1).max(0) * row_gap;
            (w, h)
        } else {
            let w = (hw.max(horiz_w) + pad_x * 2).clamp((240.0 * s) as i32, (860.0 * s) as i32);
            let h = pad_y * 2 + hdr_h + gap + row_h;
            (w, h)
        }
    }

    fn format_header_text(&self, state: &CandidateBarState) -> String {
        let mode = if state.ascii_mode {
            "英"
        } else {
            match state.scheme {
                InputScheme::Xiaohe => "中|雙",
                InputScheme::Zhuyin => "中|注",
                InputScheme::Quanpin => "中|全",
            }
        };
        let mut out = format!("[{mode}] {}", state.raw_keys);
        if !state.preedit.is_empty() && state.preedit != state.raw_keys {
            out.push_str(&format!("  ({})", state.preedit));
        }
        if state.total_candidates > state.page_size && state.page_size > 0 {
            let total_pages = (state.total_candidates + state.page_size - 1) / state.page_size;
            out.push_str(&format!("  {}/{}", state.page + 1, total_pages));
        }
        if state.selecting_candidates {
            out.push_str("  [選字]");
        }
        if state.incognito {
            out.push_str("  [無痕]");
        }
        if state.typo_tolerance && state.scheme != InputScheme::Zhuyin {
            out.push_str("  [容錯]");
        }
        out
    }

    /// EDR-safe caret lookup:
    /// 1) Win32 native `GetGUIThreadInfo` (`rcCaret` + `ClientToScreen`)
    /// 2) Background UI Automation (`IUIAutomationTextPattern`) for Chrome/VS Code/Electron/Terminal
    /// 3) Foreground window bottom-left fallback, always clamped to active monitor `rcWork`.
    fn compute_safe_position(&self, win_w: i32, win_h: i32, state: &CandidateBarState) -> (i32, i32) {
        let fg = unsafe { GetForegroundWindow() };
        let mut anchor_x = 120i32;
        let mut anchor_y = 120i32;
        let mut found = false;

        if fg != 0 {
            let tid = unsafe { GetWindowThreadProcessId(fg, std::ptr::null_mut()) };
            let mut gui = GUITHREADINFO {
                cbSize: std::mem::size_of::<GUITHREADINFO>() as DWORD,
                flags: 0,
                hwndActive: 0,
                hwndFocus: 0,
                hwndCapture: 0,
                hwndMenuOwner: 0,
                hwndMoveSize: 0,
                hwndCaret: 0,
                rcCaret: RECT::default(),
            };
            if unsafe { GetGUIThreadInfo(tid, &mut gui) } != 0 && gui.hwndCaret != 0 {
                let cw = gui.rcCaret.right - gui.rcCaret.left;
                let ch = gui.rcCaret.bottom - gui.rcCaret.top;
                if cw > 0 || ch > 0 {
                    let mut pt = POINT {
                        x: gui.rcCaret.left,
                        y: gui.rcCaret.bottom.max(gui.rcCaret.top + 16),
                    };
                    if unsafe { ClientToScreen(gui.hwndCaret, &mut pt) } != 0 {
                        anchor_x = pt.x;
                        anchor_y = pt.y + (6.0 * self.dpi_scale) as i32;
                        found = true;
                    }
                }
            }
            // Priority 2: UI Automation caret rect (Chrome / VS Code / Electron / Windows Terminal)
            if !found && state.uia_fg_hwnd == fg {
                if let Some((left, top, _w, h)) = state.uia_caret_rect {
                    anchor_x = left;
                    anchor_y = top + h.max(16) + (6.0 * self.dpi_scale) as i32;
                    found = true;
                }
            }
            // Priority 3: bottom-left of foreground window
            if !found {
                let mut r = RECT::default();
                if unsafe { GetWindowRect(fg, &mut r) } != 0 && r.right > r.left && r.bottom > r.top {
                    anchor_x = r.left + (36.0 * self.dpi_scale) as i32;
                    anchor_y = r.bottom - win_h - (54.0 * self.dpi_scale) as i32;
                    found = true;
                }
            }
        }

        if !found {
            let mut cur = POINT::default();
            if unsafe { GetCursorPos(&mut cur) } != 0 {
                anchor_x = cur.x + 8;
                anchor_y = cur.y + 20;
            }
        }

        // Clamp inside nearest monitor work area (`rcWork`)
        let mon = unsafe { MonitorFromWindow(if fg != 0 { fg } else { self.hwnd }, MONITOR_DEFAULTTONEAREST) };
        if mon != 0 {
            let mut mi = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as DWORD,
                rcMonitor: RECT::default(),
                rcWork: RECT::default(),
                dwFlags: 0,
            };
            if unsafe { GetMonitorInfoW(mon, &mut mi) } != 0 {
                let wk = mi.rcWork;
                if anchor_x + win_w > wk.right - 8 {
                    anchor_x = (wk.right - win_w - 8).max(wk.left + 8);
                }
                if anchor_x < wk.left + 8 {
                    anchor_x = wk.left + 8;
                }
                if anchor_y + win_h > wk.bottom - 8 {
                    anchor_y = (anchor_y - win_h - 32).max(wk.top + 8);
                }
                if anchor_y < wk.top + 8 {
                    anchor_y = wk.top + 8;
                }
            }
        }
        (anchor_x, anchor_y)
    }

    pub fn paint(&self, state: &CandidateBarState) {
        let mut ps = PAINTSTRUCT {
            hdc: 0,
            fErase: 0,
            rcPaint: RECT::default(),
            fRestore: 0,
            fIncUpdate: 0,
            rgbReserved: [0; 32],
        };
        let hdc = unsafe { BeginPaint(self.hwnd, &mut ps) };
        if hdc == 0 {
            return;
        }

        let mut rc = RECT::default();
        unsafe {
            GetWindowRect(self.hwnd, &mut rc);
        }
        let w = (rc.right - rc.left).max(1);
        let h = (rc.bottom - rc.top).max(1);
        let client = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };

        let (bg_col, border_col, hdr_col, text_col, hi_bg, hi_fg) = if state.dark_theme {
            (
                rgb(30, 32, 38),
                rgb(68, 74, 88),
                rgb(154, 165, 186),
                rgb(242, 244, 248),
                rgb(45, 108, 223),
                rgb(255, 255, 255),
            )
        } else {
            (
                rgb(252, 252, 254),
                rgb(198, 204, 214),
                rgb(90, 98, 112),
                rgb(24, 28, 36),
                rgb(26, 102, 204),
                rgb(255, 255, 255),
            )
        };

        unsafe {
            let bg_br = CreateSolidBrush(bg_col);
            let border_pen = CreatePen(PS_SOLID, 1, border_col);
            FillRect(hdc, &client, bg_br);
            let old_pen = SelectObject(hdc, border_pen);
            let old_br = SelectObject(hdc, bg_br);
            RoundRect(hdc, 0, 0, w, h, 8, 8);
            SelectObject(hdc, old_pen);
            SelectObject(hdc, old_br);
            DeleteObject(border_pen);
            DeleteObject(bg_br);

            SetBkMode(hdc, TRANSPARENT);
        }

        let s = self.dpi_scale;
        let pad_x = (12.0 * s) as i32;
        let pad_y = (8.0 * s) as i32;
        let hdr_text = self.format_header_text(state);
        let (_, hh) = self.measure_text(hdc, self.font_small, &hdr_text);

        let mut hdr_rc = RECT {
            left: pad_x,
            top: pad_y,
            right: w - pad_x,
            bottom: pad_y + hh.max((18.0 * s) as i32),
        };
        let hdr_w: Vec<u16> = hdr_text.encode_utf16().collect();
        unsafe {
            let old_f = SelectObject(hdc, self.font_small);
            SetTextColor(hdc, hdr_col);
            DrawTextW(
                hdc,
                hdr_w.as_ptr(),
                hdr_w.len() as i32,
                &mut hdr_rc,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
            );
            SelectObject(hdc, old_f);
        }

        let (vertical, _, _, row_h) = self.should_use_vertical(state, hdc);
        let row_gap = (3.0 * s) as i32;
        let chip_pad = (6.0 * s) as i32;

        if vertical {
            let mut cur_y = hdr_rc.bottom + (6.0 * s) as i32;
            for (idx, (txt, rare)) in state.candidates.iter().enumerate() {
                let mark = if *rare { "*" } else { "" };
                let chip = format!("{}.{txt}{mark}", idx + 1);
                let is_hi = idx == state.highlighted;
                let r_bot = cur_y + row_h;

                if is_hi {
                    unsafe {
                        let hi_br = CreateSolidBrush(hi_bg);
                        let hi_pen = CreatePen(PS_SOLID, 1, hi_bg);
                        let old_p = SelectObject(hdc, hi_pen);
                        let old_b = SelectObject(hdc, hi_br);
                        RoundRect(hdc, pad_x, cur_y, w - pad_x, r_bot, 6, 6);
                        SelectObject(hdc, old_p);
                        SelectObject(hdc, old_b);
                        DeleteObject(hi_pen);
                        DeleteObject(hi_br);
                    }
                }

                let mut chip_rc = RECT {
                    left: pad_x + chip_pad,
                    top: cur_y,
                    right: w - pad_x - chip_pad,
                    bottom: r_bot,
                };
                let chip_w: Vec<u16> = chip.encode_utf16().collect();
                unsafe {
                    let old_f = SelectObject(hdc, self.font_main);
                    SetTextColor(hdc, if is_hi { hi_fg } else { text_col });
                    DrawTextW(
                        hdc,
                        chip_w.as_ptr(),
                        chip_w.len() as i32,
                        &mut chip_rc,
                        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    );
                    SelectObject(hdc, old_f);
                }
                cur_y = r_bot + row_gap;
            }
        } else {
            let mut cur_x = pad_x;
            let row_top = hdr_rc.bottom + (5.0 * s) as i32;
            let row_bot = h - pad_y;

            for (idx, (txt, rare)) in state.candidates.iter().enumerate() {
                let mark = if *rare { "*" } else { "" };
                let chip = format!("{}.{txt}{mark}", idx + 1);
                let (cw, _) = self.measure_text(hdc, self.font_main, &chip);
                let box_w = cw + chip_pad * 2;
                let is_hi = idx == state.highlighted;

                if is_hi {
                    unsafe {
                        let hi_br = CreateSolidBrush(hi_bg);
                        let hi_pen = CreatePen(PS_SOLID, 1, hi_bg);
                        let old_p = SelectObject(hdc, hi_pen);
                        let old_b = SelectObject(hdc, hi_br);
                        RoundRect(hdc, cur_x, row_top, cur_x + box_w, row_bot, 6, 6);
                        SelectObject(hdc, old_p);
                        SelectObject(hdc, old_b);
                        DeleteObject(hi_pen);
                        DeleteObject(hi_br);
                    }
                }

                let mut chip_rc = RECT {
                    left: cur_x + chip_pad,
                    top: row_top,
                    right: cur_x + box_w - chip_pad,
                    bottom: row_bot,
                };
                let chip_w: Vec<u16> = chip.encode_utf16().collect();
                unsafe {
                    let old_f = SelectObject(hdc, self.font_main);
                    SetTextColor(hdc, if is_hi { hi_fg } else { text_col });
                    DrawTextW(
                        hdc,
                        chip_w.as_ptr(),
                        chip_w.len() as i32,
                        &mut chip_rc,
                        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    );
                    SelectObject(hdc, old_f);
                }
                cur_x += box_w + (6.0 * s) as i32;
            }
        }

        unsafe {
            EndPaint(self.hwnd, &ps);
        }
    }

    pub fn destroy(&self) {
        unsafe {
            if self.font_main != 0 {
                DeleteObject(self.font_main);
            }
            if self.font_small != 0 {
                DeleteObject(self.font_small);
            }
            if self.hwnd != 0 {
                DestroyWindow(self.hwnd);
            }
        }
    }
}
