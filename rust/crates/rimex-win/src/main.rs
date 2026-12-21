//! Rimex Portable Windows IME Frontend (Zero-Admin, Zero-Registry, Zero-Network, EDR-Safe).

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod config;
mod key_logic;

#[cfg(windows)]
mod tray;
#[cfg(windows)]
mod ui;
#[cfg(windows)]
mod uia;
#[cfg(windows)]
mod win32;

#[cfg(not(windows))]
fn main() {
    eprintln!("rimex-win is a Windows GUI binary. Run `cargo test` for cross-platform logic checks or build for x86_64-pc-windows-gnullvm.");
}

#[cfg(windows)]
fn main() {
    if let Err(e) = win_app::run() {
        let _ = e;
    }
}

#[cfg(windows)]
mod win_app {
    use std::cell::RefCell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::panic::{catch_unwind, set_hook, AssertUnwindSafe};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use rimex_core::decoder::{BeamSearchDecoder, RollingContextSession};
    use rimex_core::format::{RmxAssets, RmxModelWeights};
    use rimex_core::memory::FastMemory;
    use rimex_core::model::RimexEngine;
    use rimex_core::schemes::InputScheme;
    use rimex_core::session::{ImeSession, KEY_SHIFT_L};

    use crate::config::{RimexConfig, ToggleKey};
    use crate::key_logic::{handle_key_event, HookAction, ShiftTapDetector};
    use crate::tray::{
        discover_models, show_context_menu, TrayIcon, IDM_CLEAR_CTX, IDM_EXIT, IDM_MODEL_BASE,
        IDM_RELOAD_BOSHIAMIY, IDM_SCHEME_BOSHIAMI, IDM_SCHEME_QUANPIN, IDM_SCHEME_XIAOHE,
        IDM_SCHEME_ZHUYIN,
        IDM_TOGGLE_AUTO_SPACE,
        IDM_TOGGLE_INCOGNITO, IDM_TOGGLE_KEY_BOTH, IDM_TOGGLE_KEY_CTRL_SPACE,
        IDM_TOGGLE_KEY_SHIFT, IDM_TOGGLE_MODE, IDM_TOGGLE_THEME, IDM_TOGGLE_TYPO,
        IDM_TOGGLE_ZHUYIN_FUZZY, WM_TRAY_CALLBACK,
    };
    use crate::ui::{CandidateBarState, CandidateWindow};
    use crate::uia::UiaTracker;
    use crate::win32::*;

    const FG_TIMER_ID: usize = 1;
    static INCOGNITO_FLAG: AtomicBool = AtomicBool::new(false);

    struct AppState {
        exe_dir: PathBuf,
        ini_path: PathBuf,
        cfg: RimexConfig,
        assets: Arc<RmxAssets>,
        ime: ImeSession,
        shift_tap: ShiftTapDetector,
        ui: CandidateWindow,
        ui_state: CandidateBarState,
        tray: Option<TrayIcon>,
        uia: Arc<UiaTracker>,
        last_uia_surrounding: String,
        available_models: Vec<String>,
        hook: HHOOK,
        last_fg: HWND,
    }

    thread_local! {
        static APP: RefCell<Option<AppState>> = const { RefCell::new(None) };
    }

    fn build_ime_session(
        exe_dir: &Path,
        cfg: &RimexConfig,
        assets: &Arc<RmxAssets>,
    ) -> Result<ImeSession, String> {
        let model_path = exe_dir.join(&cfg.model);
        let weights = RmxModelWeights::load_file(&model_path)?;
        let engine = Arc::new(RimexEngine::new(weights, cfg.threads));
        let mut decoder = BeamSearchDecoder::new(engine, Arc::clone(assets), 0.6, 0.4);
        // Best-effort: Boshiamy mode stays inert if the golden-core TSV is absent.
        if let Ok(idx) =
            rimex_core::boshiamy::BoshiamyIndex::load_file(exe_dir.join(&cfg.boshiamy_table), assets)
        {
            decoder.set_boshiamy_index(Arc::new(idx));
        }
        for (ch, bias) in &cfg.prefs {
            decoder.set_preference(ch, *bias);
        }
        let rolling = RollingContextSession::new(decoder, 128)?;
        let mem_path = exe_dir.join("user_memory.tsv");
        let memory = FastMemory::new(Some(mem_path), cfg.incognito);
        let mut ime = ImeSession::new(rolling, memory, cfg.beam_size);
        ime.typo_tolerance = cfg.typo_tolerance;
        ime.ascii_mode = cfg.start_in_english;
        ime.scheme = cfg.scheme;
        ime.auto_space_en = cfg.auto_space_en;
        ime.zhuyin_tone_fuzzy = cfg.zhuyin_tone_fuzzy;
        Ok(ime)
    }

    /// Updates pure in-memory UI snapshot ONLY (never calls Win32 APIs while holding APP borrow).
    fn sync_ui_state(st: &mut AppState) {
        let ctx = st.ime.get_context();
        let status = st.ime.get_status();
        let dark = st.cfg.theme == "dark";
        st.ui_state
            .update_from(&ctx, &status, dark, &st.cfg.model);
    }

    fn scheme_short(s: InputScheme) -> &'static str {
        match s {
            InputScheme::Xiaohe => "小鶴",
            InputScheme::Zhuyin => "注音",
            InputScheme::Quanpin => "全拼",
            InputScheme::Boshiamy => "嘸蝦米",
        }
    }

    fn format_tray_tip(st: &AppState) -> String {
        let status = st.ime.get_status();
        let mode_s = if status.ascii_mode { "英" } else { "中" };
        let inc_s = if status.incognito { " [無痕]" } else { "" };
        format!(
            "Rimex [{mode_s}|{}]{inc_s} - {}",
            scheme_short(status.scheme),
            st.cfg.model
        )
    }

    fn switch_model(st: &mut AppState, model_name: &str) {
        let prev_ascii = st.ime.ascii_mode;
        let prev_scheme = st.ime.scheme;
        let prev_auto_space = st.ime.auto_space_en;
        let prev_zy_fuzzy = st.ime.zhuyin_tone_fuzzy;
        st.ime.clear_composition();
        let mut next_cfg = st.cfg.clone();
        next_cfg.model = model_name.to_string();
        if let Ok(mut new_ime) = build_ime_session(&st.exe_dir, &next_cfg, &st.assets) {
            new_ime.ascii_mode = prev_ascii;
            new_ime.scheme = prev_scheme;
            new_ime.auto_space_en = prev_auto_space;
            new_ime.zhuyin_tone_fuzzy = prev_zy_fuzzy;
            st.ime = new_ime;
            st.cfg = next_cfg;
            st.cfg.save(&st.ini_path);
            sync_ui_state(st);
        }
    }

    unsafe extern "system" fn ll_keyboard_proc(
        n_code: i32,
        w_param: WPARAM,
        l_param: LPARAM,
    ) -> LRESULT {
        let res = catch_unwind(AssertUnwindSafe(|| -> Option<LRESULT> {
            if n_code < 0 {
                return None;
            }
            let kb = &*(l_param as *const KBDLLHOOKSTRUCT);
            let is_down = matches!(w_param as UINT, WM_KEYDOWN | WM_SYSKEYDOWN);
            let is_up = matches!(w_param as UINT, WM_KEYUP | WM_SYSKEYUP);
            if !is_down && !is_up {
                return None;
            }

            let is_own_injected = kb.dwExtraInfo == RIMEX_EXTRA_INFO;
            let ctrl = (GetAsyncKeyState(VK_CONTROL_WIN) as u16 & 0x8000) != 0;
            let alt = (GetAsyncKeyState(VK_MENU_WIN) as u16 & 0x8000) != 0;
            let win = ((GetAsyncKeyState(VK_LWIN_WIN) as u16)
                | (GetAsyncKeyState(VK_RWIN_WIN) as u16))
                & 0x8000
                != 0;
            let shift = (GetAsyncKeyState(VK_SHIFT_WIN) as u16 & 0x8000) != 0;
            let fg = GetForegroundWindow();

            let mut swallow = false;
            let mut pending_commit: Option<String> = None;
            let mut refresh_hwnd: Option<HWND> = None;
            let mut uia_req: Option<(Arc<UiaTracker>, HWND, HWND)> = None;

            // CRITICAL: Keep APP borrow strictly scoped to pure in-memory state updates!
            // Never call SendInput, SetWindowPos, ShowWindow, or PostMessageW while borrowed.
            APP.with(|cell| {
                let Ok(mut borrow) = cell.try_borrow_mut() else {
                    return;
                };
                let Some(st) = borrow.as_mut() else {
                    return;
                };

                if fg != 0 && fg != st.last_fg {
                    st.last_fg = fg;
                    st.last_uia_surrounding.clear();
                    let _ = st.ime.reset_context();
                    sync_ui_state(st);
                    refresh_hwnd = Some(st.ui.hwnd);
                    uia_req = Some((Arc::clone(&st.uia), fg, st.ui.hwnd));
                }

                // Password field bypass: never intercept or buffer keystrokes inside password boxes.
                if fg != 0 && st.uia.is_password_focused(fg) {
                    if st.ime.is_composing() {
                        st.ime.clear_composition();
                        sync_ui_state(st);
                        refresh_hwnd = Some(st.ui.hwnd);
                    }
                    return;
                }

                let was_composing = st.ime.is_composing();
                let action = handle_key_event(
                    &mut st.ime,
                    &mut st.shift_tap,
                    st.cfg.toggle_key,
                    kb.vkCode,
                    is_down,
                    is_own_injected,
                    ctrl,
                    alt,
                    win,
                    shift,
                );
                let now_composing = st.ime.is_composing();
                if fg != 0 && !was_composing && now_composing {
                    uia_req = Some((Arc::clone(&st.uia), fg, st.ui.hwnd));
                }
                let (commit, refresh_ui, is_consumed) = match action {
                    HookAction::PassThrough { commit, refresh_ui } => (commit, refresh_ui, false),
                    HookAction::Consumed { commit, refresh_ui } => (commit, refresh_ui, true),
                };
                swallow = is_consumed;
                if commit.is_some() {
                    pending_commit = commit;
                }
                if refresh_ui {
                    sync_ui_state(st);
                    refresh_hwnd = Some(st.ui.hwnd);
                }
            });

            if let Some((uia, req_fg, notify_hwnd)) = uia_req {
                uia.request_refresh(req_fg, notify_hwnd);
            }

            if let Some(hwnd) = refresh_hwnd {
                PostMessageW(hwnd, WM_APP_REFRESH_UI, 0, 0);
            }
            if let Some(txt) = pending_commit {
                send_unicode_string(&txt);
            }
            if swallow {
                Some(1)
            } else {
                None
            }
        }));

        if let Ok(Some(ret)) = res {
            return ret;
        }
        CallNextHookEx(0, n_code, w_param, l_param)
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: UINT,
        w_param: WPARAM,
        l_param: LPARAM,
    ) -> LRESULT {
        let res = catch_unwind(AssertUnwindSafe(|| -> LRESULT {
            match msg {
                WM_APP_REFRESH_UI => {
                    let snap = APP.with(|cell| {
                        let Ok(borrow) = cell.try_borrow() else {
                            return None;
                        };
                        borrow.as_ref().map(|st| {
                            (
                                st.ui,
                                st.ui_state.clone(),
                                st.tray,
                                format_tray_tip(st),
                                st.ime.ascii_mode,
                            )
                        })
                    });
                    if let Some((ui, ui_state, tray, tip, ascii_mode)) = snap {
                        ui.update_position_and_show(&ui_state);
                        if let Some(t) = tray {
                            t.update_status(&tip, ascii_mode);
                        }
                    }
                    0
                }
                WM_APP_UIA_READY => {
                    let uia_arc = APP.with(|cell| {
                        cell.try_borrow().ok().and_then(|b| b.as_ref().map(|st| Arc::clone(&st.uia)))
                    });
                    if let Some(uia) = uia_arc {
                        let snap = uia.latest_snapshot();
                        let need_refresh = APP.with(|cell| {
                            let Ok(mut borrow) = cell.try_borrow_mut() else {
                                return false;
                            };
                            let Some(st) = borrow.as_mut() else {
                                return false;
                            };
                            st.ui_state.uia_fg_hwnd = snap.fg_hwnd;
                            st.ui_state.uia_caret_rect = snap.caret_rect;

                            if snap.is_password && st.ime.is_composing() {
                                st.ime.clear_composition();
                                sync_ui_state(st);
                                return true;
                            }
                            if !snap.is_password
                                && snap.fg_hwnd == st.last_fg
                                && !st.ime.is_composing()
                            {
                                if let Some(ref surr) = snap.surrounding {
                                    if !surr.is_empty() && *surr != st.last_uia_surrounding {
                                        if st.ime.set_surrounding_text(surr).is_ok() {
                                            st.last_uia_surrounding = surr.clone();
                                        }
                                    }
                                }
                            }
                            st.ui_state.visible && snap.caret_rect.is_some()
                        });
                        if need_refresh {
                            PostMessageW(hwnd, WM_APP_REFRESH_UI, 0, 0);
                        }
                    }
                    0
                }
                WM_PAINT => {
                    let snap = APP.with(|cell| {
                        let Ok(borrow) = cell.try_borrow() else {
                            return None;
                        };
                        borrow.as_ref().map(|st| (st.ui, st.ui_state.clone()))
                    });
                    if let Some((ui, ui_state)) = snap {
                        ui.paint(&ui_state);
                        0
                    } else {
                        DefWindowProcW(hwnd, msg, w_param, l_param)
                    }
                }
                WM_TIMER => {
                    let fg = GetForegroundWindow();
                    let (need_refresh, keep_topmost_ui, uia_req) = APP.with(|cell| {
                        let Ok(mut borrow) = cell.try_borrow_mut() else {
                            return (false, None, None);
                        };
                        let Some(st) = borrow.as_mut() else {
                            return (false, None, None);
                        };
                        if fg != 0 && fg != st.last_fg {
                            st.last_fg = fg;
                            st.last_uia_surrounding.clear();
                            let _ = st.ime.reset_context();
                            sync_ui_state(st);
                            (true, None, Some((Arc::clone(&st.uia), fg, st.ui.hwnd)))
                        } else if st.ui_state.visible {
                            (false, Some(st.ui), None)
                        } else {
                            (false, None, None)
                        }
                    });
                    if let Some((uia, req_fg, notify_hwnd)) = uia_req {
                        uia.request_refresh(req_fg, notify_hwnd);
                    }
                    if need_refresh {
                        PostMessageW(hwnd, WM_APP_REFRESH_UI, 0, 0);
                    } else if let Some(ui) = keep_topmost_ui {
                        ui.ensure_topmost();
                    }
                    0
                }
                WM_TRAY_CALLBACK => {
                    let ev = (l_param as UINT) & 0xFFFF;
                    if ev == WM_RBUTTONUP {
                        let menu_snap = APP.with(|cell| {
                            let Ok(borrow) = cell.try_borrow() else {
                                return None;
                            };
                            borrow.as_ref().map(|st| {
                                (
                                    st.ime.ascii_mode,
                                    st.ime.scheme,
                                    st.ime.auto_space_en,
                                    st.ime.zhuyin_tone_fuzzy,
                                    st.ime.typo_tolerance,
                                    st.ime.memory.incognito,
                                    st.cfg.theme == "dark",
                                    st.cfg.toggle_key,
                                    st.cfg.model.clone(),
                                    st.available_models.clone(),
                                )
                            })
                        });
                        if let Some((ascii, scheme, auto_sp, zy_fuzzy, typo, incog, dark, tk, model, avail)) = menu_snap {
                            show_context_menu(hwnd, ascii, scheme, auto_sp, zy_fuzzy, typo, incog, dark, tk, &model, &avail);
                        }
                    } else if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                        let pending = APP.with(|cell| {
                            let Ok(mut borrow) = cell.try_borrow_mut() else {
                                return None;
                            };
                            let st = borrow.as_mut()?;
                            st.ime.process_key(KEY_SHIFT_L, 0);
                            let commit = st.ime.take_commit();
                            sync_ui_state(st);
                            Some(commit)
                        });
                        if let Some(commit) = pending {
                            if let Some(txt) = commit {
                                send_unicode_string(&txt);
                            }
                            PostMessageW(hwnd, WM_APP_REFRESH_UI, 0, 0);
                        }
                    }
                    0
                }
                WM_COMMAND => {
                    let cmd_id = w_param & 0xFFFF;
                    let mut pending_commit: Option<String> = None;
                    let mut should_refresh = false;
                    let mut should_quit = false;

                    APP.with(|cell| {
                        let Ok(mut borrow) = cell.try_borrow_mut() else {
                            return;
                        };
                        let Some(st) = borrow.as_mut() else {
                            return;
                        };
                        match cmd_id {
                            IDM_TOGGLE_MODE => {
                                st.ime.process_key(KEY_SHIFT_L, 0);
                                pending_commit = st.ime.take_commit();
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_SCHEME_ZHUYIN => {
                                st.ime.set_scheme(InputScheme::Zhuyin);
                                st.cfg.scheme = InputScheme::Zhuyin;
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_SCHEME_XIAOHE => {
                                st.ime.set_scheme(InputScheme::Xiaohe);
                                st.cfg.scheme = InputScheme::Xiaohe;
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_SCHEME_QUANPIN => {
                                st.ime.set_scheme(InputScheme::Quanpin);
                                st.cfg.scheme = InputScheme::Quanpin;
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_SCHEME_BOSHIAMI => {
                                st.ime.set_scheme(InputScheme::Boshiamy);
                                st.cfg.scheme = InputScheme::Boshiamy;
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_AUTO_SPACE => {
                                st.ime.auto_space_en = !st.ime.auto_space_en;
                                st.cfg.auto_space_en = st.ime.auto_space_en;
                                st.cfg.save(&st.ini_path);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_ZHUYIN_FUZZY => {
                                st.ime.zhuyin_tone_fuzzy = !st.ime.zhuyin_tone_fuzzy;
                                st.cfg.zhuyin_tone_fuzzy = st.ime.zhuyin_tone_fuzzy;
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_KEY_SHIFT => {
                                st.cfg.toggle_key = ToggleKey::Shift;
                                st.cfg.save(&st.ini_path);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_KEY_CTRL_SPACE => {
                                st.cfg.toggle_key = ToggleKey::CtrlSpace;
                                st.cfg.save(&st.ini_path);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_KEY_BOTH => {
                                st.cfg.toggle_key = ToggleKey::Both;
                                st.cfg.save(&st.ini_path);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_TYPO => {
                                st.ime.typo_tolerance = !st.ime.typo_tolerance;
                                st.cfg.typo_tolerance = st.ime.typo_tolerance;
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_INCOGNITO => {
                                let next = !st.ime.memory.incognito;
                                st.ime.set_incognito(next);
                                st.cfg.incognito = next;
                                INCOGNITO_FLAG.store(next, Ordering::Relaxed);
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_TOGGLE_THEME => {
                                st.cfg.theme = if st.cfg.theme == "dark" {
                                    "light".to_string()
                                } else {
                                    "dark".to_string()
                                };
                                st.cfg.save(&st.ini_path);
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_RELOAD_BOSHIAMIY => {
                                // Rebuild the session so build_ime_session
                                // re-reads boshiamy_table from disk.
                                let prev_ascii = st.ime.ascii_mode;
                                let prev_scheme = st.ime.scheme;
                                let prev_auto_space = st.ime.auto_space_en;
                                let prev_zy_fuzzy = st.ime.zhuyin_tone_fuzzy;
                                st.ime.clear_composition();
                                let next_cfg = st.cfg.clone();
                                if let Ok(mut new_ime) =
                                    build_ime_session(&st.exe_dir, &next_cfg, &st.assets)
                                {
                                    new_ime.ascii_mode = prev_ascii;
                                    new_ime.scheme = prev_scheme;
                                    new_ime.auto_space_en = prev_auto_space;
                                    new_ime.zhuyin_tone_fuzzy = prev_zy_fuzzy;
                                    st.ime = new_ime;
                                    st.cfg = next_cfg;
                                    sync_ui_state(st);
                                }
                                should_refresh = true;
                            }
                            IDM_CLEAR_CTX => {
                                let _ = st.ime.reset_context();
                                sync_ui_state(st);
                                should_refresh = true;
                            }
                            IDM_EXIT => {
                                should_quit = true;
                            }
                            id if id >= IDM_MODEL_BASE => {
                                let idx = id - IDM_MODEL_BASE;
                                if let Some(name) = st.available_models.get(idx).cloned() {
                                    switch_model(st, &name);
                                    should_refresh = true;
                                }
                            }
                            _ => {}
                        }
                    });

                    if let Some(txt) = pending_commit {
                        send_unicode_string(&txt);
                    }
                    if should_refresh {
                        PostMessageW(hwnd, WM_APP_REFRESH_UI, 0, 0);
                    }
                    if should_quit {
                        PostQuitMessage(0);
                    }
                    0
                }
                WM_CLOSE | WM_DESTROY => {
                    PostQuitMessage(0);
                    0
                }
                _ => DefWindowProcW(hwnd, msg, w_param, l_param),
            }
        }));

        match res {
            Ok(val) => val,
            Err(_) => DefWindowProcW(hwnd, msg, w_param, l_param),
        }
    }

    pub fn run() -> Result<(), String> {
        unsafe {
            SetProcessDPIAware();
        }

        // Single-instance session mutex (zero admin)
        let mtx_name = to_wide_null("Local\\RimexPortableIME_Mutex");
        let mtx = unsafe { CreateMutexW(std::ptr::null_mut(), 1, mtx_name.as_ptr()) };
        if mtx != 0 && unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                CloseHandle(mtx);
            }
            return Ok(());
        }

        let exe_path = std::env::current_exe().map_err(|e| format!("{e}"))?;
        let exe_dir = exe_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let ini_path = exe_dir.join("rimex.ini");
        let cfg = RimexConfig::load_or_create(&ini_path);
        INCOGNITO_FLAG.store(cfg.incognito, Ordering::Relaxed);

        let crash_log_path = exe_dir.join("rimex_crash.log");
        set_hook(Box::new(move |info| {
            if INCOGNITO_FLAG.load(Ordering::Relaxed) {
                return;
            }
            if let Ok(mut f) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&crash_log_path)
            {
                let _ = writeln!(f, "PANIC: {info}");
            }
        }));

        let available_models = discover_models(&exe_dir);
        let assets = Arc::new(RmxAssets::load_file(exe_dir.join(&cfg.assets))?);
        let ime = build_ime_session(&exe_dir, &cfg, &assets)?;

        let hinst = unsafe { GetModuleHandleW(std::ptr::null()) };
        let ui = CandidateWindow::create(hinst, wnd_proc)?;
        let init_mode = if cfg.start_in_english { "英" } else { "中" };
        let tray = Some(TrayIcon::create(
            hinst,
            ui.hwnd,
            &format!("Rimex [{init_mode}|{}] - {}", scheme_short(cfg.scheme), cfg.model),
            cfg.start_in_english,
        ));

        let hook = unsafe { SetWindowsHookExW(WH_KEYBOARD_LL, ll_keyboard_proc, hinst, 0) };
        if hook == 0 {
            if let Some(t) = &tray {
                t.remove();
            }
            ui.destroy();
            return Err("SetWindowsHookExW failed".to_string());
        }

        unsafe {
            SetTimer(ui.hwnd, FG_TIMER_ID, 250, 0);
        }

        let fg = unsafe { GetForegroundWindow() };
        let uia = Arc::new(UiaTracker::start());
        if fg != 0 {
            uia.request_refresh(fg, ui.hwnd);
        }
        APP.with(|cell| {
            *cell.borrow_mut() = Some(AppState {
                exe_dir,
                ini_path,
                cfg,
                assets,
                ime,
                shift_tap: ShiftTapDetector::default(),
                ui,
                ui_state: CandidateBarState::default(),
                tray,
                uia,
                last_uia_surrounding: String::new(),
                available_models,
                hook,
                last_fg: fg,
            });
        });

        let mut msg = MSG {
            hwnd: 0,
            message: 0,
            wParam: 0,
            lParam: 0,
            time: 0,
            pt: POINT::default(),
            lPrivate: 0,
        };
        while unsafe { GetMessageW(&mut msg, 0, 0, 0) } > 0 {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        let dropped = APP.with(|cell| cell.borrow_mut().take());
        if let Some(st) = dropped {
            unsafe {
                KillTimer(st.ui.hwnd, FG_TIMER_ID);
                UnhookWindowsHookEx(st.hook);
            }
            if let Some(t) = &st.tray {
                t.remove();
            }
            st.ui.destroy();
        }
        if mtx != 0 {
            unsafe {
                CloseHandle(mtx);
            }
        }
        Ok(())
    }
}
