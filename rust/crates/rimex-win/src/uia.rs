//! Read-Only Background UI Automation Tracker (`IUIAutomation`, zero external crates).
//!
//! Runs COM (`COINIT_MULTITHREADED`) on a dedicated background worker thread so
//! `WH_KEYBOARD_LL` is NEVER blocked. Uses strictly read-only UIA patterns:
//! - Password field detection (`get_CurrentIsPassword`) for instant passthrough
//! - Caret screen rectangle (`TextPattern::GetSelection -> GetBoundingRectangles`)
//! - Up to 128 chars of preceding surrounding text for context-aware decoding

#![allow(non_snake_case, dead_code)]

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::win32::{PostMessageW, BOOL, GUID, HWND, WM_APP_UIA_READY};

const COINIT_MULTITHREADED: u32 = 0x0;
const CLSCTX_INPROC_SERVER: u32 = 0x1;
const UIA_TEXT_PATTERN_ID: i32 = 10014;
const TEXT_ENDPOINT_START: i32 = 0;
const TEXT_ENDPOINT_END: i32 = 1;
const TEXT_UNIT_CHARACTER: i32 = 0;

// Verified directly against mingw-w64 `uiautomationclient.h`:
const CLSID_CUI_AUTOMATION: GUID = GUID {
    Data1: 0xff48_dba4,
    Data2: 0x60ef,
    Data3: 0x4201,
    Data4: [0xaa, 0x87, 0x54, 0x10, 0x3e, 0xef, 0x59, 0x4e],
};

const IID_IUI_AUTOMATION: GUID = GUID {
    Data1: 0x30cb_e57d,
    Data2: 0xd9d0,
    Data3: 0x452a,
    Data4: [0xab, 0x13, 0x7a, 0xc5, 0xac, 0x48, 0x25, 0xee],
};

const IID_IUI_AUTOMATION_TEXT_PATTERN: GUID = GUID {
    Data1: 0x32eb_a289,
    Data2: 0x3583,
    Data3: 0x42c9,
    Data4: [0x9c, 0x59, 0x3b, 0x6d, 0x9a, 0x1e, 0x9b, 0x6a],
};

#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(pvReserved: *mut c_void, dwCoInit: u32) -> i32;
    fn CoUninitialize();
    fn CoCreateInstance(
        rclsid: *const GUID,
        pUnkOuter: *mut c_void,
        dwClsContext: u32,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> i32;
}

#[link(name = "oleaut32")]
extern "system" {
    fn SysStringLen(pbstr: *const u16) -> u32;
    fn SysFreeString(bstrString: *mut u16);
    fn SafeArrayGetLBound(psa: *mut c_void, nDim: u32, plLbound: *mut i32) -> i32;
    fn SafeArrayGetUBound(psa: *mut c_void, nDim: u32, plUbound: *mut i32) -> i32;
    fn SafeArrayAccessData(psa: *mut c_void, ppvData: *mut *mut c_void) -> i32;
    fn SafeArrayUnaccessData(psa: *mut c_void) -> i32;
    fn SafeArrayDestroy(psa: *mut c_void) -> i32;
}

/// Minimal COM RAII smart pointer calling `IUnknown::Release` (vtable slot 2) on drop.
struct ComPtr(*mut c_void);

impl ComPtr {
    #[inline]
    unsafe fn vtbl_fn<F: Copy>(&self, slot: usize) -> F {
        let vtbl = *(self.0 as *const *const usize);
        let ptr = *vtbl.add(slot);
        std::mem::transmute_copy(&ptr)
    }

    unsafe fn query_interface(&self, iid: &GUID) -> Option<ComPtr> {
        let mut out: *mut c_void = std::ptr::null_mut();
        let qi: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32 =
            self.vtbl_fn(0);
        let hr = qi(self.0, iid as *const GUID, &mut out);
        if hr >= 0 && !out.is_null() {
            Some(ComPtr(out))
        } else {
            None
        }
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 = self.vtbl_fn(2);
                release(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

struct BstrGuard(*mut u16);

impl BstrGuard {
    fn into_string(&self) -> String {
        if self.0.is_null() {
            return String::new();
        }
        unsafe {
            let len = SysStringLen(self.0) as usize;
            if len == 0 {
                return String::new();
            }
            let slice = std::slice::from_raw_parts(self.0, len);
            String::from_utf16_lossy(slice)
        }
    }
}

impl Drop for BstrGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                SysFreeString(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

struct SafeArrayGuard(*mut c_void);

impl Drop for SafeArrayGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                SafeArrayDestroy(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

#[derive(Clone, Default, Debug)]
pub struct UiaSnapshot {
    pub fg_hwnd: HWND,
    pub is_password: bool,
    pub caret_rect: Option<(i32, i32, i32, i32)>, // (left, top, width, height)
    pub surrounding: Option<String>,
}

#[derive(Default)]
struct PendingReq {
    fg_hwnd: HWND,
    notify_hwnd: HWND,
    has_work: bool,
    stop: bool,
}

pub struct UiaTracker {
    req_state: Arc<(Mutex<PendingReq>, Condvar)>,
    snapshot: Arc<Mutex<UiaSnapshot>>,
    pw_active: Arc<AtomicBool>,
    pw_fg: Arc<AtomicIsize>,
    worker: Option<JoinHandle<()>>,
}

impl UiaTracker {
    pub fn start() -> Self {
        let req_state = Arc::new((Mutex::new(PendingReq::default()), Condvar::new()));
        let snapshot = Arc::new(Mutex::new(UiaSnapshot::default()));
        let pw_active = Arc::new(AtomicBool::new(false));
        let pw_fg = Arc::new(AtomicIsize::new(0));

        let req_clone = Arc::clone(&req_state);
        let snap_clone = Arc::clone(&snapshot);
        let pw_active_clone = Arc::clone(&pw_active);
        let pw_fg_clone = Arc::clone(&pw_fg);

        let worker = thread::spawn(move || {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                uia_worker_loop(req_clone, snap_clone, pw_active_clone, pw_fg_clone);
            }));
        });

        Self {
            req_state,
            snapshot,
            pw_active,
            pw_fg,
            worker: Some(worker),
        }
    }

    /// Lock-free O(1) check safe to call directly inside `WH_KEYBOARD_LL`.
    #[inline]
    pub fn is_password_focused(&self, fg_hwnd: HWND) -> bool {
        self.pw_active.load(Ordering::Acquire) && self.pw_fg.load(Ordering::Acquire) == fg_hwnd
    }

    /// Coalescing async refresh trigger (never blocks the hook thread).
    pub fn request_refresh(&self, fg_hwnd: HWND, notify_hwnd: HWND) {
        if fg_hwnd == 0 {
            return;
        }
        let (lock, cv) = &*self.req_state;
        if let Ok(mut guard) = lock.try_lock() {
            guard.fg_hwnd = fg_hwnd;
            guard.notify_hwnd = notify_hwnd;
            guard.has_work = true;
            cv.notify_one();
        }
    }

    pub fn latest_snapshot(&self) -> UiaSnapshot {
        self.snapshot
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl Drop for UiaTracker {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.req_state;
            if let Ok(mut guard) = lock.lock() {
                guard.stop = true;
                cv.notify_one();
            }
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn uia_worker_loop(
    req_state: Arc<(Mutex<PendingReq>, Condvar)>,
    snapshot: Arc<Mutex<UiaSnapshot>>,
    pw_active: Arc<AtomicBool>,
    pw_fg: Arc<AtomicIsize>,
) {
    let hr_init = unsafe { CoInitializeEx(std::ptr::null_mut(), COINIT_MULTITHREADED) };
    let need_uninit = hr_init >= 0;

    let uia_opt = unsafe { create_uia_instance() };
    let Some(uia) = uia_opt else {
        if need_uninit {
            unsafe { CoUninitialize() };
        }
        return;
    };

    let (lock, cv) = &*req_state;
    loop {
        let (fg_hwnd, notify_hwnd) = {
            let Ok(mut guard) = lock.lock() else {
                break;
            };
            while !guard.has_work && !guard.stop {
                guard = match cv.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if guard.stop {
                break;
            }
            guard.has_work = false;
            (guard.fg_hwnd, guard.notify_hwnd)
        };

        let snap = unsafe { query_focused_snapshot(&uia, fg_hwnd) };
        pw_fg.store(snap.fg_hwnd, Ordering::Release);
        pw_active.store(snap.is_password, Ordering::Release);

        if let Ok(mut dst) = snapshot.lock() {
            *dst = snap;
        }
        if notify_hwnd != 0 {
            unsafe {
                PostMessageW(notify_hwnd, WM_APP_UIA_READY, fg_hwnd as usize, 0);
            }
        }
    }

    drop(uia);
    if need_uninit {
        unsafe { CoUninitialize() };
    }
}

unsafe fn create_uia_instance() -> Option<ComPtr> {
    let mut raw_uia: *mut c_void = std::ptr::null_mut();
    let hr = CoCreateInstance(
        &CLSID_CUI_AUTOMATION,
        std::ptr::null_mut(),
        CLSCTX_INPROC_SERVER,
        &IID_IUI_AUTOMATION,
        &mut raw_uia,
    );
    if hr >= 0 && !raw_uia.is_null() {
        Some(ComPtr(raw_uia))
    } else {
        None
    }
}

unsafe fn read_first_rect_from_range(range: &ComPtr) -> Option<(i32, i32, i32, i32)> {
    // IUIAutomationTextRange::GetBoundingRectangles = vtable slot 10
    let get_rects: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
        range.vtbl_fn(10);
    let mut psa_raw: *mut c_void = std::ptr::null_mut();
    let hr = get_rects(range.0, &mut psa_raw);
    if hr < 0 || psa_raw.is_null() {
        return None;
    }
    let psa = SafeArrayGuard(psa_raw);
    let mut lb = 0i32;
    let mut ub = -1i32;
    if SafeArrayGetLBound(psa.0, 1, &mut lb) < 0 || SafeArrayGetUBound(psa.0, 1, &mut ub) < 0 {
        return None;
    }
    let count = ub - lb + 1;
    if count < 4 {
        return None;
    }
    let mut data_ptr: *mut c_void = std::ptr::null_mut();
    if SafeArrayAccessData(psa.0, &mut data_ptr) < 0 || data_ptr.is_null() {
        return None;
    }
    let slice = std::slice::from_raw_parts(data_ptr as *const f64, count as usize);
    let rect = (
        slice[0].round() as i32,
        slice[1].round() as i32,
        slice[2].round() as i32,
        slice[3].round() as i32,
    );
    let _ = SafeArrayUnaccessData(psa.0);
    if rect.3 > 0 && rect.3 < 240 && (rect.0 != 0 || rect.1 != 0) {
        Some(rect)
    } else {
        None
    }
}

unsafe fn extract_caret_rect(range: &ComPtr) -> Option<(i32, i32, i32, i32)> {
    if let Some(r) = read_first_rect_from_range(range) {
        return Some(r);
    }
    // Collapsed carets in some Chromium/Electron editors return empty rects;
    // step 1 char backward on a cloned range and use its right edge.
    // IUIAutomationTextRange::Clone = slot 3, MoveEndpointByUnit = slot 14
    let clone_fn: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
        range.vtbl_fn(3);
    let mut cloned_raw: *mut c_void = std::ptr::null_mut();
    if clone_fn(range.0, &mut cloned_raw) < 0 || cloned_raw.is_null() {
        return None;
    }
    let cloned = ComPtr(cloned_raw);
    let move_unit: unsafe extern "system" fn(*mut c_void, i32, i32, i32, *mut i32) -> i32 =
        cloned.vtbl_fn(14);
    let mut moved = 0i32;
    if move_unit(cloned.0, TEXT_ENDPOINT_START, TEXT_UNIT_CHARACTER, -1, &mut moved) >= 0
        && moved < 0
    {
        if let Some((l, t, w, h)) = read_first_rect_from_range(&cloned) {
            return Some((l + w, t, 2, h));
        }
    }
    None
}

unsafe fn extract_surrounding_text(range: &ComPtr) -> Option<String> {
    // Clone = slot 3, GetText = slot 12, MoveEndpointByUnit = slot 14, MoveEndpointByRange = slot 15
    let clone_fn: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
        range.vtbl_fn(3);
    let mut cloned_raw: *mut c_void = std::ptr::null_mut();
    if clone_fn(range.0, &mut cloned_raw) < 0 || cloned_raw.is_null() {
        return None;
    }
    let cloned = ComPtr(cloned_raw);

    let move_range: unsafe extern "system" fn(*mut c_void, i32, *mut c_void, i32) -> i32 =
        cloned.vtbl_fn(15);
    let _ = move_range(cloned.0, TEXT_ENDPOINT_END, range.0, TEXT_ENDPOINT_START);

    let move_unit: unsafe extern "system" fn(*mut c_void, i32, i32, i32, *mut i32) -> i32 =
        cloned.vtbl_fn(14);
    let mut moved = 0i32;
    let hr_mv = move_unit(
        cloned.0,
        TEXT_ENDPOINT_START,
        TEXT_UNIT_CHARACTER,
        -128,
        &mut moved,
    );
    if hr_mv < 0 || moved == 0 {
        return None;
    }

    let get_text: unsafe extern "system" fn(*mut c_void, i32, *mut *mut u16) -> i32 =
        cloned.vtbl_fn(12);
    let mut bstr_raw: *mut u16 = std::ptr::null_mut();
    if get_text(cloned.0, 128, &mut bstr_raw) < 0 || bstr_raw.is_null() {
        return None;
    }
    let bstr = BstrGuard(bstr_raw);
    let raw = bstr.into_string().replace('\r', "");
    if raw.is_empty() {
        return None;
    }
    let chars: Vec<char> = raw.chars().collect();
    let start = chars.len().saturating_sub(128);
    let trimmed: String = chars[start..].iter().collect();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

unsafe fn query_focused_snapshot(uia: &ComPtr, fg_hwnd: HWND) -> UiaSnapshot {
    let mut out = UiaSnapshot {
        fg_hwnd,
        is_password: false,
        caret_rect: None,
        surrounding: None,
    };

    // IUIAutomation::GetFocusedElement = vtable slot 8
    let get_focused: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
        uia.vtbl_fn(8);
    let mut elem_raw: *mut c_void = std::ptr::null_mut();
    if get_focused(uia.0, &mut elem_raw) < 0 || elem_raw.is_null() {
        return out;
    }
    let elem = ComPtr(elem_raw);

    // 1. Check password field FIRST (IUIAutomationElement::get_CurrentIsPassword = slot 35)
    let get_is_pw: unsafe extern "system" fn(*mut c_void, *mut BOOL) -> i32 = elem.vtbl_fn(35);
    let mut is_pw: BOOL = 0;
    if get_is_pw(elem.0, &mut is_pw) >= 0 && is_pw != 0 {
        out.is_password = true;
        return out;
    }

    // 2. Try TextPattern (IUIAutomationElement::GetCurrentPattern = slot 16)
    let get_pattern: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> i32 =
        elem.vtbl_fn(16);
    let mut unk_raw: *mut c_void = std::ptr::null_mut();
    if get_pattern(elem.0, UIA_TEXT_PATTERN_ID, &mut unk_raw) < 0 || unk_raw.is_null() {
        return out;
    }
    let unk = ComPtr(unk_raw);
    let Some(text_pat) = unk.query_interface(&IID_IUI_AUTOMATION_TEXT_PATTERN) else {
        return out;
    };

    // IUIAutomationTextPattern::GetSelection = slot 5
    let get_sel: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
        text_pat.vtbl_fn(5);
    let mut arr_raw: *mut c_void = std::ptr::null_mut();
    if get_sel(text_pat.0, &mut arr_raw) < 0 || arr_raw.is_null() {
        return out;
    }
    let arr = ComPtr(arr_raw);

    // IUIAutomationTextRangeArray::get_Length = slot 3, GetElement = slot 4
    let get_len: unsafe extern "system" fn(*mut c_void, *mut i32) -> i32 = arr.vtbl_fn(3);
    let mut len = 0i32;
    if get_len(arr.0, &mut len) < 0 || len <= 0 {
        return out;
    }
    let get_el: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> i32 =
        arr.vtbl_fn(4);
    let mut range_raw: *mut c_void = std::ptr::null_mut();
    if get_el(arr.0, 0, &mut range_raw) < 0 || range_raw.is_null() {
        return out;
    }
    let range = ComPtr(range_raw);

    out.caret_rect = extract_caret_rect(&range);
    out.surrounding = extract_surrounding_text(&range);
    out
}
