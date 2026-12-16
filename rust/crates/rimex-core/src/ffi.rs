//! Clean C ABI (extern "C") for Rabbit (AutoHotkey v2) and Fcitx5 integration.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::path::PathBuf;
use std::sync::Arc;

use crate::decoder::{BeamSearchDecoder, RollingContextSession};
use crate::format::{RmxAssets, RmxModelWeights};
use crate::memory::FastMemory;
use crate::model::RimexEngine;
use crate::session::ImeSession;

pub struct RimexEngineHandle {
    engine: Arc<RimexEngine>,
    assets: Arc<RmxAssets>,
}

pub struct RimexSessionHandle {
    ime: ImeSession,
}

fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

fn write_c_string(s: &str, out_buf: *mut c_char, buf_cap: usize) -> c_int {
    if out_buf.is_null() || buf_cap == 0 {
        return -1;
    }
    let bytes = s.as_bytes();
    let copy_len = bytes.len().min(buf_cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, copy_len);
        *out_buf.add(copy_len) = 0;
    }
    copy_len as c_int
}

#[no_mangle]
pub extern "C" fn rimex_engine_new(
    model_path: *const c_char,
    assets_path: *const c_char,
    num_threads: c_int,
) -> *mut RimexEngineHandle {
    let (Some(m_str), Some(a_str)) = (cstr_to_str(model_path), cstr_to_str(assets_path)) else {
        return std::ptr::null_mut();
    };
    let Ok(weights) = RmxModelWeights::load_file(m_str) else {
        return std::ptr::null_mut();
    };
    let Ok(assets) = RmxAssets::load_file(a_str) else {
        return std::ptr::null_mut();
    };
    let threads = if num_threads <= 0 { 2 } else { num_threads as usize };
    let engine = Arc::new(RimexEngine::new(weights, threads));
    Box::into_raw(Box::new(RimexEngineHandle {
        engine,
        assets: Arc::new(assets),
    }))
}

#[no_mangle]
pub extern "C" fn rimex_engine_free(handle: *mut RimexEngineHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub extern "C" fn rimex_session_new(
    engine_handle: *const RimexEngineHandle,
    memory_path: *const c_char,
    incognito: c_int,
) -> *mut RimexSessionHandle {
    if engine_handle.is_null() {
        return std::ptr::null_mut();
    }
    let eh = unsafe { &*engine_handle };
    let mut dec = BeamSearchDecoder::new(Arc::clone(&eh.engine), Arc::clone(&eh.assets), 0.6, 0.4);
    dec.set_preference("喔", 1.5);
    dec.set_preference("哦", -1.5);
    dec.set_preference("欸", 1.5);
    dec.set_preference("誒", -2.0);
    dec.set_preference("臺", -1.5);
    dec.set_preference("裏", -2.0);
    dec.set_preference("着", -2.0);
    let Ok(rolling) = RollingContextSession::new(dec, 128) else {
        return std::ptr::null_mut();
    };
    let mem_path = cstr_to_str(memory_path)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mem = FastMemory::new(mem_path, incognito != 0);
    let ime = ImeSession::new(rolling, mem, 12);
    Box::into_raw(Box::new(RimexSessionHandle { ime }))
}

#[no_mangle]
pub extern "C" fn rimex_session_free(session: *mut RimexSessionHandle) {
    if !session.is_null() {
        unsafe {
            drop(Box::from_raw(session));
        }
    }
}

/// Rabbit #1: process_key(key, modifiers) -> 1 if consumed, 0 if pass-through.
#[no_mangle]
pub extern "C" fn rimex_process_key(
    session: *mut RimexSessionHandle,
    key: u32,
    modifiers: u32,
) -> c_int {
    if session.is_null() {
        return 0;
    }
    let s = unsafe { &mut *session };
    if s.ime.process_key(key, modifiers) {
        1
    } else {
        0
    }
}

/// Rabbit #2: get_context(...) writes JSON payload `{preedit,raw_keys,page,total,highlighted,candidates}` into out_buf.
#[no_mangle]
pub extern "C" fn rimex_get_context(
    session: *const RimexSessionHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
) -> c_int {
    if session.is_null() {
        return -1;
    }
    let s = unsafe { &*session };
    let ctx = s.ime.get_context();
    let mut cands_json = String::from("[");
    for (i, (text, is_rare)) in ctx.candidates.iter().enumerate() {
        if i > 0 {
            cands_json.push(',');
        }
        let esc = escape_json_str(text);
        cands_json.push_str(&format!("{{\"text\":\"{esc}\",\"rare\":{is_rare}}}"));
    }
    cands_json.push(']');
    let json = format!(
        "{{\"preedit\":\"{}\",\"raw_keys\":\"{}\",\"caret_pos\":{},\"page\":{},\"page_size\":{},\"total_candidates\":{},\"highlighted\":{},\"candidates\":{}}}",
        escape_json_str(&ctx.preedit),
        escape_json_str(&ctx.raw_keys),
        ctx.caret_pos,
        ctx.page,
        ctx.page_size,
        ctx.total_candidates,
        ctx.highlighted,
        cands_json,
    );
    write_c_string(&json, out_buf, buf_cap)
}

/// Rabbit #3: get_commit(...) takes pending commit UTF-8 string (0 if none, >0 byte len if present).
#[no_mangle]
pub extern "C" fn rimex_get_commit(
    session: *mut RimexSessionHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
) -> c_int {
    if session.is_null() {
        return -1;
    }
    let s = unsafe { &mut *session };
    match s.ime.take_commit() {
        Some(text) => write_c_string(&text, out_buf, buf_cap),
        None => write_c_string("", out_buf, buf_cap),
    }
}

/// Rabbit #4: get_status(...) writes JSON `{ascii_mode,composing,context_len,incognito,typo_tolerance}`.
#[no_mangle]
pub extern "C" fn rimex_get_status(
    session: *const RimexSessionHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
) -> c_int {
    if session.is_null() {
        return -1;
    }
    let s = unsafe { &*session };
    let st = s.ime.get_status();
    let json = format!(
        "{{\"ascii_mode\":{},\"composing\":{},\"context_len\":{},\"incognito\":{},\"typo_tolerance\":{},\"scheme\":\"{}\",\"selecting_candidates\":{},\"auto_space_en\":{},\"zhuyin_tone_fuzzy\":{}}}",
        st.ascii_mode,
        st.composing,
        st.context_len,
        st.incognito,
        st.typo_tolerance,
        st.scheme.as_str(),
        st.selecting_candidates,
        st.auto_space_en,
        st.zhuyin_tone_fuzzy
    );
    write_c_string(&json, out_buf, buf_cap)
}

/// Rabbit #5: clear_composition()
#[no_mangle]
pub extern "C" fn rimex_clear_composition(session: *mut RimexSessionHandle) {
    if !session.is_null() {
        let s = unsafe { &mut *session };
        s.ime.clear_composition();
    }
}

#[no_mangle]
pub extern "C" fn rimex_set_surrounding_text(
    session: *mut RimexSessionHandle,
    text: *const c_char,
) -> c_int {
    if session.is_null() {
        return -1;
    }
    let s = unsafe { &mut *session };
    let txt = cstr_to_str(text).unwrap_or("");
    if s.ime.set_surrounding_text(txt).is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn rimex_reset_context(session: *mut RimexSessionHandle) -> c_int {
    if session.is_null() {
        return -1;
    }
    let s = unsafe { &mut *session };
    if s.ime.reset_context().is_ok() {
        0
    } else {
        -1
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn test_ffi_roundtrip_on_8m_q8() {
        let m_path = PathBuf::from("../../../exports/rimex_8m_q8.rmx");
        let a_path = PathBuf::from("../../../exports/assets.rmx");
        assert!(m_path.exists() && a_path.exists(), "missing exports");
        let cm = CString::new(m_path.to_str().unwrap()).unwrap();
        let ca = CString::new(a_path.to_str().unwrap()).unwrap();
        let eng = rimex_engine_new(cm.as_ptr(), ca.as_ptr(), 2);
        assert!(!eng.is_null());

        let sess = rimex_session_new(eng, std::ptr::null(), 1);
        assert!(!sess.is_null());

        for &b in b"jbtmtmqihfhc " {
            assert_eq!(rimex_process_key(sess, b as u32, 0), 1);
        }

        let mut buf = vec![0u8; 4096];
        let len = rimex_get_commit(sess, buf.as_mut_ptr() as *mut c_char, buf.len());
        assert!(len > 0);
        let committed = std::str::from_utf8(&buf[..len as usize]).unwrap();
        assert_eq!(committed, "今天天氣很好");

        let mut st_buf = vec![0u8; 512];
        let st_len = rimex_get_status(sess, st_buf.as_mut_ptr() as *mut c_char, st_buf.len());
        assert!(st_len > 0);
        let st_json = std::str::from_utf8(&st_buf[..st_len as usize]).unwrap();
        assert!(st_json.contains("\"context_len\":6"));

        rimex_clear_composition(sess);
        rimex_reset_context(sess);
        rimex_session_free(sess);
        rimex_engine_free(eng);
    }
}
