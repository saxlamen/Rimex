//! OS-independent keyboard hook dispatch logic (fully unit-tested on Linux & Windows).

use rimex_core::schemes::InputScheme;
use rimex_core::session::{
    ImeSession, KEY_BACKSPACE, KEY_DOWN, KEY_ESCAPE, KEY_PAGE_DOWN, KEY_PAGE_UP, KEY_RETURN,
    KEY_SHIFT_L, KEY_TAB, KEY_UP, KEY_ZH_BANG, KEY_ZH_COLON, KEY_ZH_COMMA, KEY_ZH_PERIOD,
    KEY_ZH_QUESTION, MOD_SHIFT,
};

use crate::config::ToggleKey;

// Win32 Virtual-Key constants
pub const VK_BACK: u32 = 0x08;
pub const VK_TAB: u32 = 0x09;
pub const VK_RETURN: u32 = 0x0D;
pub const VK_SHIFT: u32 = 0x10;
pub const VK_ESCAPE: u32 = 0x1B;
pub const VK_SPACE: u32 = 0x20;
pub const VK_PRIOR: u32 = 0x21; // PageUp
pub const VK_NEXT: u32 = 0x22;  // PageDown
pub const VK_UP: u32 = 0x26;
pub const VK_DOWN: u32 = 0x28;
pub const VK_LSHIFT: u32 = 0xA0;
pub const VK_RSHIFT: u32 = 0xA1;
pub const VK_OEM_1: u32 = 0xBA;      // ';:'
pub const VK_OEM_PLUS: u32 = 0xBB;   // '=+'
pub const VK_OEM_COMMA: u32 = 0xBC;  // ',<'
pub const VK_OEM_MINUS: u32 = 0xBD;  // '-_'
pub const VK_OEM_PERIOD: u32 = 0xBE; // '.>'
pub const VK_OEM_2: u32 = 0xBF;      // '/?'
pub const VK_OEM_7: u32 = 0xDE;      // '\'"'

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookAction {
    PassThrough {
        commit: Option<String>,
        refresh_ui: bool,
    },
    Consumed {
        commit: Option<String>,
        refresh_ui: bool,
    },
}

impl HookAction {
    pub const fn pass() -> Self {
        Self::PassThrough {
            commit: None,
            refresh_ui: false,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ShiftTapDetector {
    shift_armed: bool,
}

impl ShiftTapDetector {
    #[inline]
    pub fn is_shift_vk(vk: u32) -> bool {
        matches!(vk, VK_SHIFT | VK_LSHIFT | VK_RSHIFT)
    }

    /// Returns `true` when a pure Shift tap completes on keyup.
    pub fn on_event(&mut self, vk: u32, is_down: bool) -> bool {
        if Self::is_shift_vk(vk) {
            if is_down {
                self.shift_armed = true;
                false
            } else {
                let was_armed = self.shift_armed;
                self.shift_armed = false;
                was_armed
            }
        } else {
            if is_down {
                self.shift_armed = false;
            }
            false
        }
    }

    pub fn disarm(&mut self) {
        self.shift_armed = false;
    }
}

pub fn handle_key_event(
    ime: &mut ImeSession,
    shift_tap: &mut ShiftTapDetector,
    toggle_key: ToggleKey,
    vk: u32,
    is_down: bool,
    is_own_injected: bool,
    ctrl_down: bool,
    alt_down: bool,
    win_down: bool,
    shift_down: bool,
) -> HookAction {
    if is_own_injected {
        return HookAction::pass();
    }

    // Ctrl+Space toggle checked BEFORE generic Ctrl passthrough.
    if toggle_key.allows_ctrl_space()
        && vk == VK_SPACE
        && is_down
        && ctrl_down
        && !alt_down
        && !win_down
        && !shift_down
    {
        shift_tap.disarm();
        ime.process_key(KEY_SHIFT_L, 0);
        let commit = ime.take_commit();
        return HookAction::Consumed {
            commit,
            refresh_ui: true,
        };
    }

    if ctrl_down || alt_down || win_down {
        shift_tap.disarm();
        return HookAction::pass();
    }

    // Pure Shift tap on keyup toggles Chinese / English mode,
    // ALWAYS passing Shift UP through to Windows so the modifier state never gets stuck.
    if ShiftTapDetector::is_shift_vk(vk) {
        if shift_tap.on_event(vk, is_down) && toggle_key.allows_shift() {
            ime.process_key(KEY_SHIFT_L, 0);
            let commit = ime.take_commit();
            return HookAction::PassThrough {
                commit,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Only intercept keydowns for regular keys (keyup passes through cleanly).
    shift_tap.on_event(vk, is_down);
    if !is_down {
        return HookAction::pass();
    }

    if ime.ascii_mode {
        return HookAction::pass();
    }

    // Shift + A..Z passes through as uppercase English.
    if shift_down && (0x41..=0x5A).contains(&vk) {
        return HookAction::pass();
    }

    // Regular Xiaohe letters a..z
    if (0x41..=0x5A).contains(&vk) {
        let lower = (vk as u8 + 32) as u32;
        if ime.process_key(lower, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Shift+1 -> '！' (all schemes)
    if vk == 0x31 && shift_down {
        if ime.process_key(KEY_ZH_BANG, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Digits 0..=9:
    // - In Zhuyin when not in candidate-selection mode, digits 0..=9 are Bopomofo consonants/finals/tones.
    // - Otherwise, digits 1..=5 select candidates while composing.
    if !shift_down && (0x30..=0x39).contains(&vk) {
        if ime.scheme == InputScheme::Zhuyin && !ime.selecting_candidates {
            if ime.process_key(vk, 0) {
                return HookAction::Consumed {
                    commit: ime.take_commit(),
                    refresh_ui: true,
                };
            }
            return HookAction::pass();
        }
        if (0x31..=0x35).contains(&vk) && ime.is_composing() && ime.process_key(vk, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Space -> commit top candidate if composing
    if vk == VK_SPACE {
        if ime.is_composing() && ime.process_key(b' ' as u32, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Enter -> when composing, commit raw ASCII string (e.g., "github" + Enter)
    if vk == VK_RETURN {
        if ime.is_composing() && ime.process_key(KEY_RETURN, MOD_SHIFT) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Backspace / Escape
    if vk == VK_BACK {
        if ime.is_composing() && ime.process_key(KEY_BACKSPACE, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }
    if vk == VK_ESCAPE {
        if ime.is_composing() && ime.process_key(KEY_ESCAPE, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Tab while composing: jump directly to single-char candidate page
    if vk == VK_TAB && !shift_down {
        if ime.is_composing() && ime.process_key(KEY_TAB, 0) {
            return HookAction::Consumed {
                commit: None,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Up / Down arrows:
    // - In Zhuyin: Down enters candidate selection (or pages down); Up exits selection (or pages up).
    // - In Xiaohe/Quanpin: Up/Down paginate candidates.
    if !shift_down && vk == VK_UP {
        if ime.is_composing() && ime.process_key(KEY_UP, 0) {
            return HookAction::Consumed {
                commit: None,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }
    if !shift_down && vk == VK_DOWN {
        if ime.is_composing() && ime.process_key(KEY_DOWN, 0) {
            return HookAction::Consumed {
                commit: None,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Pagination: PageUp / PageDown, and '-' / '=' (when not Bopomofo 'ㄦ')
    if !shift_down && vk == VK_PRIOR {
        if ime.is_composing() && ime.process_key(KEY_PAGE_UP, 0) {
            return HookAction::Consumed {
                commit: None,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }
    if !shift_down && vk == VK_NEXT {
        if ime.is_composing() && ime.process_key(KEY_PAGE_DOWN, 0) {
            return HookAction::Consumed {
                commit: None,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }
    if !shift_down && vk == VK_OEM_MINUS {
        if ime.scheme == InputScheme::Zhuyin && !ime.selecting_candidates {
            if ime.process_key(b'-' as u32, 0) {
                return HookAction::Consumed {
                    commit: ime.take_commit(),
                    refresh_ui: true,
                };
            }
            return HookAction::pass();
        }
        if ime.is_composing() && ime.process_key(KEY_PAGE_UP, 0) {
            return HookAction::Consumed {
                commit: None,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }
    if !shift_down && vk == VK_OEM_PLUS {
        if ime.is_composing() && ime.process_key(KEY_PAGE_DOWN, 0) {
            return HookAction::Consumed {
                commit: None,
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Quanpin syllable separator `'`
    if ime.scheme == InputScheme::Quanpin && !shift_down && vk == VK_OEM_7 && ime.is_composing() {
        if ime.process_key(b'\'' as u32, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
        return HookAction::pass();
    }

    // Scheme-aware Bopomofo symbols vs full-width Chinese punctuation
    if ime.scheme == InputScheme::Zhuyin {
        let mapped_zy = match (vk, shift_down) {
            (VK_OEM_COMMA, false) => Some(b',' as u32),
            (VK_OEM_PERIOD, false) => Some(b'.' as u32),
            (VK_OEM_2, false) => Some(b'/' as u32),
            (VK_OEM_1, false) => Some(b';' as u32),
            (VK_OEM_COMMA, true) => Some(KEY_ZH_COMMA),
            (VK_OEM_PERIOD, true) => Some(KEY_ZH_PERIOD),
            (VK_OEM_2, true) => Some(KEY_ZH_QUESTION),
            (VK_OEM_1, true) => Some(KEY_ZH_COLON),
            _ => None,
        };
        if let Some(k) = mapped_zy {
            if ime.process_key(k, 0) {
                return HookAction::Consumed {
                    commit: ime.take_commit(),
                    refresh_ui: true,
                };
            }
        }
        return HookAction::pass();
    }

    // Full-width Chinese punctuation for Xiaohe / Quanpin: , . ? ; :
    let punct_ascii = match (vk, shift_down) {
        (VK_OEM_COMMA, false) => Some(b','),
        (VK_OEM_PERIOD, false) => Some(b'.'),
        (VK_OEM_2, true) => Some(b'?'),
        (VK_OEM_1, false) => Some(b';'),
        (VK_OEM_1, true) => Some(b':'),
        _ => None,
    };
    if let Some(p) = punct_ascii {
        if ime.process_key(p as u32, 0) {
            return HookAction::Consumed {
                commit: ime.take_commit(),
                refresh_ui: true,
            };
        }
    }

    HookAction::pass()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rimex_core::decoder::{BeamSearchDecoder, RollingContextSession};
    use rimex_core::format::{RmxAssets, RmxModelWeights};
    use rimex_core::memory::FastMemory;
    use rimex_core::model::RimexEngine;
    use std::path::Path;
    use std::sync::Arc;

    fn make_test_ime() -> ImeSession {
        let m_path = Path::new("../../../exports/rimex_8m_q8.rmx");
        let a_path = Path::new("../../../exports/assets.rmx");
        assert!(m_path.exists() && a_path.exists());
        let weights = RmxModelWeights::load_file(m_path).unwrap();
        let assets = Arc::new(RmxAssets::load_file(a_path).unwrap());
        let engine = Arc::new(RimexEngine::new(weights, 2));
        let mut dec = BeamSearchDecoder::new(engine, assets, 0.6, 0.4);
        for (ch, b) in [
            ("喔", 1.5),
            ("哦", -1.5),
            ("欸", 1.5),
            ("誒", -2.0),
            ("臺", -1.5),
            ("裏", -2.0),
            ("着", -2.0),
        ] {
            dec.set_preference(ch, b);
        }
        let rolling = RollingContextSession::new(dec, 128).unwrap();
        ImeSession::new(rolling, FastMemory::new(None, true), 12)
    }

    #[test]
    fn test_hook_dispatch_and_toggle_modes() {
        let mut ime = make_test_ime();
        let mut tap = ShiftTapDetector::default();

        // 1. Our own injected events pass through
        assert_eq!(
            handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b'A' as u32, true, true, false, false, false, false),
            HookAction::pass()
        );

        // 2. Ctrl+C passes through
        assert_eq!(
            handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b'C' as u32, true, false, true, false, false, false),
            HookAction::pass()
        );

        // 3. Pure Shift tap MUST return PassThrough (never swallow Shift UP!) and toggle 中文 <-> 英文
        let sd = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_LSHIFT, true, false, false, false, false, true);
        assert_eq!(sd, HookAction::pass());
        let su = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_LSHIFT, false, false, false, false, false, false);
        assert_eq!(su, HookAction::PassThrough { commit: None, refresh_ui: true });
        assert!(ime.ascii_mode);

        // Shift+A does NOT toggle
        handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_LSHIFT, true, false, false, false, false, true);
        handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b'A' as u32, true, false, false, false, false, true);
        let su2 = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_LSHIFT, false, false, false, false, false, false);
        assert_eq!(su2, HookAction::pass());
        assert!(ime.ascii_mode);

        // Pure Shift tap back to 中文
        handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_RSHIFT, true, false, false, false, false, true);
        let su3 = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_RSHIFT, false, false, false, false, false, false);
        assert_eq!(su3, HookAction::PassThrough { commit: None, refresh_ui: true });
        assert!(!ime.ascii_mode);

        // 4. Ctrl+Space toggles back and forth when allowed, ignored when ToggleKey::Shift
        let cs_ignored = handle_key_event(&mut ime, &mut tap, ToggleKey::Shift, VK_SPACE, true, false, true, false, false, false);
        assert_eq!(cs_ignored, HookAction::pass());
        assert!(!ime.ascii_mode);

        let cs1 = handle_key_event(&mut ime, &mut tap, ToggleKey::CtrlSpace, VK_SPACE, true, false, true, false, false, false);
        assert_eq!(cs1, HookAction::Consumed { commit: None, refresh_ui: true });
        assert!(ime.ascii_mode);

        // Pure Shift does NOT toggle when ToggleKey::CtrlSpace
        handle_key_event(&mut ime, &mut tap, ToggleKey::CtrlSpace, VK_LSHIFT, true, false, false, false, false, true);
        handle_key_event(&mut ime, &mut tap, ToggleKey::CtrlSpace, VK_LSHIFT, false, false, false, false, false, false);
        assert!(ime.ascii_mode);

        let cs2 = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_SPACE, true, false, true, false, false, false);
        assert_eq!(cs2, HookAction::Consumed { commit: None, refresh_ui: true });
        assert!(!ime.ascii_mode);

        // 5. Typing "jbtmtmqihfhc" + comma -> commits "今天天氣很好，"
        for &b in b"JBTMTMQIHFHC" {
            let a = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b as u32, true, false, false, false, false, false);
            assert!(matches!(a, HookAction::Consumed { commit: None, refresh_ui: true }));
        }
        let comma = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_OEM_COMMA, true, false, false, false, false, false);
        assert_eq!(
            comma,
            HookAction::Consumed {
                commit: Some("今天天氣很好，".to_string()),
                refresh_ui: true,
            }
        );

        // 6. Typing "github" + Enter -> commits raw ASCII "github"
        for &b in b"GITHUB" {
            handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b as u32, true, false, false, false, false, false);
        }
        let enter = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_RETURN, true, false, false, false, false, false);
        assert_eq!(
            enter,
            HookAction::Consumed {
                commit: Some("github".to_string()),
                refresh_ui: true,
            }
        );

        // 7. Up/Down arrows pass through when NOT composing, paginate when composing!
        assert_eq!(
            handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_DOWN, true, false, false, false, false, false),
            HookAction::pass()
        );
        handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b'Y' as u32, true, false, false, false, false, false);
        handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b'K' as u32, true, false, false, false, false, false);
        assert_eq!(ime.get_context().page, 0);
        let dn = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_DOWN, true, false, false, false, false, false);
        assert_eq!(dn, HookAction::Consumed { commit: None, refresh_ui: true });
        assert_eq!(ime.get_context().page, 1);
        let up = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_UP, true, false, false, false, false, false);
        assert_eq!(up, HookAction::Consumed { commit: None, refresh_ui: true });
        assert_eq!(ime.get_context().page, 0);
    }

    #[test]
    fn test_taiwan_preferences_no_homophone_regression() {
        let mut ime = make_test_ime();
        let mut tap = ShiftTapDetector::default();

        let type_and_commit = |ime: &mut ImeSession, tap: &mut ShiftTapDetector, keys: &str| -> String {
            for b in keys.bytes() {
                handle_key_event(ime, tap, ToggleKey::Both, b as u32, true, false, false, false, false, false);
            }
            match handle_key_event(ime, tap, ToggleKey::Both, VK_SPACE, true, false, false, false, false, false) {
                HookAction::Consumed { commit: Some(s), .. } => s,
                other => panic!("Unexpected action for {keys}: {other:?}"),
            }
        };

        assert_eq!(type_and_commit(&mut ime, &mut tap, "EI"), "欸");
        let _ = ime.reset_context();
        assert_eq!(type_and_commit(&mut ime, &mut tap, "TDWJ"), "台灣");
        let _ = ime.reset_context();
        assert_eq!(type_and_commit(&mut ime, &mut tap, "TDHC"), "太好");
        let _ = ime.reset_context();
        assert_eq!(type_and_commit(&mut ime, &mut tap, "IULI"), "處理");
        let _ = ime.reset_context();
        assert_eq!(type_and_commit(&mut ime, &mut tap, "VELI"), "這裡");
    }

    #[test]
    fn test_zhuyin_quanpin_and_mixed_english_hook_dispatch() {
        let mut ime = make_test_ime();
        let mut tap = ShiftTapDetector::default();

        // 1. Zhuyin digits + Down arrow candidate selection + Shift+, -> '，'
        ime.set_scheme(InputScheme::Zhuyin);
        for (vk, shift) in [
            (b'S' as u32, false),
            (b'U' as u32, false),
            (b'3' as u32, false),
            (b'C' as u32, false),
            (b'L' as u32, false),
            (b'3' as u32, false),
        ] {
            let a = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, vk, true, false, false, false, false, shift);
            assert!(matches!(a, HookAction::Consumed { commit: None, refresh_ui: true }));
        }
        assert!(ime.is_composing());
        assert!(!ime.selecting_candidates);
        let dn = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_DOWN, true, false, false, false, false, false);
        assert_eq!(dn, HookAction::Consumed { commit: None, refresh_ui: true });
        assert!(ime.selecting_candidates);
        let pick1 = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b'1' as u32, true, false, false, false, false, false);
        assert_eq!(
            pick1,
            HookAction::Consumed {
                commit: Some("你好".to_string()),
                refresh_ui: true,
            }
        );

        let zh_comma = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_OEM_COMMA, true, false, false, false, false, true);
        assert_eq!(
            zh_comma,
            HookAction::Consumed {
                commit: Some("，".to_string()),
                refresh_ui: true,
            }
        );

        // 2. Quanpin + apostrophe separator (`xi'an` -> 西安) + Mixed-English (`rust` + Space -> ` Rust`)
        let _ = ime.reset_context();
        ime.set_scheme(InputScheme::Quanpin);
        for vk in [b'X' as u32, b'I' as u32, VK_OEM_7, b'A' as u32, b'N' as u32] {
            let a = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, vk, true, false, false, false, false, false);
            assert!(matches!(a, HookAction::Consumed { commit: None, refresh_ui: true }));
        }
        let sp = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_SPACE, true, false, false, false, false, false);
        assert_eq!(
            sp,
            HookAction::Consumed {
                commit: Some("西安".to_string()),
                refresh_ui: true,
            }
        );

        for &b in b"RUST" {
            handle_key_event(&mut ime, &mut tap, ToggleKey::Both, b as u32, true, false, false, false, false, false);
        }
        let sp_en = handle_key_event(&mut ime, &mut tap, ToggleKey::Both, VK_SPACE, true, false, false, false, false, false);
        assert_eq!(
            sp_en,
            HookAction::Consumed {
                commit: Some(" Rust".to_string()),
                refresh_ui: true,
            }
        );
    }
}
