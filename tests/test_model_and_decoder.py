"""Unit tests for RimexLM KV-cache equivalence, BeamSearchDecoder, and RollingContextSession."""

from pathlib import Path

import torch

from rimex.decoder import BeamSearchDecoder, RollingContextSession
from rimex.lexicon import build_xiaohe_char_index
from rimex.model import RimexConfig, RimexLM
from rimex.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, CharTokenizer


def test_rimex_17m_param_count() -> None:
    cfg = RimexConfig(vocab_size=7178)
    model = RimexLM(cfg)
    n_params = model.num_parameters(unique_only=True)
    assert 16_800_000 <= n_params <= 17_100_000


def test_kv_cache_numerical_equivalence() -> None:
    torch.manual_seed(0)
    cfg = RimexConfig(vocab_size=128, d_model=64, n_layers=3, n_heads=4, ffn_dim=128, max_seq_len=32, dropout=0.0)
    model = RimexLM(cfg)
    model.eval()

    seq = torch.randint(0, cfg.vocab_size, (2, 15))
    with torch.inference_mode():
        full_logits, _ = model(seq, use_cache=False)

        # Step-by-step 1-token KV-cached forward
        step_logits = []
        kv = None
        for t in range(seq.shape[1]):
            logits_t, kv = model(seq[:, t : t + 1], kv_cache=kv, use_cache=True)
            step_logits.append(logits_t)
        cat_logits = torch.cat(step_logits, dim=1)

        max_diff_step = (full_logits - cat_logits).abs().max().item()
        assert max_diff_step < 1e-4, f"Step-by-step KV diff too large: {max_diff_step}"

        # Chunked prefix (9 tokens) + multi-token suffix (6 tokens) KV-cached forward
        p_logits, p_kv = model(seq[:, :9], use_cache=True)
        s_logits, _ = model(seq[:, 9:], kv_cache=p_kv, use_cache=True)
        chunked_logits = torch.cat([p_logits, s_logits], dim=1)
        max_diff_chunk = (full_logits - chunked_logits).abs().max().item()
        assert max_diff_chunk < 1e-4, f"Chunked KV diff too large: {max_diff_chunk}"


def test_gqa_param_count_kv_cache_and_backward_compat() -> None:
    # 8.34M GQA student configuration
    student_cfg = RimexConfig(
        vocab_size=7996,
        d_model=256,
        n_layers=8,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=768,
        max_seq_len=256,
        dropout=0.0,
    )
    student = RimexLM(student_cfg)
    assert student.num_parameters(unique_only=True) == 8_342_784

    # GQA KV-cache equivalence & KV-head count check
    torch.manual_seed(1)
    gqa_cfg = RimexConfig(
        vocab_size=128,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        max_seq_len=32,
        dropout=0.0,
    )
    gqa = RimexLM(gqa_cfg)
    gqa.eval()
    seq = torch.randint(0, gqa_cfg.vocab_size, (2, 12))
    with torch.inference_mode():
        full_logits, _ = gqa(seq, use_cache=False)
        step_logits = []
        kv = None
        for t in range(seq.shape[1]):
            lt, kv = gqa(seq[:, t : t + 1], kv_cache=kv, use_cache=True)
            step_logits.append(lt)
        assert kv is not None and kv[0][0].shape[1] == 2
        assert (full_logits - torch.cat(step_logits, dim=1)).abs().max().item() < 1e-4

    # Legacy config dict without n_kv_heads
    legacy_cfg = RimexConfig.from_dict({"vocab_size": 7996, "d_model": 512, "n_layers": 8, "n_heads": 8, "ffn_dim": 1152})
    assert legacy_cfg.n_kv_heads == 8

    v2_ckpt = Path("checkpoints/rimex_26m_v2_best.pt")
    if v2_ckpt.exists():
        ckpt = torch.load(v2_ckpt, map_location="cpu", weights_only=True)
        cfg = RimexConfig.from_dict(ckpt["config"])
        m = RimexLM(cfg)
        m.load_state_dict(ckpt["model_state_dict"])
        assert cfg.n_kv_heads == cfg.n_heads == 8


def _build_toy_decoder(char_preferences=None, max_seq_len: int = 32):
    chars = list("沒有哦喔會補齊飛非")
    itos = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + chars
    tok = CharTokenizer(itos)
    char_idx = build_xiaohe_char_index(chars)
    xindex = {code: [tok.stoi[c] for c in cs] for code, cs in char_idx.items()}
    cfg = RimexConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_dim=128,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    torch.manual_seed(42)
    model = RimexLM(cfg)
    decoder = BeamSearchDecoder(model, tok, xindex, char_preferences=char_preferences, device="cpu")
    return decoder, tok


def test_beam_search_preferences_and_typo_tolerance() -> None:
    decoder_oh, _ = _build_decoder_and_prefs({"哦": 8.0})
    cands_oh = decoder_oh.decode("mwyzoohvbuqi", beam_size=4, top_k=3)
    assert cands_oh[0].text == "沒有哦會補齊"

    decoder_wo, _ = _build_decoder_and_prefs({"喔": 8.0})
    cands_wo = decoder_wo.decode("mwyzoohvbuqi", beam_size=4, top_k=3)
    assert cands_wo[0].text == "沒有喔會補齊"

    # Typo tolerance: 'fq' is invalid, adjacent key 'fw' (fei -> 飛/非) is recovered.
    cands_typo = decoder_oh.decode("fq", beam_size=4, top_k=2, typo_tolerance=True)
    assert len(cands_typo) >= 1
    assert cands_typo[0].text in {"飛", "非"}


def _build_decoder_and_prefs(prefs):
    return _build_toy_decoder(char_preferences=prefs)


def test_rolling_context_session_sliding_window() -> None:
    decoder, _ = _build_toy_decoder(char_preferences={"哦": 5.0}, max_seq_len=16)
    session = RollingContextSession(decoder, window_keep=8, max_len=16)

    assert session.context_len == 0
    # Commit 6 chars -> 6 <= 14
    session.commit("沒有哦會補齊")
    assert session.context_len == 6
    assert session.context_text == "沒有哦會補齊"

    # Decoding matches stateless decoder with identical context_text
    sess_cands = session.decode("mwyz", beam_size=4, top_k=2)
    stateless_cands = decoder.decode("mwyz", context_text=session.context_text, beam_size=4, top_k=2)
    assert sess_cands[0].text == stateless_cands[0].text
    assert abs(sess_cands[0].score - stateless_cands[0].score) < 1e-4

    # Commit 10 more chars -> total 16 >= max_len (16), triggers half-window slide to window_keep=8
    session.commit("沒有哦會補齊飛飛沒有")
    assert session.context_len == 8
    assert session.context_text == "哦會補齊飛飛沒有"

    # Decoding still works cleanly after slide
    after_cands = session.decode("mwyzoo", beam_size=4, top_k=2)
    assert len(after_cands) == 2
    assert after_cands[0].text == "沒有哦"

    session.clear()
    assert session.context_len == 0
    assert session.context_text == ""
