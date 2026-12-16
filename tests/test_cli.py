"""Smoke tests for Rimex CLI evaluation and INT8 dynamic quantization."""

import json
from pathlib import Path

import torch

from rimex.cli import _quantize_dynamic_int8, evaluate_benchmark, load_model_and_assets
from rimex.decoder import BeamSearchDecoder
from rimex.lexicon import build_xiaohe_char_index
from rimex.model import RimexConfig, RimexLM
from rimex.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, CharTokenizer


def test_cli_eval_and_int8_smoke(tmp_path: Path) -> None:
    chars = list("沒有哦喔會補齊")
    itos = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + chars
    tok = CharTokenizer(itos)
    tok.save(tmp_path / "vocab.json")

    char_idx = build_xiaohe_char_index(chars)
    xindex = {code: [tok.stoi[c] for c in cs] for code, cs in char_idx.items()}
    (tmp_path / "xiaohe_index.json").write_text(json.dumps(xindex, ensure_ascii=False), encoding="utf-8")

    cfg = RimexConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32, dropout=0.0)
    model = RimexLM(cfg)
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt_path)

    loaded, loaded_tok, loaded_idx = load_model_and_assets(ckpt_path, tmp_path, torch.device("cpu"))
    int8_model = _quantize_dynamic_int8(loaded)

    entries = [
        {
            "id": 0,
            "context": "",
            "target": "沒有哦會補齊",
            "xiaohe": "mwyzoohvbuqi",
            "syllables": ["mw", "yz", "oo", "hv", "bu", "qi"],
            "source": "curated_tw",
        }
    ]
    dec_fp32 = BeamSearchDecoder(loaded, loaded_tok, loaded_idx, device="cpu")
    m_fp32, preds = evaluate_benchmark(dec_fp32, entries, beam_size=4, warmup_n=1)
    assert m_fp32["total_sentences"] == 1
    assert len(preds) == 1

    dec_int8 = BeamSearchDecoder(int8_model, loaded_tok, loaded_idx, device="cpu")
    m_int8, _ = evaluate_benchmark(dec_int8, entries, beam_size=4, warmup_n=1)
    assert m_int8["total_sentences"] == 1
