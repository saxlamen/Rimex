"""Unit tests for RMX1 Q8_0/Q4_0 model export and RMXA binary asset bundle."""

import json
from pathlib import Path

import torch

from rimex.export import (
    QUANT_Q4_0_EMB_Q8,
    QUANT_Q8_0,
    dequantize_q4_0,
    dequantize_q8_0,
    export_assets_rmxa,
    export_model_rmx,
    load_assets_rmxa,
    load_rmx_to_torch,
    quantize_q4_0,
    quantize_q8_0,
)
from rimex.model import RimexConfig, RimexLM
from rimex.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, CharTokenizer


def test_q8_and_q4_block_roundtrip() -> None:
    torch.manual_seed(0)
    w = torch.randn(16, 64) * 0.1

    b8 = quantize_q8_0(w)
    assert len(b8) == (16 * 64 // 32) * 34
    w8 = dequantize_q8_0(b8, (16, 64))
    assert (w - w8).abs().max().item() < 0.005

    b4 = quantize_q4_0(w)
    assert len(b4) == (16 * 64 // 32) * 18
    w4 = dequantize_q4_0(b4, (16, 64))
    assert (w - w4).abs().mean().item() < 0.03


def test_rmx1_model_export_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = RimexConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        max_seq_len=32,
        dropout=0.0,
    )
    model = RimexLM(cfg)
    model.eval()
    ckpt_path = tmp_path / "toy.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt_path)

    x = torch.tensor([[1, 5, 10, 15]], dtype=torch.long)
    with torch.inference_mode():
        ref_logits, _ = model(x, use_cache=False)

    q8_path = tmp_path / "toy_q8.rmx"
    info8 = export_model_rmx(ckpt_path, q8_path, QUANT_Q8_0)
    assert info8["quant_type"] == "Q8_0"
    m8, meta8 = load_rmx_to_torch(q8_path)
    assert meta8["config"]["n_kv_heads"] == 2
    with torch.inference_mode():
        logits8, _ = m8(x, use_cache=False)
    assert (ref_logits - logits8).abs().max().item() < 0.05

    q4_path = tmp_path / "toy_q4.rmx"
    info4 = export_model_rmx(ckpt_path, q4_path, QUANT_Q4_0_EMB_Q8)
    assert info4["quant_type"] == "Q4_0_EMB_Q8"
    assert info4["size_bytes"] < info8["size_bytes"]
    m4, _ = load_rmx_to_torch(q4_path)
    with torch.inference_mode():
        logits4, _ = m4(x, use_cache=False)
    # Cosine similarity of output logits remains very high even for Q4_0
    cos = torch.nn.functional.cosine_similarity(
        ref_logits[0, -1], logits4[0, -1], dim=0
    ).item()
    assert cos > 0.95


def test_rmxa_assets_and_rare_hanzi_roundtrip(tmp_path: Path) -> None:
    itos = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + list("企鵝哦補齊動物園雙拼堃喆")
    tok = CharTokenizer(itos)
    tok.save(tmp_path / "vocab.json")

    xindex = {
        "qi": [tok.stoi["企"], tok.stoi["齊"]],
        "ee": [tok.stoi["鵝"], tok.stoi["哦"]],
        "bu": [tok.stoi["補"]],
        "ky": [tok.stoi["堃"]],
        "ve": [tok.stoi["喆"]],
    }
    priors = {
        "ee": {str(tok.stoi["鵝"]): 0.0, str(tok.stoi["哦"]): -5.3},
    }
    essay = {"企鵝": 0.5543, "補齊": 0.5178, "動物園": 0.5747, "雙拼": 0.5003}
    (tmp_path / "xiaohe_index.json").write_text(json.dumps(xindex, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "xiaohe_priors.json").write_text(json.dumps(priors, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "essay_phrases.json").write_text(json.dumps(essay, ensure_ascii=False), encoding="utf-8")

    terra_mock = tmp_path / "terra.yaml"
    terra_mock.write_text(
        "---\nname: terra_pinyin\n...\n"
        "堃\tkun1\n"
        "喆\tzhe2\n"
        "媖\tying1\n"
        "龎\tpang2\n"
        "企\tqi3\n",
        encoding="utf-8",
    )

    out_rmxa = tmp_path / "assets.rmx"
    stats = export_assets_rmxa(tmp_path, out_rmxa, terra_dict_path=terra_mock)
    assert stats["n_phrases"] == 4
    assert stats["n_rare_chars"] == 2  # 媖, 龎 (堃, 喆, 企 are already in vocab)

    assets = load_assets_rmxa(out_rmxa)
    assert assets.vocab_itos == itos
    assert abs(assets.xiaohe_priors["ee"][tok.stoi["哦"]] - (-5.3)) < 1e-4
    assert assets.xiaohe_priors["ee"][tok.stoi["鵝"]] == 0.0

    # Binary search check on Section 3
    assert abs(assets.lookup_phrase_binary("企鵝") - 0.5543) < 1e-4
    assert abs(assets.lookup_phrase_binary("動物園") - 0.78) < 1e-4  # boosted by tw_entities
    assert assets.lookup_phrase_binary("不存在") is None

    # Rare Hanzi fallback coverage
    assert "媖" in assets.rare_hanzi.get("yk", "")
    assert "龎" in assets.rare_hanzi.get("ph", "")
    assert "堃" not in assets.rare_hanzi.get("ky", "")  # already in main vocab
