"""Unit tests for prior-fused and Rime essay-lexicon-fused BeamSearchDecoder."""

import json
from pathlib import Path

import torch

from rimex.cli import load_optional_v2_assets
from rimex.decoder import BeamSearchDecoder
from rimex.lexicon import build_xiaohe_char_index
from rimex.model import RimexConfig, RimexLM
from rimex.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, CharTokenizer


def test_xiaohe_priors_and_essay_phrase_fusion(tmp_path: Path) -> None:
    chars = list("企鵝哦不齊補齊動物園")
    itos = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + chars
    tok = CharTokenizer(itos)
    char_idx = build_xiaohe_char_index(chars)
    xindex = {code: [tok.stoi[c] for c in cs] for code, cs in char_idx.items()}

    # Add rare '哦' under 'ee' with strong negative prior, while '鵝' has 0.0
    if tok.stoi["哦"] not in xindex.get("ee", []):
        xindex.setdefault("ee", []).append(tok.stoi["哦"])

    priors = {
        "ee": {
            str(tok.stoi["鵝"]): 0.0,
            str(tok.stoi["哦"]): -5.3,
        }
    }
    essay = {
        "企鵝": 0.6,
        "補齊": 0.6,
        "動物園": 0.7,
    }

    (tmp_path / "xiaohe_priors.json").write_text(json.dumps(priors), encoding="utf-8")
    (tmp_path / "essay_phrases.json").write_text(json.dumps(essay), encoding="utf-8")
    loaded_priors, loaded_essay = load_optional_v2_assets(tmp_path)
    assert loaded_priors == priors
    assert loaded_essay == essay
    assert load_optional_v2_assets(tmp_path / "missing") == (None, None)

    cfg = RimexConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32, dropout=0.0)
    torch.manual_seed(0)
    model = RimexLM(cfg)

    dec_base = BeamSearchDecoder(model, tok, xindex, device="cpu")
    dec_fused = BeamSearchDecoder(
        model,
        tok,
        xindex,
        xiaohe_priors=loaded_priors,
        prior_weight=2.0,
        essay_phrases=loaded_essay,
        lexicon_weight=5.0,
        device="cpu",
    )

    # Prior + lexicon cohesion cleanly elevates '企鵝' above '企哦'
    fused_qe = dec_fused.decode("qiee", beam_size=4, top_k=2)
    assert fused_qe[0].text == "企鵝"

    # Lexicon cohesion elevates '補齊' above '不齊'
    base_bq = dec_base.decode("buqi", beam_size=4, top_k=2)
    fused_bq = dec_fused.decode("buqi", beam_size=4, top_k=2)
    bq_base_score = next(c.score for c in base_bq if c.text == "補齊")
    bq_fused_score = next(c.score for c in fused_bq if c.text == "補齊")
    assert bq_fused_score - bq_base_score > 2.5
    assert fused_bq[0].text == "補齊"
