"""Unit tests for calibrated xiaohe index, FastMemory, and upgraded CLI helpers."""

from pathlib import Path
import time

import torch

from rimex.cli import decode_clauses_with_session, parse_multi_clause_input, parse_select_and_continue
from rimex.decoder import BeamSearchDecoder, RollingContextSession
from rimex.lexicon import build_calibrated_xiaohe_index, build_xiaohe_char_index
from rimex.memory import FastMemory
from rimex.model import RimexConfig, RimexLM
from rimex.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, CharTokenizer


def test_calibrated_index_eliminates_ghost_heteronyms() -> None:
    vocab = "吃飯支持一切拆開阿姨企鵝長大很長沒有哦喔"
    # Simulate modern corpus lines (吃=chi, 支=zhi, 切=qie, 拆=chai, 阿=a, 鵝=e, 長=zhang/chang)
    lines = [
        "我去吃飯",
        "謝謝你的支持",
        "一切都很順利",
        "把禮物拆開看看",
        "阿姨帶我們去看企鵝",
        "孩子長大了",
        "這條路很長",
    ] * 10

    idx = build_calibrated_xiaohe_index(vocab, lines, min_ratio=0.01, min_count=5, max_lines=100)
    assert "吃" not in idx.get("qi", [])
    assert "支" not in idx.get("qi", [])
    assert "切" not in idx.get("qi", [])
    assert "拆" not in idx.get("qu", [])
    assert "阿" not in idx.get("ee", [])

    # Valid modern readings & polyphones remain intact
    assert "吃" in idx["ii"]
    assert "支" in idx["vi"]
    assert "切" in idx["qp"]
    assert "拆" in idx["id"]
    assert "阿" in idx["aa"]
    assert "鵝" in idx["ee"]
    assert "長" in idx["vh"]
    assert "長" in idx["ih"]


def test_fast_memory_crud_decay_and_decoder_boost(tmp_path: Path) -> None:
    mem_path = tmp_path / "user_memory.json"
    mem = FastMemory(path=mem_path, half_life_days=7.0, base_boost=12.0)

    now = 1_700_000_000.0
    mem.record("xnheulpb", "小鶴雙拼", now=now)
    hits_now = mem.lookup("xnheulpb", now=now)
    assert len(hits_now) == 1
    assert hits_now[0][0] == "小鶴雙拼"
    boost_now = hits_now[0][1]

    # Half-life decay check (after 7 days, boost should be ~50%)
    hits_7d = mem.lookup("xnheulpb", now=now + 7 * 86400.0)
    assert abs(hits_7d[0][1] - boost_now * 0.5) < 1e-6

    # Persistence reload check
    reloaded = FastMemory(path=mem_path)
    assert reloaded.list_all()[0]["phrase"] == "小鶴雙拼"

    # Integration with BeamSearchDecoder: xnheulpb -> 小鶴雙拼 ranks #1 immediately
    chars = list("小鶴雙拼和笑合書貧沒有哦會補齊")
    itos = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + chars
    tok = CharTokenizer(itos)
    char_idx = build_xiaohe_char_index(chars)
    xindex = {code: [tok.stoi[c] for c in cs] for code, cs in char_idx.items()}
    cfg = RimexConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32, dropout=0.0)
    torch.manual_seed(0)
    model = RimexLM(cfg)

    live_mem = FastMemory(path=tmp_path / "live_mem.json")
    decoder = BeamSearchDecoder(model, tok, xindex, memory=live_mem, device="cpu")
    live_mem.record("xnheulpb", "小鶴雙拼")
    cands = decoder.decode("xnheulpb", beam_size=4, top_k=5)
    assert cands[0].text == "小鶴雙拼"

    assert live_mem.delete("小鶴雙拼") == 1
    assert live_mem.lookup("xnheulpb") == []


def test_cli_multi_clause_and_select_continue_parsing() -> None:
    assert parse_select_and_continue("1") == (0, "", "")
    assert parse_select_and_continue("2,") == (1, "，", "")
    assert parse_select_and_continue("1 hvbuqi") == (0, "", "hvbuqi")
    assert parse_select_and_continue("1, hvbuqi") == (0, "，", "hvbuqi")
    assert parse_select_and_continue("3，mwyz!") == (2, "，", "mwyz!")
    assert parse_select_and_continue("mwyz") is None

    assert parse_multi_clause_input("mwyzoo, hvbuqi!") == [("mwyzoo", "，"), ("hvbuqi", "！")]
    assert parse_multi_clause_input("mwyzoo hvbuqi") == [("mwyzoo", ""), ("hvbuqi", "")]
    assert parse_multi_clause_input("mwyzoo，hvbuqi") == [("mwyzoo", "，"), ("hvbuqi", "")]

    chars = list("沒有哦喔會補齊")
    itos = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + chars
    tok = CharTokenizer(itos)
    char_idx = build_xiaohe_char_index(chars)
    xindex = {code: [tok.stoi[c] for c in cs] for code, cs in char_idx.items()}
    cfg = RimexConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=32, dropout=0.0)
    model = RimexLM(cfg)
    decoder = BeamSearchDecoder(model, tok, xindex, char_preferences={"喔": 5.0}, device="cpu")
    session = RollingContextSession(decoder, window_keep=16, max_len=32)

    clauses = parse_multi_clause_input("mwyzoo, hvbuqi")
    cands, n_syl, single_keys = decode_clauses_with_session(session, clauses, beam_size=4, top_k=3)
    assert n_syl == 6
    assert single_keys is None
    assert len(cands) >= 1
    assert cands[0].text == "沒有喔，會補齊"
    assert session.context_len == 0  # session not mutated until commit
