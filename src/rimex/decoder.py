"""Syllable-lattice constrained beam search decoder and 128-256 rolling context session."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from rimex.memory import FastMemory
from rimex.model import KVCache, RimexLM
from rimex.shuangpin import get_adjacent_key_variants, segment_xiaohe
from rimex.tokenizer import CharTokenizer


@dataclass
class Candidate:
    text: str
    score: float
    token_ids: list[int]


class BeamSearchDecoder:
    """Constrained beam search over Xiaohe syllable lattice using RimexLM."""

    def __init__(
        self,
        model: RimexLM,
        tokenizer: CharTokenizer,
        xiaohe_index: dict[str, list[int]],
        char_preferences: Optional[dict[str, float]] = None,
        memory: Optional[FastMemory] = None,
        xiaohe_priors: Optional[dict[str, dict[str, float] | dict[int, float]]] = None,
        prior_weight: float = 0.35,
        essay_phrases: Optional[dict[str, float]] = None,
        lexicon_weight: float = 0.6,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.xiaohe_index = xiaohe_index
        self.memory = memory
        self.prior_weight = float(prior_weight)
        self.xiaohe_priors: dict[str, dict[int, float]] = (
            {
                code: {int(k): float(v) for k, v in mp.items()}
                for code, mp in xiaohe_priors.items()
            }
            if xiaohe_priors
            else {}
        )
        self.essay_phrases: dict[str, float] = essay_phrases if essay_phrases else {}
        self.lexicon_weight = float(lexicon_weight)
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.pref_biases: dict[int, float] = {}
        if char_preferences:
            for ch, bias in char_preferences.items():
                self.set_preference(ch, bias)

    def set_preference(self, ch: str, bias: float) -> None:
        tid = self.tokenizer.stoi.get(ch)
        if tid is not None and tid != self.tokenizer.unk_id:
            if bias == 0.0:
                self.pref_biases.pop(tid, None)
            else:
                self.pref_biases[tid] = float(bias)

    def clear_preferences(self) -> None:
        self.pref_biases.clear()

    def _get_syllable_candidates(self, syllable: str, typo_tolerance: bool) -> list[tuple[int, float]]:
        """Return ``(token_id, additive_bias)`` candidates for a 2-letter Xiaohe code."""
        exact_ids = self.xiaohe_index.get(syllable, ())
        best_penalty: dict[int, tuple[float, str]] = {}

        for tid in exact_ids:
            best_penalty[tid] = (0.0, syllable)

        if typo_tolerance or not exact_ids:
            for var_code, typo_penalty in get_adjacent_key_variants(syllable):
                for tid in self.xiaohe_index.get(var_code, ()):
                    if tid not in best_penalty or typo_penalty > best_penalty[tid][0]:
                        best_penalty[tid] = (typo_penalty, var_code)

        use_priors = bool(self.xiaohe_priors) and self.prior_weight != 0.0
        out: list[tuple[int, float]] = []
        for tid, (penalty, src_code) in best_penalty.items():
            bias = penalty + self.pref_biases.get(tid, 0.0)
            if use_priors:
                bias += self.prior_weight * self.xiaohe_priors.get(src_code, {}).get(tid, 0.0)
            out.append((tid, bias))
        return out

    def _compute_lexicon_bonus(
        self,
        beam_texts: list[str],
        cand_chars: list[str],
    ) -> Optional[torch.Tensor]:
        """Compute [B, M] phrase cohesion bonus using longest matching suffix (len 4, 3, 2)."""
        if not self.essay_phrases or self.lexicon_weight == 0.0:
            return None

        phrases = self.essay_phrases
        lw = self.lexicon_weight
        bsz = len(beam_texts)
        num_cands = len(cand_chars)
        bonus = torch.zeros((bsz, num_cands), dtype=torch.float32)
        any_hit = False

        for b_idx, cur_text in enumerate(beam_texts):
            t_len = len(cur_text)
            if t_len == 0:
                continue
            s3 = cur_text[-3:] if t_len >= 3 else None
            s2 = cur_text[-2:] if t_len >= 2 else None
            s1 = cur_text[-1:]
            for c_idx, ch in enumerate(cand_chars):
                if s3 is not None:
                    w = phrases.get(s3 + ch)
                    if w is not None:
                        bonus[b_idx, c_idx] = lw * w * 1.30
                        any_hit = True
                        continue
                if s2 is not None:
                    w = phrases.get(s2 + ch)
                    if w is not None:
                        bonus[b_idx, c_idx] = lw * w * 1.15
                        any_hit = True
                        continue
                w = phrases.get(s1 + ch)
                if w is not None:
                    bonus[b_idx, c_idx] = lw * w
                    any_hit = True

        return bonus.to(self.device) if any_hit else None

    @torch.inference_mode()
    def _score_phrase_from_kv(
        self,
        token_ids: list[int],
        init_logits: torch.Tensor,
        init_kv: KVCache,
    ) -> float:
        """Compute exact LM log-prob (+ preferences) for ``token_ids`` from prefilled KV."""
        score = float(F.log_softmax(init_logits[0].float(), dim=-1)[token_ids[0]].item())
        score += self.pref_biases.get(token_ids[0], 0.0)
        if len(token_ids) == 1:
            return score

        inp = torch.tensor([token_ids[:-1]], device=self.device, dtype=torch.long)
        logits, _ = self.model(inp, kv_cache=init_kv, use_cache=False)
        log_probs = F.log_softmax(logits[0].float(), dim=-1)
        for idx, tid in enumerate(token_ids[1:]):
            score += float(log_probs[idx, tid].item()) + self.pref_biases.get(tid, 0.0)
        return score

    @torch.inference_mode()
    def decode_from_kv(
        self,
        syllables: list[str],
        init_logits: torch.Tensor,
        init_kv: KVCache,
        beam_size: int = 8,
        top_k: int = 5,
        typo_tolerance: bool = False,
    ) -> list[Candidate]:
        """Decode ``syllables`` starting from a prefilled 1-batch ``(init_logits, init_kv)``."""
        if not syllables:
            return []

        first_cands = self._get_syllable_candidates(syllables[0], typo_tolerance=typo_tolerance)
        if not first_cands:
            return []

        log_probs_0 = F.log_softmax(init_logits[0].float(), dim=-1)
        cand_ids_0 = torch.tensor([c[0] for c in first_cands], device=self.device, dtype=torch.long)
        cand_bias_0 = torch.tensor([c[1] for c in first_cands], device=self.device, dtype=torch.float32)
        scores_0 = log_probs_0[cand_ids_0] + cand_bias_0

        k0 = min(beam_size, len(first_cands))
        top_scores_0, top_idx_0 = torch.topk(scores_0, k=k0)

        beam_scores = top_scores_0.tolist()
        selected_ids = cand_ids_0[top_idx_0]
        itos = self.tokenizer.itos
        beam_tokens: list[list[int]] = [[tid] for tid in selected_ids.tolist()]
        beam_texts: list[str] = [itos[tid] for tid in selected_ids.tolist()]

        if len(syllables) > 1:
            # Replicate initial KV cache for the active beams and step once.
            batched_kv: KVCache = [
                (
                    k.expand(k0, -1, -1, -1).contiguous(),
                    v.expand(k0, -1, -1, -1).contiguous(),
                )
                for k, v in init_kv
            ]
            logits, kv_cache = self.model(selected_ids.unsqueeze(1), kv_cache=batched_kv, use_cache=True)

            for step_idx in range(1, len(syllables)):
                cands = self._get_syllable_candidates(syllables[step_idx], typo_tolerance=typo_tolerance)
                if not cands:
                    return []

                log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1)  # [B, V]
                cand_id_list = [c[0] for c in cands]
                cand_ids = torch.tensor(cand_id_list, device=self.device, dtype=torch.long)
                cand_bias = torch.tensor([c[1] for c in cands], device=self.device, dtype=torch.float32)

                prev_scores = torch.tensor(beam_scores, device=self.device, dtype=torch.float32).unsqueeze(1)
                step_matrix = prev_scores + log_probs[:, cand_ids] + cand_bias.unsqueeze(0)

                lex_bonus = self._compute_lexicon_bonus(
                    beam_texts, [itos[tid] for tid in cand_id_list]
                )
                if lex_bonus is not None:
                    step_matrix = step_matrix + lex_bonus

                total_scores = step_matrix.reshape(-1)

                num_cands = len(cands)
                k_next = min(beam_size, total_scores.numel())
                top_scores, top_flat_idx = torch.topk(total_scores, k=k_next)

                beam_indices = top_flat_idx // num_cands
                cand_indices = top_flat_idx % num_cands

                selected_ids = cand_ids[cand_indices]
                beam_scores = top_scores.tolist()
                sel_list = selected_ids.tolist()
                b_idx_list = beam_indices.tolist()
                beam_tokens = [
                    beam_tokens[b_idx] + [tid]
                    for b_idx, tid in zip(b_idx_list, sel_list)
                ]
                beam_texts = [
                    beam_texts[b_idx] + itos[tid]
                    for b_idx, tid in zip(b_idx_list, sel_list)
                ]

                if step_idx == len(syllables) - 1:
                    break

                assert kv_cache is not None
                kv_cache = [
                    (k.index_select(0, beam_indices), v.index_select(0, beam_indices))
                    for k, v in kv_cache
                ]
                logits, kv_cache = self.model(selected_ids.unsqueeze(1), kv_cache=kv_cache, use_cache=True)

        candidates = [
            Candidate(
                text=txt,
                score=float(sc),
                token_ids=toks,
            )
            for txt, toks, sc in zip(beam_texts, beam_tokens, beam_scores)
        ]

        if self.memory is not None:
            mem_hits = self.memory.lookup("".join(syllables))
            if mem_hits:
                cand_map: dict[str, Candidate] = {c.text: c for c in candidates}
                past_len = init_kv[0][0].shape[2]
                for phrase, boost in mem_hits:
                    if phrase in cand_map:
                        cand_map[phrase].score += boost
                    else:
                        toks = self.tokenizer.encode(phrase, add_bos=False, add_eos=False)
                        if (
                            toks
                            and all(t != self.tokenizer.unk_id for t in toks)
                            and (past_len + len(toks) <= self.model.cfg.max_seq_len)
                        ):
                            lm_sc = self._score_phrase_from_kv(toks, init_logits, init_kv)
                            cand_map[phrase] = Candidate(
                                text=phrase, score=lm_sc + boost, token_ids=toks
                            )
                        else:
                            base = candidates[0].score if candidates else -15.0
                            cand_map[phrase] = Candidate(
                                text=phrase, score=base + boost, token_ids=toks
                            )
                candidates = sorted(cand_map.values(), key=lambda c: -c.score)

        return candidates[:top_k]

    @torch.inference_mode()
    def decode(
        self,
        keys: str,
        context_text: str = "",
        beam_size: int = 8,
        top_k: int = 5,
        typo_tolerance: bool = False,
    ) -> list[Candidate]:
        """Decode a continuous Xiaohe keystream given optional ``context_text``."""
        syllables = segment_xiaohe(keys, strict=False)
        if not syllables:
            return []

        max_ctx = self.model.cfg.max_seq_len - 1 - len(syllables)
        if max_ctx < 0:
            raise ValueError(
                f"Input syllables ({len(syllables)}) exceed max_seq_len ({self.model.cfg.max_seq_len - 1})"
            )

        ctx_ids = self.tokenizer.encode(context_text, add_bos=False, add_eos=False) if context_text else []
        if len(ctx_ids) > max_ctx:
            ctx_ids = ctx_ids[-max_ctx:] if max_ctx > 0 else []

        prefix = torch.tensor([[self.tokenizer.bos_id] + ctx_ids], device=self.device, dtype=torch.long)
        logits, kv_cache = self.model(prefix, use_cache=True)
        assert kv_cache is not None
        return self.decode_from_kv(
            syllables=syllables,
            init_logits=logits[:, -1, :],
            init_kv=kv_cache,
            beam_size=beam_size,
            top_k=top_k,
            typo_tolerance=typo_tolerance,
        )


class RollingContextSession:
    """Interactive IME session maintaining 128-256 tokens of live KV-cached context."""

    def __init__(
        self,
        decoder: BeamSearchDecoder,
        window_keep: int = 128,
        max_len: Optional[int] = None,
    ) -> None:
        self.decoder = decoder
        self.max_len = max_len if max_len is not None else decoder.model.cfg.max_seq_len
        if not (0 < window_keep < self.max_len):
            raise ValueError(f"window_keep ({window_keep}) must be in (0, {self.max_len})")
        self.window_keep = window_keep
        self._token_ids: list[int] = []
        self._kv_cache: KVCache = []
        self._last_logits: torch.Tensor = torch.empty(0)
        self._reset_prefill([])

    @property
    def context_len(self) -> int:
        return len(self._token_ids)

    @property
    def context_text(self) -> str:
        return self.decoder.tokenizer.decode(self._token_ids, skip_special=True)

    @torch.inference_mode()
    def _reset_prefill(self, content_tokens: list[int]) -> None:
        max_content = self.max_len - 1
        trimmed = list(content_tokens[-max_content:]) if max_content > 0 else []
        self._token_ids = trimmed
        prefix = torch.tensor(
            [[self.decoder.tokenizer.bos_id] + self._token_ids],
            device=self.decoder.device,
            dtype=torch.long,
        )
        logits, kv_cache = self.decoder.model(prefix, use_cache=True)
        assert kv_cache is not None
        self._kv_cache = kv_cache
        self._last_logits = logits[:, -1, :]

    def clear(self) -> None:
        """Reset session context to empty."""
        self._reset_prefill([])

    def decode(
        self,
        keys: str,
        beam_size: int = 8,
        top_k: int = 5,
        typo_tolerance: bool = False,
    ) -> list[Candidate]:
        """Decode Xiaohe ``keys`` using the live rolling KV-cached context."""
        syllables = segment_xiaohe(keys, strict=False)
        if not syllables:
            return []
        if len(syllables) > self.max_len - 1:
            raise ValueError(
                f"Input syllables ({len(syllables)}) exceed session capacity ({self.max_len - 1})"
            )

        # Slide half-window if current context + incoming syllables would exceed max_len.
        if 1 + len(self._token_ids) + len(syllables) > self.max_len:
            keep = min(self.window_keep, max(0, self.max_len - 1 - len(syllables)))
            self._reset_prefill(self._token_ids[-keep:] if keep > 0 else [])

        return self.decoder.decode_from_kv(
            syllables=syllables,
            init_logits=self._last_logits,
            init_kv=self._kv_cache,
            beam_size=beam_size,
            top_k=top_k,
            typo_tolerance=typo_tolerance,
        )

    @torch.inference_mode()
    def commit(self, text: str) -> None:
        """Append committed text incrementally into the KV cache, sliding at max_len."""
        new_ids = self.decoder.tokenizer.encode(text, add_bos=False, add_eos=False)
        if not new_ids:
            return

        if 1 + len(self._token_ids) + len(new_ids) >= self.max_len:
            combined = (self._token_ids + new_ids)[-self.window_keep :]
            self._reset_prefill(combined)
            return

        inp = torch.tensor([new_ids], device=self.decoder.device, dtype=torch.long)
        logits, kv_cache = self.decoder.model(inp, kv_cache=self._kv_cache, use_cache=True)
        assert kv_cache is not None
        self._kv_cache = kv_cache
        self._last_logits = logits[:, -1, :]
        self._token_ids.extend(new_ids)
