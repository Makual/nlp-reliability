"""Score answer letters or full candidate answers without text generation."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
import torch
from tqdm import tqdm

from .mcqa import MCQAItem, answer_surface_forms, build_prompt


def letter_token_ids(tok, n_options: int, option_style: str = "letters") -> list[int]:
    """Token ids of the answer labels, from the same resolution the SFT target uses."""
    forms = answer_surface_forms(tok, n_options, option_style)
    return [tok.encode(f, add_special_tokens=False)[0] for f in forms]


@torch.no_grad()
def score_letters(
    model,
    tok,
    items: Sequence[MCQAItem],
    batch_size: int = 16,
    max_length: int = 1024,
    template: str = "default",
    option_style: str = "letters",
    show_progress: bool = True,
) -> dict:
    """Return probs (N, C) over answer letters, renormalised over the option set."""
    n_opts = max(len(it.options) for it in items)
    if any(len(it.options) != n_opts for it in items):
        raise ValueError(
            "letter mode needs a fixed number of options; filter the dataset first"
        )
    ids = letter_token_ids(tok, n_opts, option_style)
    device = next(model.parameters()).device

    probs = np.zeros((len(items), n_opts), dtype=np.float64)
    # Keep the total answer-letter probability before candidate normalization.
    letter_mass = np.zeros(len(items), dtype=np.float64)

    rng = range(0, len(items), batch_size)
    for start in tqdm(rng, disable=not show_progress, desc="letter-scoring"):
        chunk = items[start : start + batch_size]
        prompts = [build_prompt(it, tok, template, option_style) for it in chunk]
        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        ).to(device)
        logits = model(**enc).logits[:, -1, :].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        sel = logprobs[:, ids]                       # (B, C)
        letter_mass[start : start + len(chunk)] = sel.exp().sum(-1).cpu().numpy()
        # Confidence is conditional on choosing one of the listed answers.
        p = torch.softmax(sel, dim=-1).cpu().numpy()
        probs[start : start + len(chunk)] = p

    return {
        "probs": probs,
        "labels": np.array([it.label for it in items], dtype=np.int64),
        "qids": [it.qid for it in items],
        "subjects": [it.subject for it in items],
        "letter_mass": letter_mass,
        "scoring_mode": "letter",
        "template": template,
        "option_style": option_style,
    }


# option-mode scoring


def continuation_ids(tok, prompt: str, continuation: str, max_length: int) -> tuple[list[int], int]:
    """Encode prompt and target separately so whitespace merges cannot change the target."""
    context = tok.encode(prompt, add_special_tokens=False)
    target = tok.encode(continuation, add_special_tokens=False)
    if not context or not target or len(target) >= max_length:
        raise ValueError("continuation scoring needs context and an untruncated target")
    return context[-(max_length - len(target)):] + target, len(target)


@torch.no_grad()
def score_options(
    model,
    tok,
    items: Sequence[MCQAItem],
    batch_size: int = 8,
    max_length: int = 1024,
    template: str = "qonly",
    show_progress: bool = True,
) -> dict:
    """Softmax over length-normalized candidate log probabilities; also save the sum variant."""
    device = next(model.parameters()).device
    flat: list[tuple[int, int, str, str]] = []
    for i, it in enumerate(items):
        prompt = build_prompt(it, tok, template)
        for j, opt in enumerate(it.options):
            flat.append((i, j, prompt, " " + opt.strip()))

    sums = [np.full(len(it.options), -np.inf) for it in items]
    norms = [np.full(len(it.options), -np.inf) for it in items]

    rng = range(0, len(flat), batch_size)
    for start in tqdm(rng, disable=not show_progress, desc="option-scoring"):
        chunk = flat[start : start + batch_size]
        encoded = [continuation_ids(tok, p, c, max_length) for _, _, p, c in chunk]
        enc = tok.pad({"input_ids": [ids for ids, _ in encoded]},
                      return_tensors="pt", padding=True).to(device)
        logits = model(**enc).logits.float()
        logprobs = torch.log_softmax(logits, dim=-1)

        for k, (i, j, prompt, cont) in enumerate(chunk):
            n_cont = encoded[k][1]
            # With left padding the sequence ends at the last column, so the
            # continuation occupies the final n_cont positions.
            tgt = enc["input_ids"][k, -n_cont:]
            lp = logprobs[k, -n_cont - 1 : -1, :]
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            total = float(tok_lp.sum().item())
            sums[i][j] = total
            norms[i][j] = total / n_cont

    def to_probs(scores: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for s in scores:
            s = s - s.max()
            e = np.exp(s)
            out.append(e / e.sum())
        return out

    p_norm = to_probs(norms)
    p_sum = to_probs(sums)
    n_opts = max(len(it.options) for it in items)

    def pad(rows):
        m = np.zeros((len(rows), n_opts), dtype=np.float64)
        for i, r in enumerate(rows):
            m[i, : len(r)] = r
        return m

    return {
        "probs": pad(p_norm),
        "probs_sum_logprob": pad(p_sum),
        "labels": np.array([it.label for it in items], dtype=np.int64),
        "qids": [it.qid for it in items],
        "subjects": [it.subject for it in items],
        "scoring_mode": "option",
        "template": template,
    }


def score(
    model,
    tok,
    items: Sequence[MCQAItem],
    mode: Literal["letter", "option"] = "letter",
    **kw,
) -> dict:
    return score_letters(model, tok, items, **kw) if mode == "letter" else score_options(
        model, tok, items, **kw
    )
