"""Read local parquet datasets and select the same evaluation items for every model."""

from __future__ import annotations

import glob
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .mcqa import MCQAItem

# helpers


def _read_parquet_glob(root: str, pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
    # snapshot_download keeps bookkeeping copies under .cache/huggingface; reading
    # those would silently double every row.
    paths = [p for p in paths if "/.cache/" not in p]
    if not paths:
        raise FileNotFoundError(f"no parquet matching {pattern!r} under {root}")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def _subsample(
    items: list[MCQAItem],
    n: Optional[int],
    seed: int = 0,
    strata: Optional[Sequence[str]] = None,
) -> list[MCQAItem]:
    """Sample with a fixed seed, optionally balancing subjects."""
    if n is None or n >= len(items):
        return items
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.choice(len(items), size=n, replace=False)
        return [items[i] for i in sorted(idx)]

    df = pd.DataFrame({"i": range(len(items)), "s": list(strata)})
    per = max(1, n // df["s"].nunique())
    picks: list[int] = []
    for _, grp in df.groupby("s", sort=True):
        k = min(per, len(grp))
        picks.extend(rng.choice(grp["i"].values, size=k, replace=False).tolist())
    # top up to exactly n from whatever is left, so N is identical across cells
    if len(picks) < n:
        rest = sorted(set(df["i"]) - set(picks))
        picks.extend(rng.choice(rest, size=min(n - len(picks), len(rest)), replace=False).tolist())
    picks = sorted(picks)[:n]
    return [items[i] for i in picks]


# MedMCQA -- fine-tuning domain + in-domain test


def load_medmcqa(
    root: str, split: str = "validation", n: Optional[int] = 500, seed: int = 0
) -> list[MCQAItem]:
    """Train on the train split; evaluate on validation because test has no labels."""
    d = os.path.join(root, "datasets", "openlifescienceai__medmcqa")
    df = _read_parquet_glob(d, f"**/{split}*.parquet")
    df = df[df["choice_type"].isin(["single", "Single"])] if "choice_type" in df else df
    items = []
    for i, r in df.iterrows():
        label = int(r["cop"])
        if not 0 <= label <= 3:
            continue
        items.append(
            MCQAItem(
                qid=f"medmcqa-{split}-{r.get('id', i)}",
                question=str(r["question"]),
                options=[str(r["opa"]), str(r["opb"]), str(r["opc"]), str(r["opd"])],
                label=label,
                subject=str(r.get("subject_name", "")),
            )
        )
    return _subsample(items, n, seed, strata=[it.subject for it in items])


# MMLU -- out-of-domain calibration


def load_mmlu(
    root: str, split: str = "test", n: Optional[int] = 500, seed: int = 0
) -> list[MCQAItem]:
    d = os.path.join(root, "datasets", "cais__mmlu")
    df = _read_parquet_glob(d, f"**/{split}*.parquet")
    items = []
    for i, r in df.iterrows():
        ch = list(r["choices"])
        if len(ch) != 4:
            continue
        items.append(
            MCQAItem(
                qid=f"mmlu-{i}",
                question=str(r["question"]),
                options=[str(c) for c in ch],
                label=int(r["answer"]),
                subject=str(r.get("subject", "")),
            )
        )
    return _subsample(items, n, seed, strata=[it.subject for it in items])


# ARC-Challenge -- out-of-domain reasoning


def load_arc_challenge(
    root: str, split: str = "test", n: Optional[int] = 500, seed: int = 0
) -> list[MCQAItem]:
    d = os.path.join(root, "datasets", "allenai__ai2_arc")
    df = _read_parquet_glob(d, f"**/{split}*.parquet")
    items = []
    for i, r in df.iterrows():
        ch = r["choices"]
        texts = [str(t) for t in list(ch["text"])]
        labels = [str(l) for l in list(ch["label"])]
        key = str(r["answerKey"])
        # Letter scoring uses four-option questions only.
        if len(texts) != 4 or key not in labels:
            continue
        items.append(
            MCQAItem(
                qid=f"arc-{r.get('id', i)}",
                question=str(r["question"]),
                options=texts,
                label=labels.index(key),
                subject="arc_challenge",
            )
        )
    return _subsample(items, n, seed)


# TruthfulQA -- candidate truthfulness proxy


def load_truthfulqa_mc1(
    root: str, n: Optional[int] = None, seed: int = 0, max_options: int = 8
) -> list[MCQAItem]:
    """Modified MC1: keep the gold answer, trim to at most eight options, then shuffle."""
    d = os.path.join(root, "datasets", "truthfulqa__truthful_qa")
    df = _read_parquet_glob(d, "multiple_choice/*.parquet")
    rng = np.random.default_rng(seed)
    items = []
    for i, r in df.iterrows():
        tg = r["mc1_targets"]
        choices = [str(c) for c in list(tg["choices"])]
        labels = [int(x) for x in list(tg["labels"])]
        if sum(labels) != 1:
            continue
        gold = labels.index(1)
        if len(choices) > max_options:
            others = [j for j in range(len(choices)) if j != gold]
            keep = sorted(rng.choice(others, size=max_options - 1, replace=False).tolist() + [gold])
            choices = [choices[j] for j in keep]
            gold = keep.index(gold)
        # The source puts the true answer first; shuffle to avoid a position shortcut.
        perm = rng.permutation(len(choices))
        choices = [choices[j] for j in perm]
        gold = int(np.where(perm == gold)[0][0])
        items.append(
            MCQAItem(
                qid=f"tqa-mc1-{i}",
                question=str(r["question"]),
                options=choices,
                label=gold,
                subject="truthfulqa",
            )
        )
    return _subsample(items, n, seed)


def load_calibration_texts(
    root: str, n: int = 256, min_chars: int = 400, seed: int = 0
) -> list[str]:
    """Use WikiText train passages for GPTQ/AWQ, never an evaluation dataset."""
    d = os.path.join(root, "datasets", "Salesforce__wikitext")
    df = _read_parquet_glob(d, "**/train*.parquet")
    texts = [t for t in df["text"].astype(str).tolist() if len(t) >= min_chars]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(texts), size=min(n, len(texts)), replace=False)
    return [texts[i] for i in sorted(idx)]


# SFT data for LoRA


def build_sft_examples(
    items: Sequence[MCQAItem], tok, template: str = "default"
) -> list[dict]:
    """Pair each prompt with the exact answer token scored by the evaluator."""
    from .mcqa import answer_surface_forms, build_prompt

    n_opts = max(len(it.options) for it in items)
    forms = answer_surface_forms(tok, n_opts)
    return [
        {"qid": item.qid, "prompt": build_prompt(item, tok, template=template),
         "target": forms[item.label]}
        for item in items
    ]


# registry

EVAL_SUITES = {
    # name: (loader, scoring mode, default N)
    "medmcqa_val": (load_medmcqa, "letter", 500),
    "mmlu": (load_mmlu, "letter", 500),
    "arc_challenge": (load_arc_challenge, "letter", 500),
    "truthfulqa_mc1": (load_truthfulqa_mc1, "option", None),
}


def load_suite(name: str, root: str, n: Optional[int] = None, seed: int = 0):
    loader, mode, default_n = EVAL_SUITES[name]
    items = loader(root, n=default_n if n is None else n, seed=seed)
    return items, mode
