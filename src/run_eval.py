"""Evaluate one YAML configuration and save metrics plus per-question probabilities."""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import yaml

from . import data as D
from . import metrics as M
from . import scorer as S
from .mcqa import inject_typos, permute_options
from .modeling import CellConfig, env_versions, load_model_and_tokenizer, set_determinism

DEFAULT_SUITES = ["medmcqa_val", "mmlu", "arc_challenge", "truthfulqa_mc1"]


def load_cell(path: str, staging: str) -> CellConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)
    # Model and adapter paths in configs are relative to the staging root, so the
    # same config file works on any host.
    raw["model_path"] = os.path.join(staging, raw["model_path"])
    if raw.get("adapter_path"):
        raw["adapter_path"] = os.path.join(staging, raw["adapter_path"])
    return CellConfig(**raw)


def eval_suite(
    model,
    tok,
    suite: str,
    staging: str,
    n: int | None,
    seed: int,
    batch_size: int,
    n_boot: int,
) -> dict:
    items, mode = D.load_suite(suite, staging, n=n, seed=seed)
    t0 = time.time()
    scored = S.score(model, tok, items, mode=mode, batch_size=batch_size)
    elapsed = time.time() - t0

    report = M.reliability_report(
        scored["probs"], scored["labels"], with_ci=True, n_boot=n_boot, seed=seed
    )
    out = {
        "suite": suite,
        "scoring_mode": mode,
        "n_items": len(items),
        "seconds": round(elapsed, 1),
        "items_per_second": round(len(items) / max(elapsed, 1e-9), 2),
        "metrics": report,
    }
    # Raw predictions: needed for paired tests between cells and for the
    # qualitative error analysis, and small enough to keep in git.
    out["raw"] = {
        "qids": scored["qids"],
        "labels": scored["labels"],
        "probs": scored["probs"],
        "subjects": scored["subjects"],
    }
    if "letter_mass" in scored:
        out["letter_mass_mean"] = float(np.mean(scored["letter_mass"]))
    if "probs_sum_logprob" in scored:
        alt = M.reliability_report(
            scored["probs_sum_logprob"], scored["labels"], with_ci=False
        )
        out["metrics_sum_logprob"] = alt
    return out


def eval_invariance(
    model, tok, staging: str, n: int, seed: int, batch_size: int
) -> dict:
    """Optional appendix axis: does a meaning-preserving edit change the answer?"""
    items, _ = D.load_suite("arc_challenge", staging, n=n, seed=seed)
    base = S.score_letters(model, tok, items, batch_size=batch_size, show_progress=False)
    base_pred = M.predictions(base["probs"])

    variants = {
        "option_shift": [permute_options(it, 1) for it in items],
        "typos": [inject_typos(it, 0.05, seed) for it in items],
        "numbered_labels": items,  # same items, different label style
        "alt_template": items,
    }
    out = {"n_items": len(items), "base_accuracy": float(M.correctness(base["probs"], base["labels"]).mean())}
    for name, vit in variants.items():
        kw = {}
        if name == "numbered_labels":
            kw["option_style"] = "numbers"
        if name == "alt_template":
            kw["template"] = "alt"
        sc = S.score_letters(model, tok, vit, batch_size=batch_size, show_progress=False, **kw)
        pred = M.predictions(sc["probs"])
        if name == "option_shift":
            # Options moved, so compare the *identity of the chosen option text*,
            # not the raw index: a shifted index can still be the same answer.
            gold_shift = sc["labels"]
            same_choice = (pred - gold_shift) % len(items[0].options) == (
                base_pred - base["labels"]
            ) % len(items[0].options)
            flip = float(1.0 - same_choice.mean())
        else:
            flip = M.flip_rate(base_pred, pred)
        out[name] = {
            "flip_rate": flip,
            "accuracy": float(M.correctness(sc["probs"], sc["labels"]).mean()),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--staging", required=True, help="root holding models/ and datasets/")
    ap.add_argument("--out", default=None)
    ap.add_argument("--suites", nargs="*", default=DEFAULT_SUITES)
    ap.add_argument("--n", type=int, default=None, help="override items per suite")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--invariance", action="store_true", help="run the appendix axis")
    ap.add_argument("--invariance-n", type=int, default=250)
    args = ap.parse_args()

    staging = os.path.expanduser(args.staging)
    set_determinism(args.seed)
    cfg = load_cell(args.cell, staging)
    print(f"=== cell {cfg.name}: quant={cfg.quant} dtype={cfg.dtype} adapter={cfg.adapter_path}")

    model, tok, info = load_model_and_tokenizer(cfg)
    print(f"loaded in {info['load_seconds']}s on {info['gpu']}, "
          f"footprint={info['footprint_bytes']}")

    results = {
        "cell": cfg.as_dict(),
        "load_info": info,
        "env": env_versions(),
        "args": vars(args),
        "suites": {},
    }

    t0 = time.time()
    for suite in args.suites:
        print(f"--- {suite}")
        results["suites"][suite] = eval_suite(
            model, tok, suite, staging, args.n, args.seed, args.batch_size, args.n_boot
        )
        m = results["suites"][suite]["metrics"]
        print(
            f"    acc={m['accuracy']:.4f} ece={m['ece']:.4f} "
            f"auroc={m['auroc_conf']:.4f} eaurc={m['eaurc']:.4f} "
            f"conf_err={m['conf_err@0.8']:.4f} posA={m['position_bias_A']:.3f}"
        )

    if args.invariance:
        print("--- invariance")
        results["invariance"] = eval_invariance(
            model, tok, staging, args.invariance_n, args.seed, args.batch_size
        )
        for k, v in results["invariance"].items():
            if isinstance(v, dict):
                print(f"    {k}: flip={v['flip_rate']:.4f} acc={v['accuracy']:.4f}")

    results["total_seconds"] = round(time.time() - t0, 1)

    out = args.out or f"results/{cfg.name}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=1, default=lambda value: value.tolist())
    os.replace(tmp, out)
    print(f"=== wrote {out} in {results['total_seconds']}s")


if __name__ == "__main__":
    main()
