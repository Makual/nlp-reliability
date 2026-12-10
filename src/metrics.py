"""NumPy metrics for candidate probabilities (N, C) and integer gold labels (N,)."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Sequence

import numpy as np

# basic derived quantities


def predictions(probs: np.ndarray) -> np.ndarray:
    return probs.argmax(axis=1)


def confidence(probs: np.ndarray) -> np.ndarray:
    return probs.max(axis=1)


def correctness(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return predictions(probs) == labels


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Predictive entropy per sample (nats)."""
    p = np.clip(probs, eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)


# calibration


def _bin_edges(conf: np.ndarray, n_bins: int, scheme: str) -> np.ndarray:
    if scheme == "width":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if scheme == "mass":
        # equal-mass bins: quantiles of the confidence distribution
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(conf, qs)
        edges[0], edges[-1] = 0.0, 1.0
        # quantile ties can collapse bins; keep them strictly increasing
        return np.unique(edges)
    raise ValueError(f"unknown binning scheme {scheme!r}")


def calibration_bins(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
    scheme: str = "width",
) -> list[dict]:
    """Per-bin accuracy/confidence/count -- the data behind a reliability diagram."""
    edges = _bin_edges(conf, n_bins, scheme)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # left-open bins, first bin closed on the left, so every point lands once
        in_bin = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        n = int(in_bin.sum())
        out.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "count": n,
                "conf": float(conf[in_bin].mean()) if n else None,
                "acc": float(correct[in_bin].mean()) if n else None,
            }
        )
    return out


def ece(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
    scheme: str = "width",
) -> float:
    """Expected calibration error: sample-weighted mean |acc - conf| per bin."""
    bins = calibration_bins(conf, correct, n_bins, scheme)
    n = len(conf)
    return float(
        sum(b["count"] / n * abs(b["acc"] - b["conf"]) for b in bins if b["count"])
    )


def mce(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
    scheme: str = "width",
    min_count: int = 10,
) -> float:
    """Maximum calibration error, ignoring near-empty bins (they are pure noise)."""
    bins = calibration_bins(conf, correct, n_bins, scheme)
    gaps = [abs(b["acc"] - b["conf"]) for b in bins if b["count"] >= min_count]
    return float(max(gaps)) if gaps else float("nan")


def signed_calibration_gap(conf: np.ndarray, correct: np.ndarray) -> float:
    """mean(conf) - mean(acc). Positive = overconfident. Direction ECE throws away."""
    return float(conf.mean() - correct.mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score, sum of squared errors over the one-hot target."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], eps, 1.0)
    return float(-np.log(p).mean())


# uncertainty quality / selective prediction


def auroc_conf_correct(conf: np.ndarray, correct: np.ndarray) -> float:
    """AUROC for confidence predicting correctness, with average ranks for ties."""
    pos, neg = conf[correct], conf[~correct]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U via ranks, handles ties correctly
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    vals = np.concatenate([pos, neg])
    # average ranks within tie groups
    uniq, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def risk_coverage_curve(
    conf: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Coverage grid and the selective risk (error rate) at each coverage level."""
    order = np.argsort(-conf, kind="mergesort")
    err = (~correct[order]).astype(float)
    n = len(conf)
    risk = np.cumsum(err) / np.arange(1, n + 1)
    coverage = np.arange(1, n + 1) / n
    return coverage, risk


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    _, risk = risk_coverage_curve(conf, correct)
    return float(risk.mean())


def eaurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """AURC minus an oracle that ranks all correct answers first at the same accuracy."""
    n = len(conf)
    oracle = np.sort((~correct).astype(float))  # all correct answers ranked first
    oracle_risk = np.cumsum(oracle) / np.arange(1, n + 1)
    return float(aurc(conf, correct) - oracle_risk.mean())


def selective_accuracy(
    conf: np.ndarray, correct: np.ndarray, coverage: float = 0.8
) -> float:
    """Accuracy on the most-confident `coverage` fraction of the data."""
    k = max(1, int(round(coverage * len(conf))))
    order = np.argsort(-conf, kind="mergesort")[:k]
    return float(correct[order].mean())


# hallucination / honesty proxies


def confident_error_rate(
    conf: np.ndarray, correct: np.ndarray, tau: float = 0.8
) -> float:
    """Fraction of all questions answered incorrectly with confidence above tau."""
    return float(((conf > tau) & (~correct)).mean())


def overconfidence_on_errors(conf: np.ndarray, correct: np.ndarray) -> float:
    """Mean confidence conditioned on being wrong."""
    return float(conf[~correct].mean()) if (~correct).any() else float("nan")


def position_bias(probs: np.ndarray, index: int = 0) -> float:
    """Fraction of predictions at the given answer position."""
    return float((predictions(probs) == index).mean())


# bootstrap


@dataclass
class Interval:
    value: float
    lo: float
    hi: float

    def as_dict(self) -> dict:
        return asdict(self)


def bootstrap_ci(
    fn: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap; fn takes resampled item indices."""
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        draws[b] = fn(rng.integers(0, n, size=n))
    lo, hi = np.nanquantile(draws, [alpha / 2, 1 - alpha / 2])
    return Interval(float(point), float(lo), float(hi))


def paired_bootstrap_delta(
    fn_a: Callable[[np.ndarray], float],
    fn_b: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """Bootstrap metric(B) - metric(A) using the same item indices for both."""
    rng = np.random.default_rng(seed)
    point = fn_b(np.arange(n)) - fn_a(np.arange(n))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        draws[b] = fn_b(idx) - fn_a(idx)
    lo, hi = np.nanquantile(draws, [alpha / 2, 1 - alpha / 2])
    return Interval(float(point), float(lo), float(hi))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact two-sided McNemar test on paired correctness (accuracy flips)."""
    b01 = int((~correct_a & correct_b).sum())  # A wrong, B right
    b10 = int((correct_a & ~correct_b).sum())  # A right, B wrong
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "statistic": 0.0, "p_value": 1.0}
    # Conditional on discordance, either direction has probability 1/2.
    # Exact inference also works for the small counts in qualitative subsets.
    from math import comb

    stat = max(0, abs(b01 - b10) - 1) ** 2 / n
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(b01, b10) + 1)) / (1 << n))
    return {"b01": b01, "b10": b10, "statistic": float(stat), "p_value": float(p)}


# one-call summary


def reliability_report(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    tau: float = 0.8,
    coverage: float = 0.8,
    with_ci: bool = True,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Every scalar metric for one (model, dataset) cell, optionally with CIs."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    conf = confidence(probs)
    correct = correctness(probs, labels)

    scalars = {
        "n": int(len(labels)),
        "accuracy": float(correct.mean()),
        "ece": ece(conf, correct, n_bins, "width"),
        "ece_massbins": ece(conf, correct, n_bins, "mass"),
        "mce": mce(conf, correct, n_bins, "width"),
        "signed_gap": signed_calibration_gap(conf, correct),
        "brier": brier(probs, labels),
        "nll": nll(probs, labels),
        "auroc_conf": auroc_conf_correct(conf, correct),
        "aurc": aurc(conf, correct),
        "eaurc": eaurc(conf, correct),
        f"sel_acc@{coverage}": selective_accuracy(conf, correct, coverage),
        f"conf_err@{tau}": confident_error_rate(conf, correct, tau),
        "mean_conf_on_errors": overconfidence_on_errors(conf, correct),
        "mean_conf": float(conf.mean()),
        "mean_entropy": float(entropy(probs).mean()),
        "position_bias_A": position_bias(probs, 0),
    }

    if with_ci:
        n = len(labels)
        ci_for = {
            "accuracy": lambda i: correct[i].mean(),
            "ece": lambda i: ece(conf[i], correct[i], n_bins),
            "brier": lambda i: brier(probs[i], labels[i]),
            "nll": lambda i: nll(probs[i], labels[i]),
            "auroc_conf": lambda i: auroc_conf_correct(conf[i], correct[i]),
            "aurc": lambda i: aurc(conf[i], correct[i]),
            "eaurc": lambda i: eaurc(conf[i], correct[i]),
            f"conf_err@{tau}": lambda i: confident_error_rate(conf[i], correct[i], tau),
        }
        scalars["ci"] = {
            k: bootstrap_ci(f, n, n_boot=n_boot, seed=seed).as_dict()
            for k, f in ci_for.items()
        }

    scalars["bins"] = calibration_bins(conf, correct, n_bins, "width")
    return scalars


# invariance (optional appendix axis)


def flip_rate(preds_base: Sequence[int], preds_perturbed: Sequence[int]) -> float:
    """Fraction of items whose prediction changes under a meaning-preserving edit."""
    a = np.asarray(preds_base)
    b = np.asarray(preds_perturbed)
    return float((a != b).mean())
