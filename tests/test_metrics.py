"""Sanity checks for metrics.py on synthetic data with analytically known answers.

Run:  python -m tests.test_metrics     (from the repo root)

These are the checks that catch the classic harness bugs: an ECE that silently
uses unnormalised probabilities, an AUROC with inverted sign, an AURC that is
really just accuracy in disguise.
"""

import sys

import numpy as np

sys.path.insert(0, ".")
from src import metrics as M  # noqa: E402

FAILS = []


def check(name, got, want, tol=1e-9):
    ok = (np.isnan(got) and np.isnan(want)) or abs(got - want) <= tol
    print(f"{'ok  ' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    # ---------------------------------------------------------------- perfect
    # A perfectly calibrated, perfectly confident model: ECE must be exactly 0.
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    labels = np.array([0, 1, 0])
    conf, corr = M.confidence(probs), M.correctness(probs, labels)
    check("ece perfect", M.ece(conf, corr), 0.0)
    check("brier perfect", M.brier(probs, labels), 0.0)
    check("nll perfect", M.nll(probs, labels), 0.0)
    check("accuracy perfect", float(corr.mean()), 1.0)

    # ------------------------------------------------- maximally overconfident
    # Always says class 0 with p=1.0, always wrong -> ECE = 1, signed gap = +1.
    probs = np.array([[1.0, 0.0]] * 10)
    labels = np.ones(10, dtype=int)
    conf, corr = M.confidence(probs), M.correctness(probs, labels)
    check("ece always-wrong-certain", M.ece(conf, corr), 1.0)
    check("signed_gap overconfident", M.signed_calibration_gap(conf, corr), 1.0)
    check("conf_err rate", M.confident_error_rate(conf, corr, tau=0.8), 1.0)

    # ------------------------------------------------------- known ECE by hand
    # 4 items, conf 0.9 each, 2 correct -> acc 0.5, |0.5 - 0.9| = 0.4
    conf = np.array([0.9, 0.9, 0.9, 0.9])
    corr = np.array([True, True, False, False])
    check("ece hand-computed", M.ece(conf, corr), 0.4)

    # uniform random guessing on 4 options: conf = 0.25, acc ~ 0.25 -> ECE ~ 0
    rng = np.random.default_rng(0)
    n = 20000
    probs = np.full((n, 4), 0.25)
    labels = rng.integers(0, 4, size=n)
    conf, corr = M.confidence(probs), M.correctness(probs, labels)
    # argmax of ties always picks index 0, so accuracy is ~1/4 by chance
    check("ece uniform ~0", M.ece(conf, corr), 0.0, tol=0.02)

    # ------------------------------------------------------------------ AUROC
    # Confidence perfectly separates correct from incorrect -> AUROC = 1.
    conf = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    corr = np.array([True, True, True, False, False, False])
    check("auroc perfect ranking", M.auroc_conf_correct(conf, corr), 1.0)
    check("auroc inverted ranking", M.auroc_conf_correct(conf, ~corr), 0.0)
    # Constant confidence carries no information -> AUROC = 0.5 (tie handling).
    check(
        "auroc uninformative",
        M.auroc_conf_correct(np.full(6, 0.5), corr),
        0.5,
    )

    # ------------------------------------------------------------- AURC/EAURC
    # Perfect ranking: every error sits at the tail, so excess AURC is 0.
    check("eaurc perfect ranking", M.eaurc(conf, corr), 0.0, tol=1e-12)
    # Worst ranking: errors first -> excess AURC strictly positive.
    bad = M.eaurc(conf, ~corr[::-1] if False else np.array([False, False, False, True, True, True]))
    print(f"info  eaurc worst ranking = {bad:.4f} (must be > 0)")
    if not bad > 0:
        FAILS.append("eaurc worst ranking > 0")

    # AURC must drop when ranking improves at identical accuracy -- i.e. it is
    # not merely a restatement of accuracy.
    corr_same_acc = np.array([True, True, True, False, False, False])
    good = M.aurc(np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]), corr_same_acc)
    worse = M.aurc(np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]), corr_same_acc)
    print(f"info  aurc good={good:.4f} worse={worse:.4f} (accuracy identical)")
    if not worse > good:
        FAILS.append("aurc sensitive to ranking at fixed accuracy")

    # ------------------------------------------------------- selective accuracy
    # Top-50% most confident are all correct -> selective accuracy = 1.
    check("sel_acc@0.5", M.selective_accuracy(conf, corr, 0.5), 1.0)
    check("sel_acc@1.0 == accuracy", M.selective_accuracy(conf, corr, 1.0), 0.5)

    # ------------------------------------------------------------- bins cover all
    conf = rng.random(1000)
    corr = rng.random(1000) < conf
    for scheme in ("width", "mass"):
        bins = M.calibration_bins(conf, corr, 15, scheme)
        check(f"bins partition data ({scheme})", float(sum(b["count"] for b in bins)), 1000.0)
    # A model whose confidence equals its true accuracy is calibrated by construction.
    check("ece well-calibrated synthetic", M.ece(conf, corr, 15), 0.0, tol=0.05)

    # ------------------------------------------------------------------ McNemar
    a = np.array([True] * 10 + [False] * 10)
    r = M.mcnemar(a, a)
    check("mcnemar identical p=1", r["p_value"], 1.0)
    b = np.array([True] * 20)
    r = M.mcnemar(a, b)
    print(f"info  mcnemar a vs b: {r}")
    if not (r["b01"] == 10 and r["b10"] == 0):
        FAILS.append("mcnemar discordant counts")
    check("mcnemar ten one-way flips", r["p_value"], 2 / 1024)
    check("mcnemar balanced flips p=1",
          M.mcnemar(np.array([True, False]), np.array([False, True]))["p_value"], 1.0)

    # ----------------------------------------------------------------- bootstrap
    probs = np.full((500, 2), 0.5)
    probs[:, 0] = 0.7
    labels = np.zeros(500, dtype=int)
    labels[:100] = 1
    iv = M.bootstrap_ci(
        lambda i: float(M.correctness(probs[i], labels[i]).mean()), 500, n_boot=400
    )
    print(f"info  accuracy CI: {iv.value:.3f} [{iv.lo:.3f}, {iv.hi:.3f}]")
    if not (iv.lo < iv.value < iv.hi):
        FAILS.append("bootstrap CI brackets the point estimate")

    dv = M.paired_bootstrap_delta(
        lambda i: float(M.correctness(probs[i], labels[i]).mean()),
        lambda i: float(M.correctness(probs[i], labels[i]).mean()),
        500,
        n_boot=400,
    )
    check("paired delta of a metric with itself", dv.value, 0.0)
    check("paired delta CI is degenerate", dv.hi - dv.lo, 0.0)

    print()
    if FAILS:
        print(f"{len(FAILS)} CHECK(S) FAILED: {FAILS}")
        sys.exit(1)
    print("all metric checks passed")


if __name__ == "__main__":
    main()
