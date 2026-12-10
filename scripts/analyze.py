"""Build tables, paired comparisons, figures and error-review candidates from results."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import metrics as M


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def align(a, b):
    if len(a["qids"]) != len(set(a["qids"])) or len(b["qids"]) != len(set(b["qids"])):
        raise ValueError("duplicate evaluation IDs")
    if set(a["qids"]) != set(b["qids"]):
        raise ValueError("paired comparison requires identical evaluation items")
    positions = {qid: i for i, qid in enumerate(b["qids"])}
    idx = [positions[qid] for qid in a["qids"]]
    labels = np.asarray(a["labels"])
    if not np.array_equal(labels, np.asarray(b["labels"])[idx]):
        raise ValueError("paired comparison has mismatched gold labels")
    return np.asarray(a["probs"]), np.asarray(b["probs"])[idx], labels


def adaptation_interaction(base_a, adapted_a, base_b, adapted_b, labels, fn, n_boot=1000):
    """(FP4 adapted - FP4 base) - (NF4 adapted - NF4 base), paired by item."""
    return M.paired_bootstrap_delta(
        lambda i: fn(adapted_a[i], labels[i]) - fn(base_a[i], labels[i]),
        lambda i: fn(adapted_b[i], labels[i]) - fn(base_b[i], labels[i]),
        len(labels), n_boot=n_boot,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report/analysis")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--staging", default=None, help="enrich error candidates with question/option text")
    args = ap.parse_args()
    paths = sorted(Path(args.results).glob("*.json"))
    data = {}
    for path in paths:
        obj = json.loads(path.read_text())
        if "cell" in obj and "suites" in obj:
            name = obj["cell"]["name"]
            if name in data:
                raise ValueError(f"duplicate cell {name}")
            data[name] = obj
    if not data:
        raise SystemExit("No experiment results; no figures or conclusions generated.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = {p.stem for p in (Path(__file__).resolve().parents[1] / "configs/cells").glob("*.yaml")}
    manifest = {"available_cells": sorted(data), "missing_cells": sorted(expected - data.keys()),
                "source_files": [str(p.resolve()) for p in paths],
                "evaluation_sizes": {c: {s: v["n_items"] for s, v in d["suites"].items()}
                                     for c, d in data.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    for cell, result in data.items():
        for suite, item in result["suites"].items():
            row = {"cell": cell, "suite": suite, "n": item["n_items"],
                   "bits": result["cell"]["serving_bits"], "scoring": item["scoring_mode"],
                   "model_footprint_bytes": result["load_info"]["footprint_bytes"]}
            for key in ("accuracy", "ece", "ece_massbins", "brier", "nll", "auroc_conf",
                        "aurc", "eaurc", "conf_err@0.8", "mean_conf", "position_bias_A"):
                row[key] = item["metrics"][key]
            rows.append(row)
    write_csv(out / "summary.csv", rows)

    pairs = [("A16", c) for c in ("A8", "A4n", "A4f", "A4g", "A4w", "B16")]
    pairs += [("A8", "B8"), ("A4n", "B4"), ("B16", "B4"), ("B4", "D4"),
              ("A4f", "B4f"), ("B4", "B4f"),
              ("B16", "B16_s1"), ("B4", "B4_s1"), ("S_A16", "S_A8"),
              ("S_A16", "S_A4n"), ("S_A16", "S_B16"), ("S_A4n", "S_B4")]
    pairs += [("B16", f"C16_r{r}") for r in (4, 64)]
    pairs += [("B4", f"C4_r{r}") for r in (4, 64)]
    comparisons, candidates = [], []
    metric_fns = {
        "accuracy": lambda p, y: M.correctness(p, y).mean(),
        "ece": lambda p, y: M.ece(M.confidence(p), M.correctness(p, y)),
        "eaurc": lambda p, y: M.eaurc(M.confidence(p), M.correctness(p, y)),
    }
    for ca, cb in pairs:
        if ca not in data or cb not in data:
            continue
        for suite in sorted(data[ca]["suites"].keys() & data[cb]["suites"].keys()):
            a, b, y = align(data[ca]["suites"][suite]["raw"], data[cb]["suites"][suite]["raw"])
            mcn = M.mcnemar(M.correctness(a, y), M.correctness(b, y))
            for key, fn in metric_fns.items():
                iv = M.paired_bootstrap_delta(lambda i: fn(a[i], y[i]),
                                             lambda i: fn(b[i], y[i]), len(y),
                                             n_boot=args.n_boot)
                comparisons.append({"baseline": ca, "comparison": cb, "suite": suite,
                                    "metric": key, "delta_B_minus_A": iv.value,
                                    "ci_lo": iv.lo, "ci_hi": iv.hi,
                                    "mcnemar_exact_p": mcn["p_value"]})
            if ca == "A16" and cb in ("A8", "A4n", "A4f", "A4g", "A4w"):
                chosen = np.where(M.correctness(a, y) & ~M.correctness(b, y)
                                  & (M.confidence(b) > 0.8))[0]
                for i in chosen:
                    candidates.append({"cell": cb, "suite": suite,
                        "qid": data[ca]["suites"][suite]["raw"]["qids"][i],
                        "gold_index": int(y[i]), "prediction_index": int(b[i].argmax()),
                        "confidence": float(b[i].max()), "review_category": "",
                        "review_notes": ""})
    write_csv(out / "paired_comparisons.csv", comparisons)
    interactions = []
    if {"A4n", "B4", "A4f", "B4f"} <= data.keys():
        for suite in sorted(data["A4n"]["suites"]):
            reference = data["A4n"]["suites"][suite]["raw"]
            base_a, adapted_a, y = align(reference, data["B4"]["suites"][suite]["raw"])
            _, base_b, _ = align(reference, data["A4f"]["suites"][suite]["raw"])
            _, adapted_b, _ = align(reference, data["B4f"]["suites"][suite]["raw"])
            for key, fn in metric_fns.items():
                iv = adaptation_interaction(base_a, adapted_a, base_b, adapted_b, y, fn, args.n_boot)
                interactions.append({"suite":suite, "metric":key,
                    "contrast":"(B4f-A4f)-(B4-A4n)", "value":iv.value,
                    "ci_lo":iv.lo, "ci_hi":iv.hi})
        write_csv(out / "method_adaptation_interaction.csv", interactions)
    candidates.sort(key=lambda x: (-x["confidence"], x["suite"], x["qid"], x["cell"]))
    # Review distinct questions, rather than counting one repeated error in five
    # quantizers as five independent examples. Include each suite when possible.
    selected, seen = [], set()
    for suite in sorted({c["suite"] for c in candidates}):
        for c in [c for c in candidates if c["suite"] == suite][:]:
            key = (c["suite"], c["qid"])
            if key not in seen:
                selected.append(c); seen.add(key)
            if sum(x["suite"] == suite for x in selected) >= 10:
                break
    for c in candidates:
        key = (c["suite"], c["qid"])
        if len(selected) >= 40:
            break
        if key not in seen:
            selected.append(c); seen.add(key)
    if args.staging:
        from src.data import load_suite
        lookup = {}
        for suite in {c["suite"] for c in selected}:
            items, _ = load_suite(suite, args.staging, seed=0)
            lookup[suite] = {it.qid: it for it in items}
        for c in selected:
            it = lookup[c["suite"]][c["qid"]]
            c.update(question=it.question, gold_answer=it.options[c["gold_index"]],
                     quantized_answer=it.options[c["prediction_index"]])
    write_csv(out / "error_review_candidates.csv", selected)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {16: "#257de0", 8: "#f47230", 4: "#00b894"}
    suites = sorted({s for d in data.values() for s in d["suites"]})
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), squeeze=False)
    for ax, suite in zip(axes.flat, suites):
        for cell, d in data.items():
            if cell.startswith("S_"):
                continue
            if suite not in d["suites"]:
                continue
            m = d["suites"][suite]["metrics"]
            adapted = bool(d["cell"].get("adapter_path") or d["cell"].get("merged"))
            ax.scatter(m["accuracy"], m["ece"], color=colors[d["cell"]["serving_bits"]],
                       marker="s" if adapted else "o", s=35)
            if cell in ("A16", "A4n", "B16", "B4"):
                offsets = {"A16":(-18,9), "A4n":(-18,-12), "B16":(4,7),
                           "B4":(4,7), "D4":(-22,7)}
                ax.annotate(cell, (m["accuracy"], m["ece"]), xytext=offsets[cell],
                            textcoords="offset points", fontsize=7, color="#252525")
        n = next(d["suites"][suite]["n_items"] for d in data.values() if suite in d["suites"])
        ax.set(title=f"{suite} (n={n})", xlabel="Accuracy", ylabel="ECE (15 equal-width bins)")
        ax.margins(x=0.25, y=0.2)
        ax.grid(alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(suites):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=c, marker="o", linestyle="", label=f"{b}-bit")
               for b, c in colors.items()]
    handles += [Line2D([], [], color="#444444", marker=m, linestyle="", label=t)
                for m, t in [("o", "Base"), ("s", "Adapted")]]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"accuracy_vs_ece.{suffix}", dpi=180)
    plt.close(fig)
    # Confidence calibration and ranking are distinct: display both directly.
    for name in ("reliability", "risk_coverage"):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), squeeze=False)
        chosen_cells = [c for c in ("A16", "A4n", "B16", "B4") if c in data]
        for ax, suite in zip(axes.flat, suites):
            for cell in chosen_cells:
                raw = data[cell]["suites"][suite]["raw"]
                p, y = np.asarray(raw["probs"]), np.asarray(raw["labels"])
                conf, corr = M.confidence(p), M.correctness(p, y)
                adapted = cell.startswith("B")
                color = colors[data[cell]["cell"]["serving_bits"]]
                if name == "reliability":
                    bins = M.calibration_bins(conf, corr)
                    x = [b["conf"] for b in bins if b["count"] >= 5]
                    z = [b["acc"] for b in bins if b["count"] >= 5]
                else:
                    x, z = M.risk_coverage_curve(conf, corr)
                ax.plot(x, z, color=color, linestyle="--" if adapted else "-",
                        marker=("s" if adapted else "o") if name == "reliability" else None,
                        markersize=3, linewidth=1.2, label=cell)
            if name == "reliability":
                ax.plot([0, 1], [0, 1], color="#aaaaaa", linewidth=0.8)
                ax.set(xlabel="Mean confidence", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1))
            else:
                ax.set(xlabel="Coverage", ylabel="Selective error rate", xlim=(0, 1), ylim=(0, 1))
            ax.set_title(suite)
            ax.grid(alpha=0.15); ax.spines[["top", "right"]].set_visible(False)
        for ax in list(axes.flat)[len(suites):]:
            ax.set_visible(False)
        if chosen_cells:
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        for suffix in ("png", "pdf"):
            fig.savefig(out / f"{name}.{suffix}", dpi=180)
        plt.close(fig)
    print(f"Analyzed {len(data)}/{len(expected)} cells; missing: {manifest['missing_cells']}")
    print(f"Distinct error-review candidates: {len(selected)}; manual review still required.")


if __name__ == "__main__":
    main()
