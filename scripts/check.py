"""Quick checks for metrics, saved results and optional local datasets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import metrics as M
from scripts.analyze import align, adaptation_interaction


def check_metrics():
    perfect = np.eye(4)
    labels = np.arange(4)
    correct = M.correctness(perfect, labels)
    conf = M.confidence(perfect)
    assert M.ece(conf, correct) == 0
    assert M.brier(perfect, labels) == 0
    assert M.nll(perfect, labels) == 0
    assert M.ece(conf, ~correct) == 1
    assert M.eaurc(conf, correct) == 0
    mixed = np.array([False, False, True, True])
    assert M.auroc_conf_correct(np.array([.1, .2, .8, .9]), mixed) == 1
    assert M.auroc_conf_correct(np.ones(4), mixed) == .5
    interval = M.paired_bootstrap_delta(lambda i: conf[i].mean(),
                                      lambda i: conf[i].mean(), 4, n_boot=50)
    assert interval.value == interval.lo == interval.hi == 0

    a = {"qids": ["x", "y"], "labels": [0, 1], "probs": [[.9, .1], [.2, .8]]}
    b = {"qids": ["y", "x"], "labels": [1, 0], "probs": [[.3, .7], [.8, .2]]}
    _, probabilities, aligned_labels = align(a, b)
    np.testing.assert_allclose(probabilities, [[.8, .2], [.3, .7]])
    np.testing.assert_array_equal(aligned_labels, [0, 1])
    for invalid in [dict(a, qids=["x", "z"]), dict(a, labels=[1, 0])]:
        try:
            align(a, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Incompatible evaluation items must be rejected")
    probs = lambda c: np.tile([c, 1-c], (20, 1))
    metric = lambda p, y: M.ece(M.confidence(p), M.correctness(p, y))
    effect = adaptation_interaction(probs(.8), probs(.9), probs(.6), probs(.8),
                                    np.zeros(20, dtype=int), metric, n_boot=30)
    assert np.isclose(effect.value, -.1)
    print("Metrics and paired comparisons: OK")


def check_results():
    results = [json.loads(p.read_text()) for p in sorted((ROOT / "results").glob("*.json"))]
    assert len(results) == len(list((ROOT / "configs/cells").glob("*.yaml"))) == 22
    expected = {"medmcqa_val": 500, "mmlu": 500, "arc_challenge": 500, "truthfulqa_mc1": 817}
    reference = results[0]["suites"]
    for result in results:
        for name, count in expected.items():
            suite = result["suites"][name]
            raw = suite["raw"]
            assert suite["n_items"] == len(raw["qids"]) == count
            assert len(set(raw["qids"])) == count
            assert raw["qids"] == reference[name]["raw"]["qids"]
            assert raw["labels"] == reference[name]["raw"]["labels"]
            probs = np.asarray(raw["probs"])
            assert np.isfinite(probs).all() and (probs >= 0).all()
            np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
            metrics = M.reliability_report(probs, np.asarray(raw["labels"]), with_ci=False)
            for key in ["accuracy", "ece", "brier", "nll", "auroc_conf", "eaurc"]:
                np.testing.assert_allclose(metrics[key], suite["metrics"][key], rtol=0, atol=1e-12)
    print("All 22 result files: consistent IDs, probabilities and metrics")


def check_data(staging):
    from src import data as D

    normalize = lambda s: " ".join(s.casefold().split())
    evaluation = {name: D.load_suite(name, staging)[0] for name in D.EVAL_SUITES}
    reference = json.loads((ROOT / "results/A16.json").read_text())["suites"]
    for name, items in evaluation.items():
        assert [item.qid for item in items] == reference[name]["raw"]["qids"]
        assert [item.label for item in items] == reference[name]["raw"]["labels"]
    for seed in [0, 1]:
        train = D.load_medmcqa(staging, split="train", n=3000, seed=seed)
        training_questions = {normalize(item.question) for item in train}
        for name, items in evaluation.items():
            overlap = training_questions & {normalize(item.question) for item in items}
            assert not overlap, f"Train/evaluation overlap: seed={seed}, suite={name}"
    calibration = D.load_calibration_texts(staging, n=256)
    assert len(calibration) == 256
    evaluation_questions = {normalize(item.question) for items in evaluation.values() for item in items}
    assert not ({normalize(text) for text in calibration} & evaluation_questions)
    print("Dataset IDs and train/evaluation splits: OK for seeds 0 and 1")


def check_tokenizer(tokenizer_path):
    from transformers import AutoTokenizer
    from src.data import build_sft_examples
    from src.mcqa import MCQAItem
    from src.scorer import continuation_ids, letter_token_ids

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    items = [MCQAItem(str(i), "Which option is correct?", ["one", "two", "three", "four"], i)
             for i in range(4)]
    token_ids = letter_token_ids(tokenizer, 4)
    for item, example in zip(items, build_sft_examples(items, tokenizer)):
        assert tokenizer.encode(example["target"], add_special_tokens=False) == [token_ids[item.label]]

    # Regression for a newline/space merge at the prompt-answer boundary.
    class BoundaryTokenizer:
        def encode(self, text, add_special_tokens=False):
            return {"prompt\n": [10, 11], " 300": [12, 13], "prompt\n 300": [10, 99, 13]}[text]

    assert continuation_ids(BoundaryTokenizer(), "prompt\n", " 300", 10) == ([10, 11, 12, 13], 2)
    assert continuation_ids(BoundaryTokenizer(), "prompt\n", " 300", 3) == ([11, 12, 13], 2)
    try:
        continuation_ids(BoundaryTokenizer(), "prompt\n", " 300", 2)
    except ValueError:
        pass
    else:
        raise AssertionError("The answer must not be truncated")
    print(f"Training/evaluation tokens and answer boundaries: OK ({tokenizer_path})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging", help="also check locally downloaded datasets")
    parser.add_argument("--tokenizer", action="append", default=[], help="local tokenizer path; repeat for both models")
    args = parser.parse_args()
    check_metrics()
    check_results()
    if args.staging:
        check_data(args.staging)
    for path in args.tokenizer:
        check_tokenizer(path)


if __name__ == "__main__":
    main()
