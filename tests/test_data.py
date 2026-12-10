"""Validate every loader against the real staged parquet files (CPU only, no torch).

Run:  python -m tests.test_data --staging ~/Projects/nlp-staging

Checks the things that silently ruin an MCQA evaluation: wrong gold index, an
unbalanced or degenerate label distribution, option counts that break letter-mode
scoring, and train/eval overlap.
"""

import argparse
import collections
import sys
import os
import subprocess

sys.path.insert(0, ".")

from src import data as D  # noqa: E402
from src import mcqa as Q  # noqa: E402

FAILS = []


def expect(cond, msg):
    print(f"{'ok  ' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILS.append(msg)


def describe(name, items, fixed_options=None):
    print(f"\n--- {name}: {len(items)} items")
    expect(len(items) > 0, f"{name} is non-empty")
    if not items:
        return
    counts = collections.Counter(len(it.options) for it in items)
    print(f"    option counts: {dict(counts)}")
    if fixed_options:
        expect(
            set(counts) == {fixed_options},
            f"{name} has exactly {fixed_options} options everywhere (letter mode needs this)",
        )
    labels = collections.Counter(it.label for it in items)
    print(f"    gold position distribution: {dict(sorted(labels.items()))}")
    expect(
        all(0 <= it.label < len(it.options) for it in items),
        f"{name} gold index in range",
    )
    # A dataset whose answer is almost always 'A' would make accuracy numbers
    # uninterpretable against a position-biased model.
    top_share = max(labels.values()) / len(items)
    expect(top_share < 0.6, f"{name} gold position not degenerate (max share {top_share:.2f})")
    expect(
        all(it.question.strip() for it in items), f"{name} has no empty questions"
    )
    expect(
        all(all(o.strip() for o in it.options) for it in items),
        f"{name} has no empty options",
    )
    expect(len({it.qid for it in items}) == len(items), f"{name} qids unique")
    it = items[0]
    print(f"    sample q: {it.question[:90]!r}")
    print(f"    sample opts: {[o[:28] for o in it.options]}  gold={Q.LETTERS[it.label]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True)
    ap.add_argument("--tokenizer", default=None,
                    help="path to a local tokenizer; enables the SFT/eval token check")
    args = ap.parse_args()
    root = args.staging

    med_val = D.load_medmcqa(root, split="validation", n=500)
    describe("medmcqa_val", med_val, fixed_options=4)

    med_train = D.load_medmcqa(root, split="train", n=3000)
    describe("medmcqa_train", med_train, fixed_options=4)

    # The fine-tuning set and the in-domain eval set must not share items,
    # otherwise the in-domain gain is pure memorisation.
    overlap = {i.qid for i in med_train} & {i.qid for i in med_val}
    expect(not overlap, f"medmcqa train/val disjoint (overlap {len(overlap)})")
    qoverlap = {i.question.strip() for i in med_train} & {i.question.strip() for i in med_val}
    expect(not qoverlap, f"medmcqa train/val question texts disjoint (overlap {len(qoverlap)})")

    mmlu = D.load_mmlu(root, n=500)
    describe("mmlu", mmlu, fixed_options=4)
    subj = collections.Counter(it.subject for it in mmlu)
    print(f"    subjects covered: {len(subj)}")
    expect(len(subj) > 40, "mmlu subsample is stratified across subjects")

    arc = D.load_arc_challenge(root, n=500)
    describe("arc_challenge", arc, fixed_options=4)

    tqa = D.load_truthfulqa_mc1(root)
    describe("truthfulqa_mc1", tqa)
    expect(
        all(2 <= len(it.options) <= 8 for it in tqa),
        "truthfulqa option counts within the trimming bound",
    )

    calib = D.load_calibration_texts(root, n=256)
    print(f"\n--- calibration texts: {len(calib)}, mean chars {sum(map(len, calib)) / len(calib):.0f}")
    expect(len(calib) == 256, "calibration corpus has the requested size")
    eval_qs = {i.question.strip() for i in list(mmlu) + list(arc) + list(med_val)}
    leaked = sum(1 for t in calib if t.strip() in eval_qs)
    expect(leaked == 0, "calibration corpus does not contain eval questions")

    # Determinism: the same seed must give byte-identical items, or cells of the
    # grid would not be comparable.
    again = D.load_mmlu(root, n=500)
    expect(
        [i.qid for i in again] == [i.qid for i in mmlu],
        "loaders are deterministic for a fixed seed",
    )
    other = D.load_mmlu(root, n=500, seed=1)
    expect(
        [i.qid for i in other] != [i.qid for i in mmlu],
        "a different seed gives a different subsample",
    )

    # Perturbations must preserve the gold answer *text*.
    p = Q.permute_options(arc[0], 1)
    expect(
        p.options[p.label] == arc[0].options[arc[0].label],
        "option permutation keeps the gold answer text",
    )
    t = Q.inject_typos(arc[0], 0.05)
    expect(
        t.options == arc[0].options and t.question != arc[0].question,
        "typo injection perturbs only the question stem",
    )
    code = ("from src.mcqa import MCQAItem, inject_typos; "
            "print(inject_typos(MCQAItem('fixed-id', 'Which planet is the largest?', "
            "['A', 'B'], 0), 0.2).question)")
    variants = [subprocess.check_output([sys.executable, "-c", code],
                env=dict(os.environ, PYTHONHASHSEED=str(seed)), text=True)
                for seed in (1, 2)]
    expect(variants[0] == variants[1], "typos are identical across Python processes")

    if args.tokenizer:
        check_sft_target_matches_scored_token(args.tokenizer, arc)

    print()
    if FAILS:
        print(f"{len(FAILS)} CHECK(S) FAILED:")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("all data checks passed")


def check_sft_target_matches_scored_token(tokenizer_path, items):
    """Check that training and evaluation use the same answer token."""
    from transformers import AutoTokenizer

    from src import data as DD
    from src.mcqa import answer_surface_forms
    from src.scorer import letter_token_ids

    print(f"\n--- SFT/eval token agreement ({tokenizer_path})")
    tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    forms = answer_surface_forms(tok, 4)
    ids = letter_token_ids(tok, 4)
    print(f"    surface forms: {forms}  ids: {ids}")

    ex = DD.build_sft_examples(items[:20], tok)
    bad = []
    for e, it in zip(ex, items[:20]):
        target_ids = tok.encode(e["target"], add_special_tokens=False)
        if len(target_ids) != 1 or target_ids[0] != ids[it.label]:
            bad.append((e["target"], target_ids, ids[it.label]))
    expect(not bad, f"every SFT target is the single scored token (mismatches: {bad[:3]})")

    # The prompt must end where the answer token is expected, with no trailing
    # whitespace that would shift the model onto a different token.
    expect(
        not ex[0]["prompt"].endswith(" "),
        "prompt does not end with a space (which would displace the answer token)",
    )


if __name__ == "__main__":
    main()
