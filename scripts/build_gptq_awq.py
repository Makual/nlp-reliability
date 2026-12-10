"""One-time construction of the calibration-based 4-bit checkpoints.

    python scripts/build_gptq_awq.py --staging ~/nlp_reliability \
        --model models/Qwen__Qwen2.5-1.5B-Instruct --method gptq

bnb (NF4 / FP4 / int8) quantizes at load time using no data at all. GPTQ and AWQ
instead fit the quantization to a calibration corpus, which is the point of the
"quantization method" factor:

    bnb       zero-shot rounding, no data
    GPTQ      minimises layer-wise output error using second-order information
    AWQ       rescales channels by activation magnitude before rounding

Both calibration-based methods come from llmcompressor, so they share one
implementation, one checkpoint format (compressed-tensors) and one quantization
scheme. Using llmcompressor for GPTQ and autoawq for AWQ would confound the
method comparison with two unrelated codebases and two group sizes.

The calibration corpus is WikiText, deliberately unrelated to any evaluation set:
calibrating on MMLU or MedMCQA would leak the test distribution into the weights.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_calibration_texts  # noqa: E402


def build(method: str, model_path: str, out_dir: str, texts: list[str], scheme: str, seqlen: int):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from llmcompressor import oneshot
    except ImportError:  # older layout
        from llmcompressor.transformers import oneshot

    if method == "gptq":
        from llmcompressor.modifiers.quantization import GPTQModifier as Modifier
    else:
        from llmcompressor.modifiers.awq import AWQModifier as Modifier

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype="bfloat16", device_map="auto"
    )
    ds = Dataset.from_dict({"text": texts})

    recipe = Modifier(
        targets="Linear",
        scheme=scheme,              # W4A16: 4-bit weights, 16-bit activations
        ignore=["lm_head"],         # never quantize the output head
    )
    oneshot(
        model=model,
        tokenizer=tok,
        dataset=ds,
        recipe=recipe,
        max_seq_length=seqlen,
        num_calibration_samples=len(texts),
        output_dir=out_dir,
    )
    return {"method": method, "scheme": scheme, "n_calib": len(texts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True, choices=["gptq", "awq"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-calib", type=int, default=256)
    ap.add_argument(
        "--scheme",
        default="W4A16",
        help="compressed-tensors scheme. W4A16 is 4-bit weights with group size 128; "
             "bnb NF4 uses blocks of 64, so quote that as a caveat on the comparison",
    )
    ap.add_argument("--seqlen", type=int, default=512)
    args = ap.parse_args()

    staging = os.path.expanduser(args.staging)
    model_path = os.path.join(staging, args.model)
    out_dir = args.out or os.path.join(
        staging, f"{args.model}__{args.method}4"
    )

    texts = load_calibration_texts(staging, n=args.n_calib)
    print(f"calibration texts: {len(texts)}, mean chars {sum(map(len, texts)) / len(texts):.0f}")

    t0 = time.time()
    meta = build(args.method, model_path, out_dir, texts, args.scheme, args.seqlen)
    meta["seconds"] = round(time.time() - t0, 1)
    meta["source_model"] = args.model
    meta["calibration_corpus"] = "wikitext-2-raw-v1 train (never an eval set)"
    meta["library"] = "llmcompressor"

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "quantization_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"=== {args.method} checkpoint at {out_dir} in {meta['seconds']}s")


if __name__ == "__main__":
    main()
