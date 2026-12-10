"""Download the public models and datasets at the revisions in provenance.json."""

import argparse
import json
from pathlib import Path
import sys
import traceback

from huggingface_hub import snapshot_download

MODEL_PATTERNS = [
    "*.safetensors",
    "*.json",
    "*.txt",
    "*.model",
    "*.py",
]

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",       # primary
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",  # secondary (ungated, different family)
]

# (repo_id, allow_patterns) -- keep each download minimal
DATASETS = [
    ("openlifescienceai/medmcqa", None),            # SFT domain + in-domain test
    ("cais/mmlu", ["all/*"]),                       # OOD calibration
    ("allenai/ai2_arc", ["ARC-Challenge/*"]),       # OOD reasoning
    ("truthfulqa/truthful_qa", None),               # modified MC1
    ("Salesforce/wikitext", ["wikitext-2-raw-v1/*"]),  # GPTQ/AWQ calibration corpus
]


def fetch(kind, repo_id, out_root, allow_patterns, revision=None):
    local_dir = f"{out_root}/{kind}/{repo_id.replace('/', '__')}"
    print(f"\n=== {kind}: {repo_id} -> {local_dir}", flush=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset" if kind == "datasets" else "model",
            local_dir=local_dir,
            allow_patterns=allow_patterns,
            max_workers=8,
            revision=revision,
        )
        print(f"OK   {repo_id}", flush=True)
        return True
    except Exception:
        print(f"FAIL {repo_id}", flush=True)
        traceback.print_exc()
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="staging root")
    ap.add_argument("--models-only", action="store_true")
    ap.add_argument("--datasets-only", action="store_true")
    ap.add_argument("--provenance", default=str(Path(__file__).resolve().parents[1] / "provenance.json"),
                    help="use recorded source commits when this file exists")
    args = ap.parse_args()

    revisions = {}
    if Path(args.provenance).exists():
        manifest = json.loads(Path(args.provenance).read_text())
        for asset, records in manifest["assets"].items():
            commits = {r["commit"] for r in records}
            if len(commits) != 1:
                raise ValueError(f"source revision is not unique: {asset}: {commits}")
            revisions[asset] = next(iter(commits))
        print("Using asset revisions from", args.provenance, flush=True)

    failed = []
    if not args.datasets_only:
        for repo in MODELS:
            if not fetch("models", repo, args.out, MODEL_PATTERNS,
                         revisions.get("models/" + repo.replace("/", "__"))):
                failed.append(repo)
    if not args.models_only:
        for repo, pats in DATASETS:
            if not fetch("datasets", repo, args.out, pats,
                         revisions.get("datasets/" + repo.replace("/", "__"))):
                failed.append(repo)

    print("\n=== SUMMARY ===", flush=True)
    print("failed:", failed if failed else "none", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
