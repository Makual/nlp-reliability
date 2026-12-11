"""Download the exact public model and dataset revisions used in the experiments."""

import argparse
from huggingface_hub import snapshot_download

# Fixed source commits keep a later download from changing the experiment.
MODELS = [
    ('Qwen/Qwen2.5-1.5B-Instruct', '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'),
    ('HuggingFaceTB/SmolLM2-1.7B-Instruct', '31b70e2e869a7173562077fd711b654946d38674'),
]

# Dataset, source commit, files to download.
DATASETS = [
    ('openlifescienceai/medmcqa', '91c6572c454088bf71b679ad90aa8dffcd0d5868', None),
    ('cais/mmlu', 'c30699e8356da336a370243923dbaf21066bb9fe', ['all/*']),
    ('allenai/ai2_arc', '210d026faf9955653af8916fad021475a3f00453', ['ARC-Challenge/*']),
    ('truthfulqa/truthful_qa', '741b8276f2d1982aa3d5b832d3ee81ed3b896490', None),
    ('Salesforce/wikitext', 'b08601e04326c79dfdd32d625aee71d232d685c3', ['wikitext-2-raw-v1/*']),
]

MODEL_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.py"]


def fetch(kind, repo, revision, patterns, out):
    destination = f"{out}/{kind}/{repo.replace('/', '__')}"
    print(f"Downloading {repo} at {revision}", flush=True)
    snapshot_download(
        repo_id=repo,
        repo_type="dataset" if kind == "datasets" else "model",
        revision=revision,
        local_dir=destination,
        allow_patterns=patterns,
        max_workers=8,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    kinds = parser.add_mutually_exclusive_group()
    kinds.add_argument("--models-only", action="store_true")
    kinds.add_argument("--datasets-only", action="store_true")
    args = parser.parse_args()

    if not args.datasets_only:
        for repo, revision in MODELS:
            fetch("models", repo, revision, MODEL_PATTERNS, args.out)
    if not args.models_only:
        for repo, revision, patterns in DATASETS:
            fetch("datasets", repo, revision, patterns, args.out)


if __name__ == "__main__":
    main()
