# Reliability after LoRA and quantization

Solo MLS NLP course project by Maxim Kuznetsov, Project 2.
The [report](report/report.pdf) contains the results and discussion.

I study two questions:

1. How do bit width and quantization method change calibration and error ranking?
2. Can LoRA/QLoRA compensate, and does the adapter rank matter?

The main observation is that answer-letter fine-tuning reduces calibration error
much more clearly than it improves accuracy or error ranking.

## What is in the project

```text
src/data.py          dataset loading and fixed train/evaluation samples
src/mcqa.py          question format and prompts
src/modeling.py      model, quantization and adapter loading
src/train_lora.py    LoRA/QLoRA training
src/scorer.py        answer-letter and candidate-text scoring
src/run_eval.py      evaluation of one configuration
src/metrics.py      calibration and uncertainty metrics
configs/cells/      the 22 configurations used in the report
scripts/            asset download, quantization, run queue and analysis
tests/              metric, data, token-scoring and queue checks
results/            per-question probabilities, labels and metrics
report/             report, figures, tables and the error review
provenance.json     public model/data revisions and source-code hashes
```

There are no Jupyter notebooks. The experiments and analysis run as Python scripts.

## Reproduce the tables and report on CPU

Use Python 3.12. No model weights or datasets are needed for this step.

```bash
python3.12 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r requirements-analysis.txt
python -m tests.test_metrics
python -m tests.test_analysis
python scripts/analyze.py --out report/reproduced-analysis
python scripts/build_report.py --analysis report/reproduced-analysis --out report/reproduced-report.pdf
```

The three main CSV files should match the supplied copies in `report/analysis/`:
`summary.csv`, `paired_comparisons.csv` and `method_adaptation_interaction.csv`.
This has been checked from a clean extracted submission. PDF/figure bytes and
absolute paths in the manifest can differ between systems. `SHA256SUMS` in the
submission ZIP checks the supplied file bytes.

## Reproduce training and evaluation

The runs used Linux, Python 3.12 and an NVIDIA L40. A bf16-capable CUDA GPU is
required. Dependencies are pinned in `requirements.txt`; model/data revisions are
in `provenance.json`. From the project root:

```bash
bash scripts/setup_env.sh
export PY="$HOME/venv_nlp/bin/python"
export STAGING="$HOME/nlp_reliability"
"$PY" scripts/fetch_assets.py --out "$STAGING"
"$PY" -m tests.test_data --staging "$STAGING"
"$PY" -m tests.test_option_boundary
"$PY" -m tests.test_queue
```

To evaluate one baseline directly:

```bash
"$PY" -m src.run_eval --cell configs/cells/A16.yaml --staging "$STAGING" --batch-size 8 --out runs/A16-check.json
```

For all training and evaluation runs, use `bash scripts/queue.sh`. It resumes by
skipping existing result files and adapter completion markers. **For a fresh run,
use a fresh project copy, rename the supplied `results/` directory, and choose a
new staging directory without existing adapters or quantized checkpoints:**

```bash
mv results reference-results
export STAGING="$HOME/nlp_reliability_independent"
"$PY" scripts/fetch_assets.py --out "$STAGING"
mkdir -p runs
bash scripts/queue.sh 2>&1 | tee runs/queue.log
```

The Linux queue uses `flock` and `timeout`. On a shared host it waits for 24 GiB
free GPU memory, utilization at most 20% and 20 GiB free disk. These checks do not
reserve resources. Set `GPU_WAIT=0` only on a dedicated suitable GPU. GPTQ/AWQ
builds have a 20-minute limit; failures are reported, not counted as completed.
Check that the analysis manifest contains all 22 configurations.

## Experiment details

- Models: Qwen2.5-1.5B-Instruct (17 conditions) and SmolLM2-1.7B-Instruct (5).
- Base precisions: bf16, bnb INT8/NF4/FP4 and GPTQ/AWQ W4A16.
- Adaptation: 3,000 MedMCQA train questions, one epoch, ranks 4/16/64,
  alpha = 2 × rank. The loss uses the same answer letter as evaluation.
- Evaluation: MedMCQA validation 500, MMLU test 500, ARC-Challenge test 500,
  modified TruthfulQA MC1 817. All conditions use the same items and seed.
- Quantizer calibration: 256 WikiText-2 train passages, never evaluation data.
- Main reliability metrics: ECE (15 bins) and excess AURC. Accuracy, Brier, NLL
  and confidence AUROC provide additional checks. Paired intervals use 1,000
  item-bootstrap samples.

The grid includes matched NF4/FP4 adaptation, two training samples/seeds, a rank
sweep, a second model family and a bf16-merge-then-NF4 comparison. GPTQ/AWQ adapter
training was not tested. Exact settings are in the configs and training metadata
under `evidence/`.

## Limits and AI assistance

Confidence is normalized over answer candidates. Lower ECE can partly reflect
confidence/format adaptation; no temperature-scaling control was run. TruthfulQA
uses length-normalized option likelihood with at most eight candidates, so it is
modified MC1, not a free-form hallucination measurement. SQuAD abstention and
latency were not evaluated. MMLU includes medical subjects. Quantization methods
also differ in block size, activation casting and optimizer preparation.

Two seeds do not estimate full training variance. Bootstrap intervals concern
fixed runs and are exploratory, without multiple-testing correction. The
40-question error review is an AI-assisted, selected sample requiring author
validation. A second independent retraining of the full grid was not performed.

Claude Code and Codex assisted with design, code, experiments, audits, analysis,
error categorization and writing. The author is responsible for checking the work
and explaining the code and methodological choices. The code was simplified
after the experiments; recorded execution hashes remain in `provenance.json`.
