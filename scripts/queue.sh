#!/usr/bin/env bash
# Run the experiment grid. Existing results and completed adapters are skipped.

set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-$HOME/venv_nlp/bin/python}
STAGING=${STAGING:-$HOME/nlp_reliability}
PRIMARY=models/Qwen__Qwen2.5-1.5B-Instruct
SECONDARY=models/HuggingFaceTB__SmolLM2-1.7B-Instruct
BS=${BS:-8}
GPU_WAIT=${GPU_WAIT:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false

mkdir -p runs results logs "$STAGING/runs"

# Prevent two copies of this queue from training the same cells concurrently.
exec 9>runs/queue.lock
if ! flock -n 9; then
  echo "Another project queue is already running."
  exit 1
fi

run() {  # run <marker-file> <description> <command...>
  local marker="$1"; shift
  local desc="$1"; shift
  if [ -s "$marker" ]; then
    echo "SKIP  $desc  (exists: $marker)"
    return 0
  fi
  echo "=== $(date +%H:%M:%S)  $desc"
  if [ "$GPU_WAIT" = 1 ]; then
    "$PY" scripts/wait_for_gpu.py --gpu "${GPU_INDEX:-0}" \
      --min-free-mib "${MIN_GPU_FREE_MIB:-24576}" \
      --max-util "${MAX_GPU_UTIL:-20}" --disk-path "$STAGING" || return 1
  fi
  local log="logs/${desc// /_}.log"
  if "$@" > "$log" 2>&1; then
    echo "OK    $desc"
  else
    echo "FAIL  $desc  -- see $log"
    tail -15 "$log"
    return 1
  fi
}

train() {  # train <out> <model> <quant> <rank> <seed> [extra args...]
  local out="$1" model="$2" quant="$3" rank="$4" seed="$5"; shift 5
  run "$STAGING/runs/$out/train_meta.json" "train $out" \
    "$PY" -m src.train_lora --staging "$STAGING" --model "$model" \
    --quant "$quant" --rank "$rank" --seed "$seed" --out "$STAGING/runs/$out" "$@"
}

evalcell() {  # evalcell <cell> [extra args...]
  local cell="$1"; shift
  run "results/$cell.json" "eval $cell" \
    "$PY" -m src.run_eval --cell "configs/cells/$cell.yaml" \
    --staging "$STAGING" --batch-size "$BS" "$@"
}

echo "Stage 1: control and bnb quantization"
evalcell A16 --invariance
for c in A8 A4n A4f; do evalcell "$c" --invariance; done

echo "Stage 2: calibration-based methods (20 min build budget each)"
for method in gptq awq; do
  if run "$STAGING/${PRIMARY}__${method}4/quantization_meta.json" "build $method" \
    timeout 1200 "$PY" scripts/build_gptq_awq.py --staging "$STAGING" \
      --model "$PRIMARY" --method "$method"; then
    if [ "$method" = gptq ]; then cell=A4g; else cell=A4w; fi
    if ! evalcell "$cell" --invariance; then
      echo "OPTIONAL METHOD UNAVAILABLE: $method evaluation failed; see logs."
    fi
  else
    echo "OPTIONAL METHOD UNAVAILABLE: $method build failed; see logs."
  fi
done

echo "Stage 3: adaptation training (primary model)"
# Save a merged bf16 model for D4.
train B16_r16_s0 "$PRIMARY" none 16 0 --merge-to "$STAGING/${PRIMARY}__merged_r16"
train B4_r16_s0  "$PRIMARY" bnb_nf4 16 0
train B8_r16_s0  "$PRIMARY" bnb_int8 16 0
train B4f_r16_s0 "$PRIMARY" bnb_fp4 16 0

echo "Stage 4: Spine B + D evals (core of RQ2)"
for c in B16 B4 B8 B4f D4; do evalcell "$c" --invariance; done

echo "Stage 5: rank sweep (Spine C)"
for r in 4 64; do
  train "B16_r${r}_s0" "$PRIMARY" none "$r" 0
  train "B4_r${r}_s0"  "$PRIMARY" bnb_nf4 "$r" 0
done
for c in C16_r4 C4_r4 C16_r64 C4_r64; do evalcell "$c"; done

echo "Stage 6: seed noise on the two headline cells"
train B16_r16_s1 "$PRIMARY" none 16 1
train B4_r16_s1  "$PRIMARY" bnb_nf4 16 1
for c in B16_s1 B4_s1; do evalcell "$c"; done

echo "Stage 7: secondary model (replication subset)"
train S_B16_r16_s0 "$SECONDARY" none 16 0
train S_B4_r16_s0  "$SECONDARY" bnb_nf4 16 0
for c in S_A16 S_A8 S_A4n S_B16 S_B4; do evalcell "$c"; done

echo "Done $(date +%H:%M:%S)"
ls -1 results/*.json | wc -l | xargs echo "result files:"
if [ "${ANALYZE:-1}" = 1 ]; then
  "$PY" scripts/analyze.py
fi
