#!/usr/bin/env bash
# Create the Python environment used by the experiments on a Linux CUDA host.
set -euo pipefail
cd "$(dirname "$0")/.."

python3.12 -m venv "$HOME/venv_nlp"
"$HOME/venv_nlp/bin/python" -m pip install -r requirements.txt

"$HOME/venv_nlp/bin/python" - <<'CHECK'
import torch, transformers, peft, bitsandbytes
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.awq import AWQModifier
print("torch", torch.__version__, "transformers", transformers.__version__)
print("peft", peft.__version__, "bnb", bitsandbytes.__version__)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
print("GPTQ and AWQ imports ready; validate actual quantization separately")
CHECK
