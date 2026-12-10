"""Load a model with the precision and optional adapter from a YAML config."""

from __future__ import annotations

import dataclasses
import os
import time
from typing import Any, Literal, Optional

import torch

QuantMethod = Literal["none", "bnb_int8", "bnb_nf4", "bnb_fp4", "gptq", "awq"]


@dataclasses.dataclass
class CellConfig:
    """One evaluation configuration."""

    name: str                               # e.g. "A4n", "B16", "C_r64_nf4"
    model_path: str                         # local checkpoint directory
    quant: QuantMethod = "none"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    adapter_path: Optional[str] = None      # LoRA adapter to attach at eval time
    merged: bool = False                    # True if adapter already merged on disk
    double_quant: bool = True               # bnb 4-bit double quantization
    notes: str = ""

    @property
    def serving_bits(self) -> int:
        return {
            "none": 16,
            "bnb_int8": 8,
            "bnb_nf4": 4,
            "bnb_fp4": 4,
            "gptq": 4,
            "awq": 4,
        }[self.quant]

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["serving_bits"] = self.serving_bits
        return d


def torch_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def check_dtype_supported(dtype: str) -> None:
    """Stop if the GPU cannot run the recorded bf16 protocol."""
    if dtype == "bfloat16" and torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "bfloat16 is not supported on this GPU "
                f"({torch.cuda.get_device_name(0)}). Use dtype=float16 for the WHOLE "
                "grid rather than mixing dtypes across cells."
            )


def build_quant_config(cfg: CellConfig):
    """bnb settings; GPTQ/AWQ checkpoints already contain their quantization settings."""
    if cfg.quant in ("none", "gptq", "awq"):
        return None

    from transformers import BitsAndBytesConfig

    if cfg.quant == "bnb_int8":
        return BitsAndBytesConfig(load_in_8bit=True)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4" if cfg.quant == "bnb_nf4" else "fp4",
        bnb_4bit_use_double_quant=cfg.double_quant,
        # Compute dtype is held fixed across all 4-bit cells so that the only
        # difference between NF4 and FP4 is the storage data type.
        bnb_4bit_compute_dtype=torch_dtype(cfg.dtype),
    )


def load_model_and_tokenizer(cfg: CellConfig, device_map: Any = "auto"):
    """Load any grid cell. Returns (model, tokenizer, info)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_dtype_supported(cfg.dtype)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Scoring reads the last position of the sequence, which is only well defined
    # with left padding.
    tok.padding_side = "left"

    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "device_map": device_map,
    }
    qcfg = build_quant_config(cfg)
    kwargs["dtype"] = torch_dtype(cfg.dtype)
    if qcfg is not None:
        kwargs["quantization_config"] = qcfg

    model = AutoModelForCausalLM.from_pretrained(cfg.model_path, **kwargs)

    if cfg.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, cfg.adapter_path, is_trainable=False)
        # Keep quantized-base adapters separate, as in the recorded runs.
        if cfg.quant == "none":
            model = model.merge_and_unload()

    model.eval()
    model.config.use_cache = False  # scoring never generates; saves memory

    info = {
        "load_seconds": round(time.time() - t0, 1),
        "quant": cfg.quant,
        "dtype": cfg.dtype,
        "serving_bits": cfg.serving_bits,
        "adapter": cfg.adapter_path,
        "n_params": sum(p.numel() for p in model.parameters()),
        "footprint_bytes": getattr(model, "get_memory_footprint", lambda: None)(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    return model, tok, info


def set_determinism(seed: int = 0) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def env_versions() -> dict:
    """Save library versions alongside the results."""
    import importlib

    out = {"torch": torch.__version__, "cuda": torch.version.cuda}
    for mod in ("transformers", "peft", "bitsandbytes", "accelerate", "datasets", "numpy"):
        try:
            out[mod] = importlib.import_module(mod).__version__
        except Exception:
            out[mod] = None
    return out
