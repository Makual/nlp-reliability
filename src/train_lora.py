"""Train LoRA or QLoRA on 3,000 MedMCQA questions. Loss uses the answer letter only."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import Dataset

from . import data as D
from .modeling import CellConfig, env_versions, load_model_and_tokenizer, set_determinism

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class LetterSFTDataset(Dataset):
    """Prompt + single answer letter, with the prompt masked out of the loss."""

    def __init__(self, examples: list[dict], tok, max_length: int = 768):
        self.ex = examples
        self.tok = tok
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.ex)

    def __getitem__(self, i: int) -> dict:
        e = self.ex[i]
        p_ids = self.tok.encode(e["prompt"], add_special_tokens=False)
        t_ids = self.tok.encode(e["target"], add_special_tokens=False)
        # Truncate the prompt from the left so the answer position always survives.
        keep = self.max_length - len(t_ids)
        if len(p_ids) > keep:
            p_ids = p_ids[-keep:]
        ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        return {"input_ids": ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = n - len(b["input_ids"])
        # Right padding during training; masked positions contribute no loss and
        # no attention, so the padding side does not affect the gradient here.
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True)
    ap.add_argument("--model", required=True, help="path under <staging>")
    ap.add_argument(
        "--quant",
        default="none",
        choices=["none", "bnb_int8", "bnb_nf4", "bnb_fp4"],
        help="base precision during TRAINING (none = bf16 LoRA, bnb_nf4 = QLoRA)",
    )
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None, help="defaults to 2*rank")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge-to", default=None,
                    help="also save a merged bf16 model here (needed for the "
                         "'LoRA then quantize' cell, which cannot merge into 4-bit)")
    args = ap.parse_args()

    staging = os.path.expanduser(args.staging)
    set_determinism(args.seed)
    alpha = args.alpha if args.alpha is not None else 2 * args.rank

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    cfg = CellConfig(
        name=f"train_r{args.rank}_{args.quant}_s{args.seed}",
        model_path=os.path.join(staging, args.model),
        quant=args.quant,
        dtype=args.dtype,
    )
    model, tok, info = load_model_and_tokenizer(cfg, device_map={"": 0})
    model.config.use_cache = False

    if args.quant != "none":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lcfg = LoraConfig(
        r=args.rank,
        lora_alpha=alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lcfg)
    if args.quant != "none":
        # Required for gradients through a frozen, quantized base.
        model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable {trainable:,} / {total:,} = {100 * trainable / total:.3f}%")

    # Fine-tuning data: MedMCQA train, fixed subsample, fixed order.
    items = D.load_medmcqa(staging, split="train", n=args.n_train, seed=args.seed)
    examples = D.build_sft_examples(items, tok)
    ds = LetterSFTDataset(examples, tok, args.max_length)
    print(f"SFT examples: {len(ds)}")

    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "_trainer"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        bf16=(args.dtype == "bfloat16"),
        fp16=(args.dtype == "float16"),
        gradient_checkpointing=(args.quant != "none"),
        # Non-reentrant checkpointing preserves the PEFT autograd graph.
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if args.quant != "none" else "adamw_torch",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=lambda b: collate(b, tok.pad_token_id),
    )

    t0 = time.time()
    out = trainer.train()
    elapsed = time.time() - t0

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    meta = {
        "args": vars(args),
        "alpha": alpha,
        "trainable_params": trainable,
        "total_params": total,
        "train_seconds": round(elapsed, 1),
        "train_loss_final": float(out.training_loss),
        "loss_curve": losses,
        "loss_first_last": [losses[0], losses[-1]] if losses else None,
        "env": env_versions(),
        "load_info": {k: v for k, v in info.items() if k != "footprint_bytes"},
    }
    print(f"saved adapter to {args.out} in {elapsed:.0f}s, final loss {out.training_loss:.4f}")

    if args.merge_to:
        # D4 starts from the bf16-merged model, then quantizes it on load.
        if args.quant != "none":
            raise SystemExit(
                "--merge-to requires --quant none; merging into quantized weights "
                "is not possible. Train the bf16 LoRA cell and merge that one."
            )
        merged = model.merge_and_unload()
        merged.save_pretrained(args.merge_to, safe_serialization=True)
        tok.save_pretrained(args.merge_to)
        print(f"merged bf16 model saved to {args.merge_to}")

    # Publish completion only after the adapter AND any requested merge exist.
    path = os.path.join(args.out, "train_meta.json")
    with open(path + ".tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
