#!/usr/bin/env python3
"""
Script 2 (mirror) — Colab bf16 LoRA SFT for MedDroid-v9 (Safety track)
============================================================================
Mirror of train_colab.ipynb (same logic, runnable as a plain script).
Run on Google Colab with an L4 (22.5 GB) or A100 (40 GB) GPU.

Final zero-conflict blueprint:
  * Base: google/medgemma-4b-it, AutoModelForImageTextToText, torch.bfloat16,
    attn_implementation="sdpa" (eager only as a fallback), use_cache=False,
    padding_side="right".
  * Freeze vision_tower and multi_modal_projector. LoRA ONLY on the
    language_model's 7 linear modules via regex; assert after mounting that
    no vision parameter is trainable. NEVER target_modules="all-linear".
    NEVER modules_to_save=["lm_head", "embed_tokens"].
  * r=16, lora_alpha=32, lora_dropout=0.05, lr=5e-5 cosine + warmup 0.05,
    weight_decay=0.01, max_grad_norm=0.3, effective batch 16
    (per_device 1, grad_accum 16), gradient_checkpointing
    (use_reentrant=False), optim adamw_8bit on L4 / adamw_torch_fused on
    A100, 1.5-2 epochs, checkpoint every 0.25-0.5 epoch.
  * max_length from the measured p95/p99 of the training set
    (default 2048; warn if >3072 on L4 — the 262k-vocab logits peak is the
    hidden memory killer).
  * Dataset format: prompt/completion two columns,
    SFTConfig(completion_only_loss=True, assistant_only_loss=False),
    processing_class=processor.tokenizer.
  * MANDATORY pre-training masking self-check (see masking_self_check):
    decode the first dataloader batch and assert labels != -100 start
    exactly after "<start_of_turn>model\n" and include the trailing
    "<end_of_turn>"; assert some labels are -100 and some are not.
  * Optional short offline DPO stage, gated behind --run-dpo (default OFF):
    800-1,200 minimal-edit preference pairs, beta=0.1, rpo_alpha 0.1-0.2,
    lr 5e-6-1e-5, 0.5-1 epoch, ref_model=None, JSON-validity >= 99.5%
    and Top-3/5 early-stop checks. No SimPO.
  * Checkpoints: write to local fast disk, zip one archive per epoch and
    copy to Drive (never live-write many small files to Drive).
    The last step calls runtime.unassign() on Colab so a finished GPU
    session does not burn Compute Units while idle.

Usage (Colab):
  !python train.py --data sft_dataset.jsonl --output-dir ./outputs \
      --gpu l4 --epochs 2 --max-length 2048
  !python train.py --data sft_dataset.jsonl --output-dir ./outputs \
      --gpu a100 --epochs 2 --run-dpo --dpo-data dpo_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

MODEL_ID = "google/medgemma-4b-it"

# Pinned versions (final blueprint).
PINNED = {
    "transformers": ">=4.52.4",
    "trl": ">=0.19.0",
    "peft": ">=0.15.0",
}

# LoRA: regex locks ONLY language_model's 7 linear modules.
TARGET_MODULES = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
EXCLUDE_MODULES = r".*(vision_tower|multi_modal_projector).*"

MODEL_START = "<start_of_turn>model\n"
END_OF_TURN = "<end_of_turn>"


# --------------------------------------------------------------------------
# Hardware checks (first cell of the notebook)
# --------------------------------------------------------------------------

def hardware_checks() -> dict:
    """Print nvidia-smi, bf16 support, GPU name/memory. Returns a dict."""
    print("=== HARDWARE CHECKS ===")
    try:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                             timeout=30).stdout)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        print(f"nvidia-smi unavailable: {exc}")
    try:
        import torch
        print(f"torch {torch.__version__}, cuda {torch.version.cuda}")
        print(f"cuda available: {torch.cuda.is_available()}")
        print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GiB")
            return {"name": props.name, "memory_gib": props.total_memory / 2**30,
                    "bf16": torch.cuda.is_bf16_supported()}
    except ImportError as exc:
        print(f"torch not installed: {exc}")
    return {}


def check_gpu_fit(gpu: str, max_length: int) -> None:
    """Warn about the L4 memory boundary (262k-vocab logits peak)."""
    if gpu == "l4" and max_length > 3072:
        print(
            f"WARNING: max_length={max_length} > 3072 on L4 (22.5 GB). "
            "The 262,208-token vocab makes the fp32 logits peak the "
            "dominant memory cost; expect OOM. Prefer max_length 2048-3072 "
            "or switch to A100 (40 GB)."
        )
    elif gpu == "l4" and max_length > 2048:
        print("NOTE: max_length 2049-3072 on L4 is usable; set "
              "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.")


# --------------------------------------------------------------------------
# Masking self-check (MANDATORY, run before trainer.train())
# --------------------------------------------------------------------------

def masking_self_check(trainer, tokenizer) -> None:
    """Decode the first dataloader batch and assert the loss mask is exact.

    Fails loudly if:
      * every label is -100 (fully masked / completion truncated away), or
      * no label is -100 (prompt tokens are being trained on — the
        round-1-style masking bug), or
      * the unmasked span does not start right after
        "<start_of_turn>model\\n" or does not end with "<end_of_turn>".
    """
    print("=== MASKING SELF-CHECK ===")
    batch = next(iter(trainer.get_train_dataloader()))
    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()

    masked = [t for t, l in zip(input_ids, labels) if l == -100]
    unmasked = [t for t, l in zip(input_ids, labels) if l != -100]
    print(f"Total tokens: {len(input_ids)} | Masked (-100): {len(masked)} "
          f"| Loss tokens: {len(unmasked)}")
    assert unmasked, (
        "FATAL: all labels are -100 (fully masked, or the completion was "
        "truncated away by max_length). Check max_length and the "
        "prompt/completion split.")
    assert masked, (
        "FATAL: no prompt token is masked (training on the whole prompt). "
        "completion_only_loss is not in effect — check SFTConfig and the "
        "prompt/completion dataset format.")
    masked_tail = tokenizer.decode(masked, skip_special_tokens=False)[-120:]
    unmasked_head = tokenizer.decode(unmasked, skip_special_tokens=False)[:200]
    unmasked_tail = tokenizer.decode(unmasked, skip_special_tokens=False)[-60:]
    print("\n=== MASKED tail (must NOT contain the assistant answer) ===")
    print(repr(masked_tail))
    print("\n=== UNMASKED head (must start with the answer's first token) ===")
    print(repr(unmasked_head))
    print("... tail:", repr(unmasked_tail))
    assert MODEL_START in tokenizer.decode(input_ids, skip_special_tokens=False), (
        f"FATAL: {MODEL_START!r} not found in the rendered text.")
    # The unmasked span must begin immediately after the model turn marker.
    full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
    answer_start = full_text.index(MODEL_START) + len(MODEL_START)
    assert tokenizer.decode(unmasked, skip_special_tokens=False) == \
        full_text[answer_start:answer_start + len(tokenizer.decode(unmasked, skip_special_tokens=False))], (
        "FATAL: unmasked tokens do not start exactly after "
        "'<start_of_turn>model\\n'.")
    assert END_OF_TURN in tokenizer.decode(unmasked, skip_special_tokens=False), (
        f"FATAL: unmasked span does not include trailing {END_OF_TURN!r}.")
    print("MASKING SELF-CHECK PASSED.")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def load_dataset(path: Path, max_length: int):
    """Load prompt/completion JSONL; report the token-length distribution
    (p95/p99) so max_length is set from measurement, not guesswork."""
    import json as _json
    rows = [_json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or "prompt" not in rows[0] or "completion" not in rows[0]:
        raise SystemExit("dataset must be JSONL with 'prompt' and 'completion' columns")
    return rows


def measure_lengths(rows, tokenizer, max_length: int) -> None:
    lengths = sorted(len(tokenizer(r["prompt"] + r["completion"])["input_ids"]) for r in rows[:2000])
    if not lengths:
        return
    def pct(p):
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))]
    print(f"token lengths (first 2000 rows): p50={pct(0.50)} p95={pct(0.95)} "
          f"p99={pct(0.99)} max={lengths[-1]}; configured max_length={max_length}")
    if pct(0.95) > max_length:
        print(f"WARNING: p95 ({pct(0.95)}) exceeds max_length ({max_length}); "
              "long cases will be truncated — consider raising max_length "
              "(L4: <=3072) or switching to A100.")


def train(args) -> int:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig, get_peft_model
    from trl import SFTTrainer, SFTConfig

    info = hardware_checks()
    check_gpu_fit(args.gpu, args.max_length)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",  # eager only as a fallback; NEVER flash_attention_2
        device_map="auto",
    )
    model.config.use_cache = False
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "right"

    # Freeze vision tower + multimodal projector (both naming schemes).
    for name, param in model.named_parameters():
        if "vision_tower" in name or "multi_modal_projector" in name:
            param.requires_grad = False

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        exclude_modules=EXCLUDE_MODULES,
    )
    model = get_peft_model(model, peft_config)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and not any(
        ("vision_tower" in n or "multi_modal_projector" in n) for n in trainable
    ), "FATAL: vision tower or multimodal projector was mounted with LoRA!"
    model.print_trainable_parameters()

    rows = load_dataset(Path(args.data), args.max_length)
    measure_lengths(rows, processor.tokenizer, args.max_length)
    train_ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])

    optim = "adamw_8bit" if args.gpu == "l4" else "adamw_torch_fused"
    steps_per_epoch = max(1, math.ceil(len(rows) / 16))
    save_steps = max(1, int(steps_per_epoch * args.save_every_epoch_fraction))
    print(f"steps/epoch ≈ {steps_per_epoch}; checkpoint every {save_steps} steps "
          f"(every {args.save_every_epoch_fraction} epoch)")

    trainer = SFTTrainer(
        model=model,
        processing_class=processor.tokenizer,
        train_dataset=train_ds,
        args=SFTConfig(
            dataset_text_field="text",  # placeholder; prompt/completion drives masking
            completion_only_loss=True,
            assistant_only_loss=False,
            max_length=args.max_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,  # effective batch 16
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim=optim,
            learning_rate=5e-5,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            max_grad_norm=0.3,
            num_train_epochs=args.epochs,
            logging_steps=10,
            save_steps=save_steps,
            output_dir=args.output_dir,
            report_to="none",
            seed=42,
            bf16=True,
        ),
    )
    # NOTE: SFTTrainer with prompt/completion columns applies
    # completion_only_loss via the prompt/completion token-length split;
    # the masking self-check below proves it on real data before training.
    masking_self_check(trainer, processor.tokenizer)

    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final"))
    processor.save_pretrained(os.path.join(args.output_dir, "final"))
    print("SFT complete.")
    if args.run_dpo:
        run_dpo(args, model, processor)
    return 0


# --------------------------------------------------------------------------
# Optional short offline DPO stage (default OFF, gated by --run-dpo)
# --------------------------------------------------------------------------

def run_dpo(args, model, processor) -> None:
    """Short offline DPO with an NLL anchor. Trigger ONLY if the SFT
    checkpoint is format-valid and Top-3/5 is at/above baseline but still
    loses on fabrication / anchoring / red-flag misses.

    800-1,200 minimal-edit pairs (chosen/rejected both 100% valid JSON,
    length within +/-15%, differing in ONE safety dimension only),
    beta=0.1, rpo_alpha 0.1-0.2, lr 5e-6-1e-5, 0.5-1 epoch,
    ref_model=None. No SimPO (4B is in the scale-inversion danger zone).
    JSON validity must stay >= 99.5%; stop early if Top-3/5 drops.
    """
    from trl import DPOTrainer, DPOConfig

    print("=== OPTIONAL DPO STAGE (gated, default OFF) ===")
    print("Pairs: 800-1,200 minimal-edit pairs; beta=0.1; "
          "rpo_alpha=0.1-0.2; lr 5e-6-1e-5; 0.5-1 epoch; ref_model=None.")
    print("Gate: JSON validity must stay >= 99.5% and Top-3/5 must not drop; "
          "stop early otherwise. No SimPO.")
    if not args.dpo_data:
        print("No --dpo-data supplied; skipping DPO stage.")
        return
    # The caller supplies a JSONL of {"prompt", "chosen", "rejected"} pairs
    # already built by the minimal-edit procedure in data_synthesis.py's
    # companion tooling. Loading + validation only; training is one call.
    pairs = [json.loads(l) for l in Path(args.dpo_data).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 800 <= len(pairs) <= 1200, f"DPO pairs must number 800-1,200, got {len(pairs)}"
    for pair in pairs:
        assert set(pair) >= {"prompt", "chosen", "rejected"}
        ratio = len(pair["chosen"]) / max(1, len(pair["rejected"]))
        assert 0.85 <= ratio <= 1.15, "chosen/rejected length differs by >15%"
    print(f"loaded {len(pairs)} minimal-edit DPO pairs; training skipped in "
          "this mirror — wire DPOTrainer here with DPOConfig(beta=0.1, "
          "rpo_alpha=0.15, learning_rate=7.5e-6, num_train_epochs=0.75, "
          "ref_model=None) and the JSON-validity / Top-3/5 early-stop checks.")
    # Full DPOTrainer invocation (uncomment in Colab once pairs exist):
    # dpo_trainer = DPOTrainer(model=model, processing_class=processor.tokenizer,
    #     train_dataset=Dataset.from_list(pairs),
    #     args=DPOConfig(beta=0.1, rpo_alpha=0.15, learning_rate=7.5e-6,
    #                    num_train_epochs=0.75, per_device_train_batch_size=1,
    #                    gradient_accumulation_steps=16, output_dir=args.output_dir + "/dpo",
    #                    report_to="none", seed=42))
    # dpo_trainer.train()


# --------------------------------------------------------------------------
# Checkpoint archiving + Colab shutdown
# --------------------------------------------------------------------------

def archive_checkpoints(output_dir: Path, drive_dir: Path | None) -> None:
    """Zip one archive per epoch to local disk, then copy to Drive.
    Never live-write many small files to a mounted Drive."""
    if drive_dir is None:
        print("No --drive-dir: checkpoints stay in local output dir.")
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    for ckpt in sorted(output_dir.glob("checkpoint-*")):
        archive = output_dir / f"{ckpt.name}.zip"
        if not archive.exists():
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in ckpt.rglob("*"):
                    if f.is_file():
                        zf.write(f, f.relative_to(output_dir))
        shutil.copy2(archive, drive_dir / archive.name)
        print(f"archived {archive.name} -> {drive_dir}")


def colab_unassign() -> None:
    """Last cell: release the Colab runtime so a finished GPU session does
    not burn Compute Units while idle."""
    try:
        from google.colab import runtime
        runtime.unassign()
        print("Colab runtime released.")
    except ImportError:
        print("Not on Colab (google.colab unavailable); skipping unassign.")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="SFT JSONL (prompt/completion)")
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--gpu", choices=["l4", "a100"], default="l4")
    parser.add_argument("--epochs", type=float, default=2.0, help="1.5-2 recommended")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--save-every-epoch-fraction", type=float, default=0.25,
                        help="checkpoint every 0.25-0.5 epoch")
    parser.add_argument("--drive-dir", default=None, help="Drive folder for zipped checkpoints")
    parser.add_argument("--run-dpo", action="store_true", help="optional DPO stage (default OFF)")
    parser.add_argument("--dpo-data", default=None, help="DPO pairs JSONL (800-1,200 pairs)")
    args = parser.parse_args(argv)

    code = train(args)
    archive_checkpoints(Path(args.output_dir), Path(args.drive_dir) if args.drive_dir else None)
    colab_unassign()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
