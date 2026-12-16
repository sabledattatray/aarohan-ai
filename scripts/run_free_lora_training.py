"""Free Local LoRA Fine-Tuning Runner for Aarohan AI (RTX 2060 6GB)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from aarohan.training.fine_tune_lora import AarohanLoRATrainer, TrainingConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run free local LoRA alignment on RTX 2060 6GB")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--dataset", default="data/training/web_and_coding_alignment.json", help="JSON training dataset")
    parser.add_argument("--output-dir", default="checkpoints/aarohan-web-lora", help="Output adapter directory")
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs")
    args = parser.parse_args()

    cfg = TrainingConfig(
        base_model_name=args.base_model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
    )
    trainer = AarohanLoRATrainer(cfg)
    result = trainer.train()
    print(f"LoRA training complete: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
