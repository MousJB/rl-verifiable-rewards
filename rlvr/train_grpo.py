"""GRPO where Lean gives the reward.

    python -m rlvr.train_grpo --repl ../repl/.lake/build/bin/repl --project ../lean-project --out runs/grpo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .problems import split
from .reward import make_prompt, make_reward_fn

ROOT = Path(__file__).resolve().parent.parent


def build_dataset(problems: list[dict]):
    from datasets import Dataset

    return Dataset.from_list([{"prompt": make_prompt(p["statement"]), "statement": p["statement"]} for p in problems])


def main() -> None:
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    from .checker import LeanChecker

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--repl", required=True, help="path to the built Lean REPL executable")
    ap.add_argument("--project", required=True, help="Lean project folder with Mathlib built")
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8, help="completions per device per step (a multiple of --num-generations)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-completion", type=int, default=192)
    ap.add_argument("--workers", type=int, default=2, help="Lean REPL processes")
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()

    problems = json.loads((ROOT / "data" / "synthetic.json").read_text(encoding="utf-8"))
    train, _ = split(problems)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reward_log = out / "reward_log.csv"
    reward_log.unlink(missing_ok=True)

    checker = LeanChecker(args.repl, args.project, workers=args.workers)
    reward_fn = make_reward_fn(checker.check_many, reward_log)

    use_cuda = torch.cuda.is_available()
    config = GRPOConfig(
        output_dir=str(out),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion,
        gradient_accumulation_steps=1,
        logging_steps=1,
        save_steps=50,
        report_to="none",
        fp16=use_cuda,
        bf16=False,
        temperature=1.0,
        beta=0.0,  # no reference model: saves memory, standard for verifiable-reward runs
    )
    trainer = GRPOTrainer(
        model=args.base,
        reward_funcs=reward_fn,
        args=config,
        train_dataset=build_dataset(train),
        peft_config=LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    try:
        trainer.train()
        trainer.save_model(str(out / "adapter"))
    finally:
        checker.close()


if __name__ == "__main__":
    main()
