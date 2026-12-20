"""Prompt, answer parsing and the reward function used by GRPO."""
from __future__ import annotations

import csv
import re
import threading
from pathlib import Path
from typing import Callable

SYSTEM = (
    "You write Lean 4 proofs using Mathlib. You are given a theorem. Reply with the tactic proof only, "
    "in one ```lean code block. No theorem line, no explanation."
)

FENCE = re.compile(r"```[ \t]*(?:lean4?|Lean4?)?[ \t]*\n(.*?)```", re.S)


def make_prompt(statement: str) -> list[dict]:
    user = f"theorem goal : {statement} := by\n\nWrite the tactics that replace the proof."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def completion_text(completion) -> str:
    """TRL gives a string, or a list of chat messages for conversational prompts."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return str(completion)


def extract_tactics(text: str) -> str | None:
    blocks = FENCE.findall(text)
    if not blocks:
        return None
    body = blocks[-1].strip("\n")
    # tolerate a model that repeats the theorem line
    lines = body.splitlines()
    if lines and re.match(r"\s*(theorem|lemma|example)\b", lines[0]):
        lines = lines[1:]
        if lines and not lines[0].strip():
            lines = lines[1:]
    out = "\n".join(lines).strip("\n")
    return out or None


def make_reward_fn(check_many: Callable[[list[tuple[str, str]]], list[bool]], log_path: str | Path | None = None):
    """Reward 1.0 when Lean accepts the proof, else 0.0. Also appends the batch mean to a CSV."""
    calls = {"n": 0}
    lock = threading.Lock()

    def reward_fn(prompts=None, completions=None, statement=None, **kwargs) -> list[float]:
        texts = [completion_text(c) for c in completions]
        tactics = [extract_tactics(t) for t in texts]
        jobs = [(s, t) for s, t in zip(statement, tactics) if t is not None]
        verdicts = iter(check_many(jobs))
        rewards = [float(next(verdicts)) if t is not None else 0.0 for t in tactics]
        if log_path:
            with lock:
                calls["n"] += 1
                new = not Path(log_path).exists()
                with open(log_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["call", "mean_reward", "n", "no_code"])
                    w.writerow([calls["n"], f"{sum(rewards) / len(rewards):.4f}", len(rewards), sum(t is None for t in tactics)])
        return rewards

    reward_fn.__name__ = "lean_reward"
    return reward_fn
