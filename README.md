# rl-verifiable-rewards

Reinforcement learning where Lean gives the reward. The model gets a theorem and writes a tactic proof. If Lean accepts it the reward is 1, otherwise 0. There are no example proofs to imitate: the model improves only through what the checker accepts.

The algorithm is GRPO from [TRL](https://github.com/huggingface/trl): for each theorem the model samples 8 proofs, and each proof is scored against the others in its group.

```
theorem ──► model samples 8 proofs ──► Lean REPL checks each ──► reward 1 / 0 ──► GRPO update (LoRA)
```

## Problems

Small on purpose: this is a one-GPU, one-session experiment. `rlvr/problems.py` generates 240 very easy theorems from 12 templates (numeric arithmetic, `%`, divisibility, `Even`, square expansion, `0 ≤ (x − a)² + b`, small `nlinarith` inequalities...). Each comes with a reference tactic proof, and the CI builds all of them (`Problems/All.lean`), so every problem is known to be provable. 200 are for training and 40, drawn across all families, are held out for the before/after comparison.

## The reward

`rlvr/checker.py` keeps a few Lean REPL processes that have already imported Mathlib. A check sends `theorem ... := by <tactics>` to the loaded environment and costs well under a second. The reward is 1 only if Lean reports no error and no `sorry`, otherwise 0 (also 0 when the answer has no code block).

The model's output is untrusted, so the checker:
- indents every line, so nothing in the answer can start a new top-level command;
- refuses `sorry`, `#eval`, `run_cmd`, `elab`, `macro`, `set_option`, `import`, `native_decide` and similar.

## Run it

You need Lean with Mathlib built, the [Lean REPL](https://github.com/leanprover-community/repl) built with the same Lean version, and a GPU. `notebooks/colab.ipynb` does all of it on Colab. By hand:

```
pip install -e ".[dev]"
python -m rlvr.train_grpo --repl ../repl/.lake/build/bin/repl --project . --out runs/grpo
python scripts/plot_reward.py runs/grpo/reward_log.csv results/reward_curve.png
python -m rlvr.evaluate --repl ../repl/.lake/build/bin/repl --project . --adapter runs/grpo/adapter
```

Base model `Qwen/Qwen2.5-0.5B-Instruct` with a LoRA adapter, no reference model (`beta=0`), fp16. The reward log is written by the reward function itself (`runs/grpo/reward_log.csv`), so the plot does not depend on how TRL names its log keys.

## What has been checked

- **Against real Lean (CI):** the checker accepts all 36 reference proofs it is given, rejects a wrong statement, a tactic that leaves a goal open, `sorry`, an injected `#eval` and an injected second theorem, and rejects `rfl` on the inequality, product and `Even` problems. The REPL is built on the pinned Lean version in the CI.
- **Unit tests:** answer parsing, the reward function and its CSV log, the safety filter, the problem generator and its split.
- **TRL integration, on CPU:** I ran the `GRPOTrainer` for 3 steps on a tiny random model with a fake checker, to confirm the dataset columns, the reward-function signature and the logging fit together with the installed TRL. That says nothing about learning.

## Results

**Not run yet.** A real run needs a GPU session. No reward curve is shown because none exists yet. When it has run, `results/reward_curve.png` and `results/heldout.json` (pass rate on the 40 held-out problems, base against trained, per family) come from the commands above.

Things to expect: the problems are easy, so a 0.5B model may already pass a fair share, and the held-out gain, if any, will mostly come from learning the output format and which tactic goes with which template. Treat it as a demonstration of the loop, not as evidence about hard theorem proving.
