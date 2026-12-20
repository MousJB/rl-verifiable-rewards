"""python scripts/plot_reward.py runs/grpo/reward_log.csv results/reward_curve.png"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(sys.argv[1])))
x = [int(r["call"]) for r in rows]
y = [float(r["mean_reward"]) for r in rows]
k = max(1, len(y) // 15)
smooth = [sum(y[max(0, i - k + 1) : i + 1]) / len(y[max(0, i - k + 1) : i + 1]) for i in range(len(y))]
plt.figure(figsize=(6, 3.8))
plt.plot(x, y, alpha=0.3, label="batch mean")
plt.plot(x, smooth, label=f"moving average ({k})")
plt.xlabel("training step")
plt.ylabel("mean reward (share of proofs Lean accepts)")
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=140)
