"""Success rate of every rollout log: one line per outputs/rollout/*.jsonl file.

    python scripts/analysis/summarize_rollouts.py [--task Public-CupStacking-Eval-v0] [--checkpoint act_r4] [files...]

Prints file, task, checkpoint, seed, successes/episodes and the Wilson 95% interval, oldest first.
"""

import argparse
import glob
import json
import math
import os


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(path: str) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    header = next((r for r in rows if r.get("type") == "header"), {})
    episodes = [r for r in rows if r.get("type") == "episode"]
    return header, episodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--task", default="", help="substring of the task id")
    ap.add_argument("--checkpoint", default="", help="substring of the checkpoint path")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob("outputs/rollout/*.jsonl"), key=os.path.getmtime)
    total_k = total_n = 0
    for f in files:
        h, eps = load(f)
        if not eps or args.task not in h.get("task", "") or args.checkpoint not in h.get("checkpoint", ""):
            continue
        k = sum(e["status"] == "succeeded" for e in eps)
        lo, hi = wilson(k, len(eps))
        total_k += k
        total_n += len(eps)
        ck = h.get("checkpoint", "").replace("outputs/train/", "")
        print(f"{os.path.basename(f)}  {h.get('task', ''):32s} {ck:28s} seed {h.get('seed', '?'):>3}  "
              f"{k:>3}/{len(eps):<3}  95% CI {lo * 100:3.0f}-{hi * 100:3.0f}%")
    if total_n:
        lo, hi = wilson(total_k, total_n)
        print(f"total {total_k}/{total_n}  95% CI {lo * 100:.1f}-{hi * 100:.1f}%")


if __name__ == "__main__":
    main()
