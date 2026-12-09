"""Success rate of every rollout log: one line per outputs/rollout/*.jsonl file.

    python scripts/analysis/summarize_rollouts.py [--task Public-CupStacking-Eval-v0] [--checkpoint act_r4] [files...]

Prints file, task, checkpoint, seed, successes/episodes and the Wilson 95% interval, oldest first,
then one total per (task, checkpoint) pair that has more than one file. Runs of different tasks or
checkpoints are never added together.

--checkpoint matches whole path components: "act_r4" matches outputs/hf/act_r4 and
outputs/train/act_r4/submit_te, but not outputs/hf/act_r4_h20.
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


def parts(path: str) -> list[str]:
    return [p for p in path.replace("\\", "/").split("/") if p and p != "."]


def checkpoint_matches(pattern: str, checkpoint: str) -> bool:
    """True if the components of pattern appear consecutively in checkpoint's path."""
    want, have = parts(pattern), parts(checkpoint)
    if not want:
        return True
    return any(have[i:i + len(want)] == want for i in range(len(have) - len(want) + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--task", default="", help="substring of the task id")
    ap.add_argument("--checkpoint", default="", help="path components of the checkpoint, e.g. act_r4 or act_r4/submit_te")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob("outputs/rollout/*.jsonl"), key=os.path.getmtime)
    groups: dict[tuple[str, str], list[int]] = {}
    for f in files:
        h, eps = load(f)
        if not eps or args.task not in h.get("task", "") or not checkpoint_matches(args.checkpoint, h.get("checkpoint", "")):
            continue
        k = sum(e["status"] == "succeeded" for e in eps)
        lo, hi = wilson(k, len(eps))
        g = groups.setdefault((h.get("task", ""), h.get("checkpoint", "")), [0, 0, 0])
        g[0] += k
        g[1] += len(eps)
        g[2] += 1
        ck = h.get("checkpoint", "").replace("outputs/train/", "")
        print(f"{os.path.basename(f)}  {h.get('task', ''):32s} {ck:28s} seed {h.get('seed', '?'):>3}  "
              f"{k:>3}/{len(eps):<3}  95% CI {lo * 100:3.0f}-{hi * 100:3.0f}%")
    for (task, ckpt), (k, n, nfiles) in groups.items():
        if nfiles > 1:
            lo, hi = wilson(k, n)
            ck = ckpt.replace("outputs/train/", "")
            print(f"total {task} {ck}: {k}/{n} over {nfiles} runs  95% CI {lo * 100:.1f}-{hi * 100:.1f}%")


if __name__ == "__main__":
    main()
