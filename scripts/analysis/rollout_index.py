"""Summarise a folder of rollout logs (outputs/rollout/*.jsonl) into one CSV row per run.

Usage: python scripts/analysis/rollout_index.py results/rollout_d10 > results/rollout_d10/index.csv
"""
import csv
import json
import sys
from pathlib import Path


def main(folder: str) -> None:
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["log", "task", "seed", "checkpoint", "episodes", "succeeded", "ep0_status"])
    for p in sorted(Path(folder).glob("*.jsonl")):
        # Two runs started in the same second write into the same file; such logs are flagged, not counted.
        recs, broken = [], False
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    broken = True
        headers = [r for r in recs if r.get("type") == "header"]
        eps = [r for r in recs if r.get("type") == "episode"]
        if not headers:
            continue
        header = headers[0]
        if broken or len(headers) > 1:
            w.writerow([p.name, "COLLIDED (two runs in one file, ignore)", "", "", len(eps), "", ""])
            continue
        ok = sum(e.get("status") == "succeeded" for e in eps)
        ep0 = next((e.get("status") for e in eps if e.get("episode") == 0), "")
        w.writerow([p.name, header.get("task"), header.get("seed"), header.get("checkpoint"), len(eps), ok, ep0])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/rollout")
