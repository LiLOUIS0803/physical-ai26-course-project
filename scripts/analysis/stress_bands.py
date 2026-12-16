"""Success rate by distance from the nominal cup positions (or by lighting band) for stress-test rollouts.

    python scripts/analysis/stress_bands.py outputs/rollout/<file>.jsonl [more files]

Position runs (task id contains "Pos"): episodes are grouped by the largest offset of either cup from its
nominal position in x or y (blue 8.90, 6.48; pink 9.10, 6.48, as in eval/cup_stacking_eval.py). The public
evaluation samples up to 10 cm and the training data up to 12 cm. Lighting runs: grouped by whether the
light is inside the public range, inside the training range only, or beyond both. Position runs are also
grouped by which cup lies beyond the training range (12 cm in x or y). Runs that change both (task id
contains "PosLight") get all three groupings.
Failed episodes are listed with each cup's offset in cm.
"""

import json
import math
import sys

NOMINAL = {"blue_cup": (8.90, 6.48), "pink_cup": (9.10, 6.48)}
BANDS_CM = [(0, 10), (10, 12), (12, 15), (15, 18), (18, 21), (21, 24), (24, 27), (27, 30)]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def offsets_cm(e):
    pos = e["factors"]["object_position"]
    return {k: ((pos[k][0] - x0) * 100, (pos[k][1] - y0) * 100) for k, (x0, y0) in NOMINAL.items()}


def pos_band(e):
    m = max(abs(v) for d in offsets_cm(e).values() for v in d)
    for lo, hi in BANDS_CM:
        if m <= hi:
            return f"max offset {lo:>2}-{hi:<2} cm"
    return "max offset > 30 cm"


def cup_out(e):
    out = [k.split("_")[0] for k, d in offsets_cm(e).items() if max(abs(v) for v in d) > 12]
    if len(out) == 1:
        return f"out >12 cm: {out[0]} only"
    return "out >12 cm: both" if out else "out >12 cm: neither"


def light_band(e):
    i, t = e["factors"]["lighting"]["rect_light"]
    if 2500 <= i <= 8000 and 3000 <= t <= 6500:
        return "1 public range"
    if 2000 <= i <= 8500 and 2800 <= t <= 6800:
        return "2 training range only"
    return "3 beyond training range"


for path in sys.argv[1:]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    h = next(r for r in rows if r.get("type") == "header")
    eps = [r for r in rows if r.get("type") == "episode"]
    task = h["task"]
    bands = ([pos_band, cup_out] if "Pos" in task else []) + ([light_band] if "Light" in task else [])
    k = sum(e["status"] == "succeeded" for e in eps)
    print(f"\n{path}\n{task}  {h['checkpoint']}  seed {h['seed']}  {k}/{len(eps)}")
    for band in bands:
        groups = {}
        for e in eps:
            groups.setdefault(band(e), []).append(e)
        for g in sorted(groups):
            es = groups[g]
            kk = sum(e["status"] == "succeeded" for e in es)
            lo, hi = wilson(kk, len(es))
            print(f"  {g:26s} {kk:>3}/{len(es):<3} ({kk / len(es) * 100:5.1f}%)  95% CI {lo * 100:3.0f}-{hi * 100:3.0f}%")
        print()
    for e in eps:
        if e["status"] != "succeeded":
            o = offsets_cm(e)
            li = e["factors"]["lighting"]["rect_light"]
            b, p = o["blue_cup"], o["pink_cup"]
            print(f"    fail ep{e['episode']:>3}: blue ({b[0]:+5.1f},{b[1]:+5.1f}) pink ({p[0]:+5.1f},{p[1]:+5.1f}) cm"
                  f"  light {li[0]:.0f} / {li[1]:.0f} K")
