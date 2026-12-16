"""Scripted (state machine) success rate by cup offset, from a SM_LOG csv written by scripts/datagen/generate.py.

    CS_RANGE=0.20 SM_LOG=reach.csv python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 \
        --num_envs 1 --num_demos 200 --device cuda --enable_cameras --headless --seed 51
    python scripts/analysis/reach_bands.py reach.csv

Each csv row: success, blue x, blue y, pink x, pink y (env-local, m). Bands as in stress_bands.py.
"""

import math
import sys

import numpy as np

BANDS_CM = [(0, 10), (10, 12), (12, 15), (15, 18), (18, 21), (21, 24), (24, 27), (27, 30)]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


d = np.loadtxt(sys.argv[1], delimiter=",", ndmin=2)
ok = d[:, 0] > 0
b = (d[:, 1:3] - [8.90, 6.48]) * 100
p = (d[:, 3:5] - [9.10, 6.48]) * 100
m = np.maximum(np.abs(b).max(1), np.abs(p).max(1))
print(f"state machine, {len(d)} episodes, {ok.sum()} succeeded")
for lo, hi in BANDS_CM:
    s = (m > lo) & (m <= hi) if lo else (m <= hi)
    k, n = int(ok[s].sum()), int(s.sum())
    a, c = wilson(k, n)
    print(f"  max offset {lo:>2}-{hi:<2} cm: {k:>3}/{n:<3} ({(k / n * 100 if n else 0):5.1f}%)  95% CI {a * 100:3.0f}-{c * 100:3.0f}%")
print("failures (cm):")
for i in np.where(~ok)[0]:
    print(f"  blue ({b[i, 0]:+5.1f},{b[i, 1]:+5.1f})  pink ({p[i, 0]:+5.1f},{p[i, 1]:+5.1f})")
