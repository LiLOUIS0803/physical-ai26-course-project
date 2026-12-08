"""lerobot-train with a "stale first frame" augmentation.

Why: in rollout, the camera images of the first two observations after a reset still show the end of
the previous episode (the joint state is already the new start pose). Recorded demonstrations never
contain such frames, so ACT sees an unfamiliar input exactly when it plans its first action chunk, and
it rushes towards the wrong place or closes the gripper. This launcher teaches it to cope.

How: with probability STALE_P, a training sample is replaced by one of the first STALE_FRAMES frames of
a random episode (its true joint state and action chunk), whose camera images are swapped for the
images of a frame from another episode (half the time from its last quarter, where an episode ends,
otherwise from anywhere in it). Everything else is plain lerobot-train; pass the usual arguments.

Environment variables: STALE_P (default 0.05), STALE_FRAMES (default 3).
"""

import os
import random

from lerobot.datasets import lerobot_dataset as _ld

STALE_P = float(os.environ.get("STALE_P", "0.05"))
STALE_FRAMES = int(os.environ.get("STALE_FRAMES", "3"))

_orig_getitem = _ld.LeRobotDataset.__getitem__


def _episode_bounds(ds) -> list[tuple[int, int]]:
    """(first index, end index) of every episode, cached on the dataset."""
    bounds = getattr(ds, "_stale_bounds", None)
    if bounds is None:
        eps = ds.meta.episodes
        bounds = [(int(a), int(b)) for a, b in zip(eps["dataset_from_index"], eps["dataset_to_index"])]
        ds._stale_bounds = bounds
    return bounds


def _getitem_with_stale_start(self, idx):
    if STALE_P <= 0 or random.random() >= STALE_P:
        return _orig_getitem(self, idx)
    bounds = _episode_bounds(self)
    e = random.randrange(len(bounds))
    start, end = bounds[e]
    item = _orig_getitem(self, start + random.randrange(min(STALE_FRAMES, end - start)))
    other = random.choice([k for k in range(len(bounds)) if k != e] or [e])
    a, b = bounds[other]
    lo = a + (b - a) * 3 // 4 if random.random() < 0.5 else a
    src = _orig_getitem(self, random.randrange(lo, b))
    for cam in self.meta.camera_keys:
        item[cam] = src[cam]
    return item


_ld.LeRobotDataset.__getitem__ = _getitem_with_stale_start

if __name__ == "__main__":
    from lerobot.scripts.lerobot_train import main

    print(f"[stale-aug] STALE_P={STALE_P} STALE_FRAMES={STALE_FRAMES}", flush=True)
    main()
