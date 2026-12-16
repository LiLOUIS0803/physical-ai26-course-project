"""lerobot-train with a "stale first frame" augmentation.

Why: in rollout, the camera images of the first two observations after a reset still show the end of
the previous episode (the joint state is already the new start pose). Recorded demonstrations never
contain such frames, so ACT sees an unfamiliar input exactly when it plans its first action chunk, and
it rushes towards the wrong place or closes the gripper. This launcher teaches it to cope.

How: with probability STALE_P, a training sample is replaced by one of the first STALE_FRAMES frames of
a random episode (its true joint state and action chunk), whose camera images are swapped for the
images of a frame from another episode (half the time from its last quarter, where an episode ends,
otherwise from anywhere in it). Everything else is plain lerobot-train; pass the usual arguments.

Episode-0 variant (round 7): even with num_rerenders_on_reset, the very first reset of a rollout process
still shows the scene from before that reset (robot in its default pose, default lighting) for the first
two steps. With probability EP0_P, a sample is replaced by frame 0 or 1 of a random episode (true state
and action chunk) whose images are swapped for such a captured frame: EP0_DIR/*_ep0.npz, keys
ep0_s000_<camera> (uint8 HWC), dumped by scripts/rollout_dump.py. Both cameras come from the same capture.

Environment variables: STALE_P (default 0.05), STALE_FRAMES (default 3), EP0_P (default 0), EP0_DIR.
"""

import glob
import os
import random

import numpy as np
import torch
from lerobot.datasets import lerobot_dataset as _ld

STALE_P = float(os.environ.get("STALE_P", "0.05"))
STALE_FRAMES = int(os.environ.get("STALE_FRAMES", "3"))
EP0_P = float(os.environ.get("EP0_P", "0"))
EP0_DIR = os.environ.get("EP0_DIR", "outputs/diag_ep0")


def _load_ep0_captures() -> list[dict[str, torch.Tensor]]:
    """Episode-0 first frames per capture: {camera suffix: float CHW in [0, 1]}."""
    caps = []
    for path in sorted(glob.glob(os.path.join(EP0_DIR, "*_ep0.npz"))):
        z = np.load(path)
        cap = {k[len("ep0_s000_"):]: torch.from_numpy(z[k]).permute(2, 0, 1).float() / 255.0
               for k in z.files if k.startswith("ep0_s000_") and z[k].ndim == 3}
        if cap:
            caps.append(cap)
    return caps


EP0_CAPTURES = _load_ep0_captures() if EP0_P > 0 else []
if EP0_P > 0 and not EP0_CAPTURES:
    raise SystemExit(f"EP0_P={EP0_P} but no *_ep0.npz captures in {EP0_DIR}")

_orig_getitem = _ld.LeRobotDataset.__getitem__


def _episode_bounds(ds) -> list[tuple[int, int]]:
    """(first index, end index) of every episode, cached on the dataset."""
    bounds = getattr(ds, "_stale_bounds", None)
    if bounds is None:
        eps = ds.meta.episodes
        bounds = [(int(a), int(b)) for a, b in zip(eps["dataset_from_index"], eps["dataset_to_index"])]
        ds._stale_bounds = bounds
    return bounds


def _ep0_item(self):
    """Frame 0 or 1 of a random episode with the images of a captured episode-0 first frame."""
    start, end = random.choice(_episode_bounds(self))
    item = _orig_getitem(self, start + random.randrange(min(2, end - start)))
    cap = random.choice(EP0_CAPTURES)
    for cam in self.meta.camera_keys:
        img = cap[cam.rsplit(".", 1)[-1]]
        if img.shape != item[cam].shape:
            raise ValueError(f"episode-0 capture {cam} {tuple(img.shape)} vs dataset {tuple(item[cam].shape)}")
        item[cam] = img.clone()
    return item


def _getitem_with_stale_start(self, idx):
    r = random.random()
    if r < EP0_P:
        return _ep0_item(self)
    if STALE_P <= 0 or r >= EP0_P + STALE_P:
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

    print(f"[stale-aug] STALE_P={STALE_P} STALE_FRAMES={STALE_FRAMES} EP0_P={EP0_P} "
          f"captures={len(EP0_CAPTURES)}", flush=True)
    main()
