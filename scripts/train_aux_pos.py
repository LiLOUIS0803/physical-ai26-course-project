"""lerobot-train for ACT with an auxiliary cup-position loss (training only).

Why: ACT learns image -> absolute joint targets end to end and is never asked where the cups are. Away
from the training positions it fails (act_r4: 19/19 with both cups within 12 cm, 6/36 with both beyond).
This launcher adds a second task during training: from the ResNet feature maps of the cameras, predict
the x, y of both cups. The loss pushes the shared backbone to encode cup positions explicitly.

How:
- A small head (1x1 conv -> spatial softmax keypoints per camera -> MLP -> 4 numbers) reads the
  backbone's "feature_map" of every camera through a forward hook.
- Targets are the recorded per-frame `object_position.blue_cup` / `object_position.pink_cup` columns,
  as offsets from the nominal cup positions in units of 20 cm. LeRobot's preprocessor drops those
  columns, so they are looked up by the frame's global `index`, which it keeps.
- loss = ACT loss + AUX_W * L1(predicted, true offsets).
- The head is kept outside the policy's module tree: the saved checkpoint is a plain ACT checkpoint
  (same keys, same config), which the official scripts/rollout.py loads unchanged. The head is used
  only in training and is thrown away.

Environment variables: AUX_W (default 1.0), AUX_KEYPOINTS (keypoints per camera, default 16),
AUX_LOG_EVERY (print the mean position error every N steps, default 200), AUX_LR (learning rate
of the head, default 1e-4).
Pass the usual lerobot-train arguments (with --policy.type=act or --policy.path=<act checkpoint>).
"""

import os

import torch
import torch.nn.functional as F
from torch import nn

from lerobot.datasets import lerobot_dataset as _ld
from lerobot.policies.act import modeling_act as _ma

AUX_W = float(os.environ.get("AUX_W", "1.0"))
AUX_K = int(os.environ.get("AUX_KEYPOINTS", "16"))
AUX_LOG_EVERY = int(os.environ.get("AUX_LOG_EVERY", "200"))
AUX_LR = float(os.environ.get("AUX_LR", "1e-4"))  # the head is new; ACT itself trains at 1e-5
NOMINAL = {"blue_cup": (8.90, 6.48), "pink_cup": (9.10, 6.48)}  # as in eval/cup_stacking_eval.py
SCALE = 0.20  # m

_TABLE = {}  # "pos": (max_index + 1, 4) tensor of target offsets, filled from the training dataset


# ---- targets: per-frame cup offsets, by global frame index ------------------------------------------
_orig_ds_init = _ld.LeRobotDataset.__init__


def _ds_init(self, *args, **kwargs):
    _orig_ds_init(self, *args, **kwargs)
    if "pos" in _TABLE:
        return
    cols = ["index"] + [f"object_position.{c}" for c in NOMINAL]
    t = self.hf_dataset.select_columns(cols).with_format("torch")[:]
    idx = t["index"].long().flatten()
    pos = torch.zeros(int(idx.max()) + 1, 4)
    for j, (c, (x0, y0)) in enumerate(NOMINAL.items()):
        p = t[f"object_position.{c}"].float()
        pos[idx, 2 * j] = (p[:, 0] - x0) / SCALE
        pos[idx, 2 * j + 1] = (p[:, 1] - y0) / SCALE
    _TABLE["pos"] = pos
    print(f"[aux-pos] targets for {len(idx)} frames, |offset| max {pos.abs().max().item() * SCALE * 100:.1f} cm",
          flush=True)


_ld.LeRobotDataset.__init__ = _ds_init


# ---- the auxiliary head ----------------------------------------------------------------------------
class CupPositionHead(nn.Module):
    def __init__(self, in_channels: int, n_cameras: int, k: int):
        super().__init__()
        self.kp = nn.Conv2d(in_channels, k, kernel_size=1)
        self.log_temp = nn.Parameter(torch.zeros(()))
        self.mlp = nn.Sequential(nn.Linear(2 * k * n_cameras, 256), nn.ReLU(), nn.Linear(256, 4))

    def keypoints(self, fmap: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fmap.shape
        att = (self.kp(fmap).flatten(2) / self.log_temp.exp()).softmax(-1)  # (B, K, h*w)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=fmap.device),
                                torch.linspace(-1, 1, w, device=fmap.device), indexing="ij")
        grid = torch.stack([xs.flatten(), ys.flatten()], -1)  # (h*w, 2)
        return (att @ grid).flatten(1)  # (B, 2K)

    def forward(self, fmaps: list[torch.Tensor]) -> torch.Tensor:
        return self.mlp(torch.cat([self.keypoints(f) for f in fmaps], -1))


_orig_init = _ma.ACTPolicy.__init__


def _policy_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    n_cams = len(self.config.image_features)
    head = CupPositionHead(512, n_cams, AUX_K)  # ResNet-18 layer4 has 512 channels
    # object.__setattr__ keeps the head out of the module tree, so it is neither saved nor loaded.
    object.__setattr__(self, "_aux_head", head)
    object.__setattr__(self, "_aux_fmaps", [])
    self.model.backbone.register_forward_hook(
        lambda m, i, o: self._aux_fmaps.append(o["feature_map"]) if self.training else None
    )
    print(f"[aux-pos] head on {n_cams} cameras, {AUX_K} keypoints each, AUX_W={AUX_W}", flush=True)


_orig_optim = _ma.ACTPolicy.get_optim_params


def _optim_params(self):
    return list(_orig_optim(self)) + [{"params": list(self._aux_head.parameters()), "lr": AUX_LR}]


_orig_forward = _ma.ACTPolicy.forward


def _forward(self, batch, *args, **kwargs):
    self._aux_fmaps.clear()
    loss, loss_dict = _orig_forward(self, batch, *args, **kwargs)
    fmaps = list(self._aux_fmaps)
    self._aux_fmaps.clear()
    if not self.training or "index" not in batch or "pos" not in _TABLE or not fmaps:
        return loss, loss_dict
    head = self._aux_head
    if next(head.parameters()).device != fmaps[0].device:
        head.to(fmaps[0].device)  # in place: the optimizer keeps the same parameter objects
    target = _TABLE["pos"][batch["index"].long().flatten().cpu()].to(fmaps[0].device)
    aux = F.l1_loss(head(fmaps), target)
    cm = aux.item() * SCALE * 100
    loss_dict["aux_pos_l1_cm"] = cm
    acc = _TABLE.setdefault("log", [0, 0.0])
    acc[0] += 1
    acc[1] += cm
    if acc[0] % AUX_LOG_EVERY == 0:  # lerobot-train's logger ignores extra loss_dict keys
        print(f"[aux-pos] step {acc[0]}: cup position error {acc[1] / AUX_LOG_EVERY:.2f} cm (L1, mean of x/y)",
              flush=True)
        acc[1] = 0.0
    return loss + AUX_W * aux, loss_dict


_ma.ACTPolicy.__init__ = _policy_init
_ma.ACTPolicy.get_optim_params = _optim_params
_ma.ACTPolicy.forward = _forward

if __name__ == "__main__":
    from lerobot.scripts.lerobot_train import main

    main()
