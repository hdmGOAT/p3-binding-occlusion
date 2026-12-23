"""Shared helpers: video loading, wall-token masks and external paths.

Environment variables:
    VJEPA2_ROOT  clone of https://github.com/facebookresearch/vjepa2 (for src.hub.backbones); default ../vjepa2
    CUT3R_ROOT   clone of https://github.com/CUT3R/CUT3R with src/cut3r_224_linear_4.pth; default ../CUT3R
    DATA_ROOT    where out/pair_v1 and out/cross_v1 live; default: this repository
"""
import os
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "kubric"))
import geometry  # noqa: E402

VJEPA2_ROOT = pathlib.Path(os.environ.get("VJEPA2_ROOT", REPO.parent / "vjepa2")).resolve()
CUT3R_ROOT = pathlib.Path(os.environ.get("CUT3R_ROOT", REPO.parent / "CUT3R")).resolve()
DATA_ROOT = pathlib.Path(os.environ.get("DATA_ROOT", REPO)).resolve()

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HEIGHT = 1.5  # wall height (2 * WALL_HALF_H in the scene scripts)


def load_video(d, res):
    """(3, T, res, res) ImageNet-normalised float tensor from rgba_*.png frames in directory d."""
    files = sorted(d.glob("rgba_*.png"))
    x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    x = torch.from_numpy(x).permute(3, 0, 1, 2).float() / 255.0
    if res != x.shape[-1]:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    return (x - torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)


def wall_tokens(cx, w, res, G, patch=16):
    """(G, G) bool: patches whose centre falls in the projected box of a wall centred at x = cx."""
    y = -geometry.OCC_HALF_DEPTH
    pts = np.array([[cx - w / 2, y, 0.0], [cx + w / 2, y, 0.0], [cx - w / 2, y, HEIGHT], [cx + w / 2, y, HEIGHT]])
    px = geometry.project(pts, res)
    cen = (np.arange(G) + 0.5) * patch
    cm = (cen >= px[:, 0].min()) & (cen <= px[:, 0].max())
    rm = (cen >= px[:, 1].min()) & (cen <= px[:, 1].max())
    return torch.from_numpy(rm[:, None] & cm[None, :])
