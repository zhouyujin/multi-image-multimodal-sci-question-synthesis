"""
离线“自研模型”所用的跨图可验证特征抽取。

说明：
- 这些特征来自图片像素本身，可复算，因此可以作为“科学可验证”的证据来源；
- 后续可在扩展点接入 OCR/边缘检测/结构解析等更强特征（不影响策略接口）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImgFeat:
    idx: int  # 1-based
    path: str
    width: int
    height: int
    area_px: int
    mean_luma: float
    std_luma: float
    entropy: float
    edge_density: float


def _entropy_from_luma(luma: np.ndarray) -> float:
    hist, _ = np.histogram(luma, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    return float(-(hist * np.log2(hist)).sum())


def _edge_density(luma: np.ndarray) -> float:
    """
    用简单梯度近似边缘密度：mean(|dx|+|dy|) / 255。
    """

    dx = np.abs(np.diff(luma, axis=1))
    dy = np.abs(np.diff(luma, axis=0))
    # 对齐形状
    dx_m = dx.mean() if dx.size else 0.0
    dy_m = dy.mean() if dy.size else 0.0
    return float((dx_m + dy_m) / 255.0)


def extract_features(images: list[str]) -> list[ImgFeat]:
    feats: list[ImgFeat] = []
    for i, p in enumerate(images, start=1):
        img = Image.open(p).convert("RGB")
        arr = np.asarray(img).astype(np.float32)
        luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        mean = float(luma.mean())
        std = float(luma.std())
        ent = _entropy_from_luma(luma)
        ed = _edge_density(luma)
        feats.append(
            ImgFeat(
                idx=i,
                path=p,
                width=img.width,
                height=img.height,
                area_px=int(img.width * img.height),
                mean_luma=mean,
                std_luma=std,
                entropy=ent,
                edge_density=ed,
            )
        )
    return feats


def fmt(x: float, ndigits: int = 2) -> str:
    if math.isfinite(x):
        return f"{x:.{ndigits}f}"
    return str(x)

