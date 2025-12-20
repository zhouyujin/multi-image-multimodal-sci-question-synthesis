"""
图片归档模块（步骤 4 交付）

目标：
- 将数据加载阶段生成的 raw/processed 数据中的图片“落盘归档”到 data/images/<dataset>/<sample_id>/；
- 确保 processed 的 images 字段指向的文件真实存在；
- 处理两类来源：
  - ReMI：HF datasets.Image 多列（image_1..image_6）
  - MMDU：HF 仓库内文件路径（mmdu_pics/xxx.jpg）

约束：
- 统一保存为 PNG：img_01.png, img_02.png, ...
- 严格保持顺序：raw.images_source 的顺序 == processed.images 的顺序
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image as PILImage
from datasets import Image as HFImage, load_dataset
from huggingface_hub import hf_hub_download


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 jsonl 文件到内存（步骤 4 数据量较小，允许一次性读取）。"""

    p = Path(path)
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_as_png(img: PILImage.Image, out_path: Path) -> None:
    """
    将 PIL 图片保存为 PNG。

    - 统一转换为 RGB/RGBA，避免某些模式保存失败；
    - 覆盖写入（允许重复运行，便于断点续跑）。
    """

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    img.save(out_path, format="PNG")


@dataclass(frozen=True)
class ArchiveResult:
    dataset: str
    samples: int
    images: int
    output_dir: str


def archive_remi_from_raw(
    *,
    raw_jsonl: str | Path,
    images_root: str | Path = "data/images",
) -> ArchiveResult:
    """
    根据 ReMI raw 文件归档图片。

    raw 结构（每行）关键字段：
    - hf.split / hf.index
    - images_source: [{"type":"hf_column","column":"image_1"}, ...]
    - sample_id
    """

    raw = read_jsonl(raw_jsonl)

    # 一次性加载数据集（图片在访问 row[col] 时才 decode；不会一次性把全部图片读入内存）
    ds = load_dataset("mehrankazemi/ReMI")
    for split_name in ds.keys():
        split = ds[split_name]
        for col in [f"image_{i}" for i in range(1, 7)]:
            split = split.cast_column(col, HFImage(decode=True))
        ds[split_name] = split

    images_root = Path(images_root)
    total_images = 0
    for rec in raw:
        sid = rec["sample_id"]
        hf = rec["hf"]
        split = hf["split"]
        index = int(hf["index"])
        row = ds[split][index]

        cols = [x["column"] for x in rec["images_source"]]
        out_dir = images_root / "ReMI" / sid
        ensure_dir(out_dir)

        for i, col in enumerate(cols, start=1):
            img = row.get(col)
            if img is None:
                raise RuntimeError(f"ReMI 图片缺失：sample_id={sid} col={col}")
            out_path = out_dir / f"img_{i:02d}.png"
            save_as_png(img, out_path)
            total_images += 1

    return ArchiveResult(dataset="ReMI", samples=len(raw), images=total_images, output_dir=str(images_root / "ReMI"))


def archive_mmdu_from_raw(
    *,
    raw_jsonl: str | Path,
    images_root: str | Path = "data/images",
) -> ArchiveResult:
    """
    根据 MMDU raw 文件归档图片。

    raw 结构（每行）关键字段：
    - images_source: [{"type":"hf_file","repo_id":"laolao77/MMDU","path":"mmdu_pics/xxx.jpg"}, ...]
    - sample_id
    """

    raw = read_jsonl(raw_jsonl)
    images_root = Path(images_root)
    total_images = 0

    for rec in raw:
        sid = rec["sample_id"]
        out_dir = images_root / "MMDU" / sid
        ensure_dir(out_dir)

        sources = rec["images_source"]
        for i, src in enumerate(sources, start=1):
            repo_id = src["repo_id"]
            file_path = src["path"]
            # 下载到 HF cache
            # 注意：MMDU 是 Hugging Face「数据集仓库」，必须指定 repo_type="dataset"
            local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=file_path)
            img = PILImage.open(local_path)
            out_path = out_dir / f"img_{i:02d}.png"
            save_as_png(img, out_path)
            total_images += 1

    return ArchiveResult(dataset="MMDU", samples=len(raw), images=total_images, output_dir=str(images_root / "MMDU"))


def iter_processed_image_paths(processed_jsonl: str | Path) -> Iterable[str]:
    """遍历 processed jsonl 中所有 images 路径（字符串）。"""

    for rec in read_jsonl(processed_jsonl):
        for p in rec.get("images", []) or []:
            yield p


def validate_processed_images_exist(processed_jsonl: str | Path) -> tuple[int, list[str]]:
    """
    校验 processed jsonl 里的每个 images 路径都存在。

    返回：
    - total_paths: 总路径数量
    - missing: 缺失路径列表（最多收集前 200 个，避免过大）
    """

    missing: list[str] = []
    total = 0
    for p in iter_processed_image_paths(processed_jsonl):
        total += 1
        if not Path(p).exists():
            if len(missing) < 200:
                missing.append(p)
    return total, missing

