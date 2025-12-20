"""
图片归档模块（步骤 4 交付）

目标：
- 将数据加载阶段生成的 raw/processed 数据中的图片“落盘归档”到 data/images/<dataset>/<sample_id>/；
- 确保 processed 的 images 字段指向的文件真实存在；
- 支持多数据集图片来源差异：
  - ReMI：HF datasets.Image 多列（image_1..image_6）
  - MMDU：HF 仓库提供 zip（mmdu_pics.zip），需从 zip 内按需提取图片
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image as PILImage
from datasets import Image as HFImage, load_dataset

from .zip_pipeline import HFZipSpec, ZipPipelineError, download_hf_zip, read_member_bytes, validate_members_exist, save_image_bytes_as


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
    zip_filename: str = "mmdu_pics.zip",
    save_format: str = "PNG",
) -> ArchiveResult:
    """
    根据 MMDU raw 文件归档图片。

    raw 结构（每行）关键字段：
    - images_source: [{"type":"hf_file","repo_id":"laolao77/MMDU","path":"mmdu_pics/xxx.jpg"}, ...]
    - sample_id
    """

    raw = read_jsonl(raw_jsonl)
    images_root = Path(images_root)

    # 约定：images_source 中每个元素携带 repo_id 与 zip 内 member path（mmdu_pics/xxx.jpg）
    # 由于该数据集仓库不提供逐文件图片，只提供 zip，因此这里统一走 zip 提取逻辑。
    if not raw:
        return ArchiveResult(dataset="MMDU", samples=0, images=0, output_dir=str(images_root / "MMDU"))

    repo_id = (raw[0].get("images_source") or [{}])[0].get("repo_id", "laolao77/MMDU")
    zip_spec = HFZipSpec(repo_id=repo_id, repo_type="dataset", filename=zip_filename)
    zip_asset = download_hf_zip(zip_spec)

    # 收集所有需要的 member
    needed_members: list[str] = []
    for rec in raw:
        for src in rec.get("images_source") or []:
            p = src.get("path")
            if isinstance(p, str) and p:
                needed_members.append(p)

    missing = validate_members_exist(zip_asset.local_path, needed_members)
    if missing:
        # 提示前若干条，便于排查
        head = "\n".join(missing[:20])
        raise ZipPipelineError(
            f"MMDU 图片 zip 缺少所需成员：missing={len(missing)}\n示例：\n{head}"
        )

    total_images = 0
    ext = "png" if save_format.upper() == "PNG" else save_format.lower()

    for rec in raw:
        sid = rec["sample_id"]
        out_dir = images_root / "MMDU" / sid
        ensure_dir(out_dir)

        sources = rec["images_source"]
        for i, src in enumerate(sources, start=1):
            member = src["path"]
            img_bytes = read_member_bytes(zip_asset.local_path, member)
            out_path = out_dir / f"img_{i:02d}.{ext}"
            save_image_bytes_as(img_bytes, out_path=out_path, format=save_format)
            total_images += 1

    return ArchiveResult(
        dataset="MMDU",
        samples=len(raw),
        images=total_images,
        output_dir=str(images_root / "MMDU"),
    )


def rewrite_processed_images_paths(
    *,
    raw_jsonl: str | Path,
    processed_jsonl: str | Path,
    dataset: str,
    images_root: str | Path = "data/images",
    ext: str = "png",
) -> None:
    """
    将 processed jsonl 的 images 字段重写为“与实际归档文件一致”的项目内相对路径。

    说明：
    - 由于不同数据集可选择保存 png/jpg，因此需要在步骤 4 对 processed 的 images 路径进行最终修正；
    - 按 sample_id 关联 raw 与 processed，保证顺序一致；
    """

    raw = read_jsonl(raw_jsonl)
    processed = read_jsonl(processed_jsonl)

    # sample_id -> num_images
    num_map: dict[str, int] = {r["sample_id"]: int(r["num_images"]) for r in raw}

    out: list[dict[str, Any]] = []
    for rec in processed:
        meta = rec.get("meta") or {}
        sid = meta.get("sample_id")
        if not sid or sid not in num_map:
            # 兜底：保持原样
            out.append(rec)
            continue
        n = num_map[sid]
        rec["images"] = [
            f"data/images/{dataset}/{sid}/img_{i:02d}.{ext}" for i in range(1, n + 1)
        ]
        out.append(rec)

    # 覆盖写回
    p = Path(processed_jsonl)
    with p.open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")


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

