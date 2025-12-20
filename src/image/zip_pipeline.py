"""
通用 Zip 图片提取流水线（步骤 4：抽象核心逻辑）

封装流程：
1) 下载压缩包（支持 Hugging Face 数据集仓库 repo_type="dataset"）；
2) 校验：zip 文件合法、包含必要成员；
3) “按需读取”压缩包内成员（不全量解压）；
4) 按数据关联提取图片并归档到 data/images/<dataset>/<sample_id>/；

设计原则：
- 可复用：不同数据集只要提供“zip 来源 + 需要的 member path 列表”，即可复用该管线；
- 高效：不做全量解压，避免磁盘占用与耗时；
- 可复现：输入 member 列表的顺序即输出 img_XX 的顺序。
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from huggingface_hub import hf_hub_download
from PIL import Image as PILImage


class ZipPipelineError(RuntimeError):
    """Zip 图片提取流水线错误。"""


@dataclass(frozen=True)
class HFZipSpec:
    """Hugging Face 上的 zip 资源定义。"""

    repo_id: str
    repo_type: str  # "dataset" / "model"
    filename: str  # e.g. "mmdu_pics.zip"
    revision: Optional[str] = None


@dataclass(frozen=True)
class ZipAsset:
    """本地 zip 资源（已下载）。"""

    local_path: str
    sha256_16: str
    member_count: int


def download_hf_zip(spec: HFZipSpec) -> ZipAsset:
    """从 HF 下载 zip 到缓存，并做基础校验。"""

    local_path = hf_hub_download(
        repo_id=spec.repo_id,
        repo_type=spec.repo_type,
        filename=spec.filename,
        revision=spec.revision,
    )
    p = Path(local_path)
    if not p.exists():
        raise ZipPipelineError(f"zip 下载失败：{local_path}")
    if not zipfile.is_zipfile(p):
        raise ZipPipelineError(f"文件不是合法 zip：{local_path}")

    # 计算短 hash（用于报告/排查；不作为强校验）
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    sha256_16 = h.hexdigest()[:16]

    with zipfile.ZipFile(p, "r") as z:
        member_count = len(z.namelist())

    return ZipAsset(local_path=str(p), sha256_16=sha256_16, member_count=member_count)


def validate_members_exist(zip_path: str | Path, members: Iterable[str]) -> list[str]:
    """校验 zip 内是否包含所需成员；返回缺失列表。"""

    p = Path(zip_path)
    with zipfile.ZipFile(p, "r") as z:
        names = set(z.namelist())
    missing = [m for m in members if m not in names]
    return missing


def read_member_bytes(zip_path: str | Path, member: str) -> bytes:
    """读取 zip 内某个 member 的原始 bytes。"""

    with zipfile.ZipFile(Path(zip_path), "r") as z:
        with z.open(member, "r") as f:
            return f.read()


def save_image_bytes_as(
    img_bytes: bytes,
    *,
    out_path: str | Path,
    format: str = "PNG",
) -> None:
    """
    将图片 bytes 解码后保存为指定格式。

    - 默认保存为 PNG（可控）；
    - 若原图是 JPEG/PNG 等，PIL 会自动识别；
    """

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = PILImage.open(io.BytesIO(img_bytes))
    if format.upper() == "PNG":
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
    img.save(out, format=format.upper())

