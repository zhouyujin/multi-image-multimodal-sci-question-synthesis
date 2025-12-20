"""
MMDU 数据集适配器（步骤 3 交付）

HF 数据集：
 - https://huggingface.co/datasets/laolao77/MMDU

数据特点（已实测）：
- 样本包含：
  - conversations: 多轮对话
  - id: int
  - set: string（子集标识）
  - image: Sequence[string]，每个元素形如 "/mmdu_pics/xxx.jpg"

注意：
- 该数据集的图片字段不是 datasets.Image 类型，需要在步骤 4 使用 huggingface_hub 下载对应文件并归档。
"""

from __future__ import annotations

from typing import Any

from datasets import load_dataset

from .base_adapter import DatasetAdapter, HFSampleRef, default_sample_id


class MMDUAdapter(DatasetAdapter):
    """MMDU 适配器实现。"""

    name = "MMDU"

    def __init__(self) -> None:
        self.repo_id = "laolao77/MMDU"

    def load_all(self) -> list[tuple[HFSampleRef, dict[str, Any]]]:
        """全量加载 MMDU（当前只有 train split）。"""

        out: list[tuple[HFSampleRef, dict[str, Any]]] = []
        ds = load_dataset(self.repo_id)
        split_name = "train"
        split = ds[split_name]
        for i in range(len(split)):
            out.append((HFSampleRef(split=split_name, index=i), split[i]))
        return out

    def num_images(self, sample: dict[str, Any]) -> int:
        imgs = sample.get("image") or []
        return len(imgs)

    def is_multi_image(self, sample: dict[str, Any]) -> bool:
        return self.num_images(sample) >= 2

    def make_sample_id(self, ref: HFSampleRef, sample: dict[str, Any]) -> str:
        # 优先使用 MMDU 自带 id
        return default_sample_id(self.name, ref, sample, prefer_keys=["id"])

    def images_source(self, sample: dict[str, Any]) -> list[Any]:
        """
        raw 中存“图片路径引用”（HF 仓库内相对路径）。
        例："/mmdu_pics/xxx.jpg" → "mmdu_pics/xxx.jpg"
        """

        imgs = sample.get("image") or []
        out: list[Any] = []
        for p in imgs:
            if not isinstance(p, str):
                continue
            out.append(
                {
                    "type": "hf_file",
                    "repo_id": self.repo_id,
                    "path": p.lstrip("/"),
                }
            )
        return out

    def meta_source(self, sample: dict[str, Any]) -> dict[str, Any]:
        """保留对话与基本字段（不包含图片二进制）。"""

        return {
            "id": sample.get("id"),
            "set": sample.get("set"),
            "conversations": sample.get("conversations"),
        }


def get_adapter() -> MMDUAdapter:
    """适配器工厂（便于注册/按配置创建）。"""

    return MMDUAdapter()

