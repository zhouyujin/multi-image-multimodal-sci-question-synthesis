"""
ReMI 数据集适配器（步骤 3 交付）

HF 数据集：
 - https://huggingface.co/datasets/mehrankazemi/ReMI

数据特点（已实测）：
- 多图并不是一个 list 字段，而是多个独立列：image_1 ... image_6（类型为 datasets.Image，decode=True 后为 PIL.Image）
- 需要统计非空 image_i 的数量作为 num_images
"""

from __future__ import annotations

from typing import Any

from datasets import Image, load_dataset

from .base_adapter import DatasetAdapter, HFSampleRef, default_sample_id


class ReMIAdapter(DatasetAdapter):
    """ReMI 适配器实现。"""

    name = "ReMI"

    def __init__(self) -> None:
        self.repo_id = "mehrankazemi/ReMI"
        self.image_fields = [f"image_{i}" for i in range(1, 7)]

    def load_all(self) -> list[tuple[HFSampleRef, dict[str, Any]]]:
        """
        全量加载 ReMI（train + test）。

        注意：
        - ReMI 的 train 很小（26），test 较大（2600），必须合并以满足抽样 100 条。
        - 为避免 OOM：这里不保留 PIL 图片对象，只保留“哪些 image_i 非空”的字段列表。
        """

        out: list[tuple[HFSampleRef, dict[str, Any]]] = []
        ds = load_dataset(self.repo_id)
        for split_name, split in ds.items():
            # 关键：禁止 decode 成 PIL，避免加载大量图片进内存
            for col in self.image_fields:
                split = split.cast_column(col, Image(decode=False))

            for i in range(len(split)):
                row = split[i]
                present = [f for f in self.image_fields if row.get(f) is not None]
                # 仅保留必要的非图片字段 + 非空图片列清单
                out.append(
                    (
                        HFSampleRef(split=split_name, index=i),
                        {
                            "task": row.get("task"),
                            "question": row.get("question"),
                            "label": row.get("label"),
                            "_image_fields": present,
                        },
                    )
                )
        return out

    def _non_null_image_fields(self, sample: dict[str, Any]) -> list[str]:
        # load_all 已预计算
        return list(sample.get("_image_fields") or [])

    def num_images(self, sample: dict[str, Any]) -> int:
        return len(self._non_null_image_fields(sample))

    def is_multi_image(self, sample: dict[str, Any]) -> bool:
        return self.num_images(sample) >= 2

    def make_sample_id(self, ref: HFSampleRef, sample: dict[str, Any]) -> str:
        # ReMI 原始数据没有显式 id 字段，使用 split/index + question hash 兜底
        return default_sample_id(self.name, ref, sample, prefer_keys=[])

    def images_source(self, sample: dict[str, Any]) -> list[Any]:
        """
        raw 中存“图片来源描述”，不存 PIL 二进制。
        """

        fields = self._non_null_image_fields(sample)
        return [{"type": "hf_column", "column": f} for f in fields]

    def meta_source(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        保留题目文档示例里提到的字段：task/question/label；
        也可额外保留其他非图片字段（此处 ReMI 只有这三项非图片字段）。
        """

        return {
            "task": sample.get("task"),
            "question": sample.get("question"),
            "label": sample.get("label"),
        }


def get_adapter() -> ReMIAdapter:
    """适配器工厂（便于注册/按配置创建）。"""

    return ReMIAdapter()

