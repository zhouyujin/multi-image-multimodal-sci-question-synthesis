"""
数据集适配器基类（步骤 3 使用）

设计目标：
- 统一封装“HF 全量加载 → 多图过滤 → seed=42 可复现抽样 → raw/processed jsonl 写入”流程；
- 每个数据集只需实现“如何抽取图片源与元信息”等差异部分；
- 便于后续通过新增 adapter 快速接入其他多图数据集（MIBench、Zebra-CoT 等）。
"""

from __future__ import annotations

import hashlib
import json
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


def _stable_hash(text: str) -> str:
    """生成稳定短 hash（用于 sample_id 兜底）。"""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    """
    写 jsonl 文件（UTF-8，ensure_ascii=False）。

    约束：
    - 每行一个 JSON 对象
    - 末尾换行
    """

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 jsonl 文件到内存（用于小规模校验/回放）。"""

    p = Path(path)
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


@dataclass(frozen=True)
class HFSampleRef:
    """
    指向 Hugging Face 中某条样本的引用。

    - split: train/test/...
    - index: split 内行号
    """

    split: str
    index: int


class DatasetAdapter(ABC):
    """数据集适配器抽象基类。"""

    name: str  # e.g. "ReMI" / "MMDU"

    @abstractmethod
    def load_all(self) -> list[tuple[HFSampleRef, dict[str, Any]]]:
        """
        全量加载样本，返回 (ref, sample_dict) 列表。

        注意：
        - 这里的 sample_dict 必须可被后续 `is_multi_image`/`get_images_source` 等使用；
        - 若 sample_dict 包含不可 JSON 序列化对象（如 PIL 图像），也没关系：raw 写入时会由子类负责转换。
        """

    @abstractmethod
    def is_multi_image(self, sample: dict[str, Any]) -> bool:
        """是否为多图样本（图片数 ≥ 2）。"""

    @abstractmethod
    def num_images(self, sample: dict[str, Any]) -> int:
        """返回图片数（多图场景要求 ≥2）。"""

    @abstractmethod
    def make_sample_id(self, ref: HFSampleRef, sample: dict[str, Any]) -> str:
        """生成稳定 sample_id（可复现、尽量可追溯）。"""

    @abstractmethod
    def images_source(self, sample: dict[str, Any]) -> list[Any]:
        """
        返回图片源信息（raw 用）：
        - 可以是列名/路径/URL 等；
        - 不允许包含二进制大对象（如直接塞 PIL/bytes）；
        """

    @abstractmethod
    def meta_source(self, sample: dict[str, Any]) -> dict[str, Any]:
        """返回需要保留的原始元信息（raw/processed 都会用）。"""

    def sample_multi_images(
        self,
        all_samples: list[tuple[HFSampleRef, dict[str, Any]]],
        *,
        seed: int,
        n: int,
    ) -> list[tuple[HFSampleRef, dict[str, Any]]]:
        """
        多图过滤 + seed 可复现抽样。

        规则：
        - 先过滤出多图样本（>=2）
        - 若 n > 0：再对候选集进行随机抽样 n 条
        - 若 n <= 0：返回全部候选（仍保持稳定排序，便于可复现与对比）
        """

        candidates = [(ref, s) for ref, s in all_samples if self.is_multi_image(s)]
        # 为了可复现：先按 ref 进行稳定排序
        candidates.sort(key=lambda x: (x[0].split, x[0].index))

        # n<=0：代表“取全部候选”
        if n <= 0:
            return candidates

        if len(candidates) < n:
            raise RuntimeError(
                f"{self.name} 多图样本不足：候选={len(candidates)} 需要={n}"
            )
        rng = random.Random(seed)
        picked = rng.sample(candidates, n)
        # 再排序保证输出稳定（不同机器/并发下也一致）
        picked.sort(key=lambda x: (x[0].split, x[0].index))
        return picked

    def build_raw_record(
        self, ref: HFSampleRef, sample: dict[str, Any]
    ) -> dict[str, Any]:
        """构建 raw 记录（可追溯，不含图片二进制）。"""

        sid = self.make_sample_id(ref, sample)
        return {
            "dataset": self.name,
            "sample_id": sid,
            "hf": {"split": ref.split, "index": ref.index},
            "num_images": self.num_images(sample),
            "images_source": self.images_source(sample),
            "meta_source": self.meta_source(sample),
        }

    def build_processed_record(self, raw: dict[str, Any]) -> dict[str, Any]:
        """
        构建 processed 记录（题目要求的待合成格式）。

        约束：
        - 必须包含 images（项目内相对路径列表）与 meta（原始元信息）
        - 本步骤暂不落盘图片，只生成“目标路径”；步骤 4 负责真正归档图片并修正路径。
        """

        dataset = raw["dataset"]
        sample_id = raw["sample_id"]
        n_images = int(raw["num_images"])

        images = [
            f"data/images/{dataset}/{sample_id}/img_{i:02d}.png" for i in range(1, n_images + 1)
        ]
        meta = {
            "dataset": dataset,
            "sample_id": sample_id,
            "hf": raw.get("hf", {}),
            "meta_source": raw.get("meta_source", {}),
            # 记录可复现关键信息（后续也会在生成阶段记录策略版本等）
            "note": "processed 仅生成目标图片路径；实际图片文件将在步骤4归档到 data/images/",
        }
        return {"images": images, "meta": meta}


def default_sample_id(
    dataset: str, ref: HFSampleRef, sample: dict[str, Any], *, prefer_keys: list[str]
) -> str:
    """
    通用 sample_id 生成器：
    - 优先从 sample 中取某些字段作为“原始 id”；
    - 否则用 (split,index)+question 等字段做 hash 兜底。
    """

    for k in prefer_keys:
        v = sample.get(k)
        if v is None:
            continue
        return f"{dataset}_{ref.split}_{v}"

    hint = ""
    for k in ["question", "id", "set"]:
        if k in sample and sample[k] is not None:
            hint += f"|{k}={str(sample[k])[:80]}"
    return f"{dataset}_{ref.split}_{ref.index}_{_stable_hash(hint)}"

