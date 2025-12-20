"""
步骤 3：数据加载主脚本（可复现）

功能：
- 从 Hugging Face 官方数据集加载 ReMI / MMDU 原始数据；
- 过滤多图样本（>=2）；
- 固定 seed=42 抽样各 100 条（默认）；
- 可选：不抽样，直接使用“全量多图候选数据”（--all）；
- 输出：
  - data/raw/ReMI_raw_100.jsonl
  - data/raw/MMDU_raw_100.jsonl
  - data/processed/ReMI_sample_100.jsonl
  - data/processed/MMDU_sample_100.jsonl
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger, setup_logging

from .base_adapter import DatasetAdapter, read_jsonl, write_jsonl
from .mmdu_adapter import MMDUAdapter
from .remi_adapter import ReMIAdapter


logger = get_logger(__name__)


def _build_one(
    adapter: DatasetAdapter,
    *,
    seed: int,
    n: int,
    raw_path: Path,
    processed_path: Path,
) -> dict[str, Any]:
    """为单个数据集生成 raw/processed 文件，并返回统计信息。"""

    all_samples = adapter.load_all()
    total = len(all_samples)
    multi = sum(1 for _, s in all_samples if adapter.is_multi_image(s))

    picked = adapter.sample_multi_images(all_samples, seed=seed, n=n)
    raw_records = [adapter.build_raw_record(ref, sample) for ref, sample in picked]
    processed_records = [adapter.build_processed_record(r) for r in raw_records]

    write_jsonl(raw_path, raw_records)
    write_jsonl(processed_path, processed_records)

    # 读回做一次强校验（确保 JSON 语法无误）
    raw_back = read_jsonl(raw_path)
    processed_back = read_jsonl(processed_path)

    # 基础字段校验
    expected = n if n > 0 else len(picked)
    assert len(raw_back) == expected, f"{adapter.name} raw 行数不等于 {expected}"
    assert len(processed_back) == expected, f"{adapter.name} processed 行数不等于 {expected}"
    for rec in processed_back:
        assert isinstance(rec.get("images"), list) and len(rec["images"]) >= 2
        assert isinstance(rec.get("meta"), dict)

    return {
        "dataset": adapter.name,
        "total_loaded": total,
        "multi_image_candidates": multi,
        "sampled": expected,
        "seed": seed,
        "raw_path": str(raw_path),
        "processed_path": str(processed_path),
        "example_raw": raw_records[0],
        "example_processed": processed_records[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument(
        "--n", type=int, default=100, help="每个数据集抽样数量（默认 100）；当 --all 启用时忽略"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="不抽样，直接使用全量多图候选数据（每个数据集输出 *_all.jsonl）",
    )
    parser.add_argument("--out-dir", type=str, default="data", help="输出数据根目录（默认 data/）")
    parser.add_argument("--log-dir", type=str, default="logs", help="日志目录（默认 logs/）")
    args = parser.parse_args()

    setup_logging(log_dir=args.log_dir, log_level="INFO", log_file="step3_data_loading.log")

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    processed_dir = out_dir / "processed"

    remi = ReMIAdapter()
    mmdu = MMDUAdapter()

    suffix = "all" if args.all else str(args.n)
    n = 0 if args.all else args.n

    stats = []
    stats.append(
        _build_one(
            remi,
            seed=args.seed,
            n=n,
            raw_path=raw_dir / f"ReMI_raw_{suffix}.jsonl",
            processed_path=processed_dir / f"ReMI_sample_{suffix}.jsonl",
        )
    )
    stats.append(
        _build_one(
            mmdu,
            seed=args.seed,
            n=n,
            raw_path=raw_dir / f"MMDU_raw_{suffix}.jsonl",
            processed_path=processed_dir / f"MMDU_sample_{suffix}.jsonl",
        )
    )

    logger.info("步骤3完成，统计信息：%s", stats)


if __name__ == "__main__":
    main()

