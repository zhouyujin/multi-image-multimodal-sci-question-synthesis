"""
步骤 4：图片归档主脚本

功能：
- 读取 data/raw/*.jsonl（抽样后的原始数据）
- 下载/导出图片到 data/images/<dataset>/<sample_id>/img_XX.png
- 校验 processed jsonl 中 images 路径均存在
- 生成路径验证清单 docs/图片路径验证清单.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.logger import get_logger, setup_logging

from .archive import (
    archive_mmdu_from_raw,
    archive_remi_from_raw,
    rewrite_processed_images_paths,
    validate_processed_images_exist,
)


logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--images-root",
        type=str,
        default="data/images",
        help="图片归档根目录（默认 data/images）",
    )
    parser.add_argument(
        "--remi-raw",
        type=str,
        default="data/raw/ReMI_raw_100.jsonl",
        help="ReMI raw jsonl 路径（默认 data/raw/ReMI_raw_100.jsonl）",
    )
    parser.add_argument(
        "--mmdu-raw",
        type=str,
        default="data/raw/MMDU_raw_100.jsonl",
        help="MMDU raw jsonl 路径（默认 data/raw/MMDU_raw_100.jsonl）",
    )
    parser.add_argument(
        "--remi-processed",
        type=str,
        default="data/processed/ReMI_sample_100.jsonl",
        help="ReMI processed jsonl 路径（默认 data/processed/ReMI_sample_100.jsonl）",
    )
    parser.add_argument(
        "--mmdu-processed",
        type=str,
        default="data/processed/MMDU_sample_100.jsonl",
        help="MMDU processed jsonl 路径（默认 data/processed/MMDU_sample_100.jsonl）",
    )
    parser.add_argument("--log-dir", type=str, default="logs", help="日志目录（默认 logs）")
    parser.add_argument(
        "--report-path",
        type=str,
        default="docs/图片路径验证清单.md",
        help="验证报告输出路径（默认 docs/图片路径验证清单.md）",
    )
    args = parser.parse_args()

    setup_logging(log_dir=args.log_dir, log_level="INFO", log_file="step4_image_archive.log")

    images_root = args.images_root

    logger.info("开始归档 ReMI 图片：raw=%s", args.remi_raw)
    remi_res = archive_remi_from_raw(raw_jsonl=args.remi_raw, images_root=images_root)

    logger.info("开始归档 MMDU 图片：raw=%s", args.mmdu_raw)
    # MMDU 走 zip 提取；默认保存为 png（与 processed 默认路径一致）
    mmdu_res = archive_mmdu_from_raw(raw_jsonl=args.mmdu_raw, images_root=images_root, save_format="PNG")

    # 最终修正 processed 的 images 路径（ReMI/MMDU 均可重写，保证与实际文件一致）
    rewrite_processed_images_paths(
        raw_jsonl=args.remi_raw,
        processed_jsonl=args.remi_processed,
        dataset="ReMI",
        images_root=images_root,
        ext="png",
    )
    rewrite_processed_images_paths(
        raw_jsonl=args.mmdu_raw,
        processed_jsonl=args.mmdu_processed,
        dataset="MMDU",
        images_root=images_root,
        ext="png",
    )

    # 校验 processed 路径存在性
    remi_total, remi_missing = validate_processed_images_exist(args.remi_processed)
    mmdu_total, mmdu_missing = validate_processed_images_exist(args.mmdu_processed)

    report = Path(args.report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "\n".join(
            [
                "# 图片路径验证清单（步骤 4 交付）",
                "",
                "本清单用于验证：processed jsonl 中 `images` 字段的每一个路径都能在项目内找到对应图片文件。",
                "",
                "## 1. 归档统计",
                f"- ReMI：samples={remi_res.samples} images={remi_res.images} output_dir=`{remi_res.output_dir}`",
                f"- MMDU：samples={mmdu_res.samples} images={mmdu_res.images} output_dir=`{mmdu_res.output_dir}`",
                "",
                "## 2. 路径存在性校验（processed → 文件系统）",
                f"- ReMI processed 路径总数：{remi_total}；缺失：{len(remi_missing)}",
                f"- MMDU processed 路径总数：{mmdu_total}；缺失：{len(mmdu_missing)}",
                "",
                "### 2.1 ReMI 缺失路径（最多展示前 200 条）",
                *(remi_missing if remi_missing else ["（无）"]),
                "",
                "### 2.2 MMDU 缺失路径（最多展示前 200 条）",
                *(mmdu_missing if mmdu_missing else ["（无）"]),
                "",
                "## 3. 运行命令（可复现）",
                "```bash",
                "python3 -m src.image.step4_archive_images \\",
                "  --remi-raw data/raw/ReMI_raw_100.jsonl \\",
                "  --mmdu-raw data/raw/MMDU_raw_100.jsonl \\",
                "  --remi-processed data/processed/ReMI_sample_100.jsonl \\",
                "  --mmdu-processed data/processed/MMDU_sample_100.jsonl",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    if remi_missing or mmdu_missing:
        raise SystemExit("存在缺失图片路径，请检查 logs/step4_image_archive.log 与报告。")

    logger.info("步骤4完成：报告=%s", report)


if __name__ == "__main__":
    main()

