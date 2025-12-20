"""
步骤 5：基础功能验证脚本（生成 5 条 × 3 问题）

交付物：
- data/test/generated_test_5.jsonl

默认：
- offline=True（离线可验证模式，不依赖 OPENAI_API_KEY）
如需在线模式：
- 设置 .env 的 OPENAI_* 配置，并添加 --online
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.utils.api_client import OpenAIStyleClient, load_client_config_from_env
from src.utils.logger import setup_logging

from .concurrent import GenerateConfig, generate_jsonl, read_jsonl, write_jsonl
from .strategies.multi_stage_strategy import MultiStageStrategy


def _pick_5() -> list[dict[str, Any]]:
    """从 ReMI/MMDU processed 各取若干条凑满 5 条（混合数据集）。"""

    remi = read_jsonl("data/processed/ReMI_sample_100.jsonl")
    mmdu = read_jsonl("data/processed/MMDU_sample_100.jsonl")
    # 3 + 2 = 5
    picked = remi[:3] + mmdu[:2]
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="启用在线模式（需要 .env 有 OPENAI_API_KEY）")
    parser.add_argument("--concurrency", type=int, default=4, help="并发数（默认 4）")
    parser.add_argument("--n", type=int, default=3, help="每条生成问题数（默认 3）")
    parser.add_argument("--difficulty", type=int, default=2, help="难度等级：1/2/3（默认 2）")
    parser.add_argument("--out", type=str, default="data/test/generated_test_5.jsonl", help="输出路径")
    parser.add_argument("--log-dir", type=str, default="logs", help="日志目录")
    args = parser.parse_args()

    setup_logging(log_dir=args.log_dir, log_level="INFO", log_file="step5_test_5.log")

    # 写一个临时 input（5条）
    tmp_in = Path("data/test/_tmp_input_5.jsonl")
    tmp_in.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(tmp_in, _pick_5())

    strategy = MultiStageStrategy()

    offline = not args.online
    client: Any = None
    if args.online:
        cfg = load_client_config_from_env()
        client = OpenAIStyleClient(cfg)

    generate_jsonl(
        input_jsonl=tmp_in,
        output_jsonl=args.out,
        strategy=strategy,
        client=client,
        cfg=GenerateConfig(
            concurrency=args.concurrency,
            n_questions=args.n,
            offline=offline,
            difficulty_level=args.difficulty,
            strict=True,
        ),
    )

    # 清理临时文件
    try:
        tmp_in.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()

