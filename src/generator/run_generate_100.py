"""
步骤：在线全量生成（2×100，每条 3 题）。

输出（按用户要求固定路径）：
- ReMI：data/generated/ReMI_sample_100_generate_querys.jsonl
- MMDU：data/generated/MMDU_sample_100_generate_querys.jsonl

说明：
- 必须在线：需要 .env 配置真实 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
- 自动校验与重生成：由 concurrent.GenerateConfig.regen_attempts 控制
"""

from __future__ import annotations

import argparse

from src.utils.api_client import OpenAIStyleClient, load_client_config_from_env
from src.utils.logger import setup_logging

from .concurrent import GenerateConfig, generate_jsonl
from .strategies.multi_stage_strategy import MultiStageStrategy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=6, help="并发数（默认 6，在线更稳）")
    parser.add_argument("--n", type=int, default=3, help="每条生成问题数（默认 3）")
    parser.add_argument("--difficulty", type=int, default=2, help="难度等级：1/2/3（默认 2）")
    parser.add_argument("--regen-attempts", type=int, default=2, help="不合格自动重生成次数（默认 2）")
    parser.add_argument("--log-dir", type=str, default="logs", help="日志目录")
    args = parser.parse_args()

    setup_logging(log_dir=args.log_dir, log_level="INFO", log_file="run_generate_100.log")

    cfg = load_client_config_from_env()
    if not cfg.api_key or cfg.api_key.strip() in {"your_api_key_here", ""}:
        raise RuntimeError(
            "未配置真实 OPENAI_API_KEY，无法在线生成。请先在项目根目录 .env 中填写：\n"
            "OPENAI_API_KEY=<你的key>\nOPENAI_BASE_URL=<平台url>\nOPENAI_MODEL=<模型名>\n"
        )
    client = OpenAIStyleClient(cfg)
    strategy = MultiStageStrategy()

    generate_jsonl(
        input_jsonl="data/processed/ReMI_sample_100.jsonl",
        output_jsonl="data/generated/ReMI_sample_100_generate_querys.jsonl",
        strategy=strategy,
        client=client,
        cfg=GenerateConfig(
            concurrency=args.concurrency,
            n_questions=args.n,
            offline=False,
            difficulty_level=args.difficulty,
            strict=True,
            regen_attempts=args.regen_attempts,
        ),
    )

    generate_jsonl(
        input_jsonl="data/processed/MMDU_sample_100.jsonl",
        output_jsonl="data/generated/MMDU_sample_100_generate_querys.jsonl",
        strategy=strategy,
        client=client,
        cfg=GenerateConfig(
            concurrency=args.concurrency,
            n_questions=args.n,
            offline=False,
            difficulty_level=args.difficulty,
            strict=True,
            regen_attempts=args.regen_attempts,
        ),
    )


if __name__ == "__main__":
    main()

