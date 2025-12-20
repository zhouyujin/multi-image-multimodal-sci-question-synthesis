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


def _pick_5(*, offline: bool) -> list[dict[str, Any]]:
    """
    选择 5 条样本用于步骤 5 验证。

    - offline=True：优先选择 **带 meta.label 的样本**，保证“标准答案可验证”
      （当前业务语义离线策略依赖 label；MMDU 多为开放对话型样本，通常无 label）
    - offline=False（在线）：可混合 ReMI/MMDU
    """

    remi = read_jsonl("data/processed/ReMI_sample_100.jsonl")
    mmdu = read_jsonl("data/processed/MMDU_sample_100.jsonl")

    if offline:
        # 仅用 ReMI，并过滤出 label 非空的样本（保证可验收）
        candidates: list[dict[str, Any]] = []
        for r in remi:
            meta = r.get("meta") or {}
            meta_source = meta.get("meta_source") or {}
            label = meta_source.get("label") if isinstance(meta_source, dict) else meta.get("label")
            if label is None or str(label).strip() == "":
                continue
            candidates.append(r)

        # 为了更贴近评审示例，优先挑一条 Charts（若存在），再补齐其它任务
        picked: list[dict[str, Any]] = []
        for r in candidates:
            meta = r.get("meta") or {}
            ms = meta.get("meta_source") or {}
            task = (ms.get("task") if isinstance(ms, dict) else "") or ""
            if str(task).strip() == "Charts":
                picked.append(r)
                break

        for r in candidates:
            if r in picked:
                continue
            picked.append(r)
            if len(picked) >= 5:
                break
        return picked

    # 在线模式：3 + 2 = 5
    return remi[:3] + mmdu[:2]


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

    offline = not args.online

    # 写一个临时 input（5条）
    tmp_in = Path("data/test/_tmp_input_5.jsonl")
    tmp_in.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(tmp_in, _pick_5(offline=offline))

    strategy = MultiStageStrategy()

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

