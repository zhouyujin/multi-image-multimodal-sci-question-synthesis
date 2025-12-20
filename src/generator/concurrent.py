"""
并发生成模块（步骤 5 交付）

要求对齐：
- 支持多线程/多进程并发（此处默认使用线程池，适合 I/O 型 API 调用）；
- 支持自定义并发数、每条问题数；
- 失败处理：捕获异常并记录到 meta（不中断整体流程，可选 strict 模式）。
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from src.utils.logger import get_logger

from .strategies.base_strategy import BaseStrategy, StrategyContext
from .validators.output_validators import OutputValidationConfig, validate_record_output


logger = get_logger(__name__)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")


@dataclass(frozen=True)
class GenerateConfig:
    concurrency: int = 8
    n_questions: int = 3
    offline: bool = False
    difficulty_level: int = 2
    limit: Optional[int] = None  # 仅用于测试：限制处理条数
    strict: bool = False  # strict=True：遇到错误直接抛出
    regen_attempts: int = 2  # 自动重生成次数（总尝试=1+regen_attempts）


def _one(
    record: dict[str, Any],
    *,
    strategy: BaseStrategy,
    ctx: StrategyContext,
    client: Any,
    vcfg: OutputValidationConfig,
    regen_attempts: int,
) -> dict[str, Any]:
    """
    处理单条 record：增加 querys 字段并返回。
    """

    out = dict(record)
    meta = out.get("meta") or {}
    last_err: Optional[Exception] = None
    total_attempts = 1 + int(max(0, regen_attempts))

    for attempt in range(total_attempts):
        try:
            querys = strategy.generate(out, ctx=ctx, client=client)
            out["querys"] = querys
            meta["generator"] = {
                "strategy": {"name": strategy.name, "version": strategy.version},
                "offline": ctx.offline,
                "n_questions": ctx.n_questions,
                "attempt": attempt + 1,
                "max_attempts": total_attempts,
            }
            out["meta"] = meta

            # 在线/离线都做格式校验；在线强制多图引用（vcfg 默认）
            validate_record_output(out, cfg=vcfg)
            return out
        except Exception as e:  # noqa: BLE001（并发任务需要捕获异常）
            last_err = e
            out["querys"] = []
            meta["generator_error"] = str(e)
            out["meta"] = meta
            continue

    # 尝试耗尽仍失败
    if ctx.offline:
        logger.exception("离线生成失败（尝试耗尽）：%s", last_err)
    else:
        logger.warning("在线生成失败（尝试耗尽）：%s", last_err)
    return out


def generate_jsonl(
    *,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    strategy: BaseStrategy,
    client: Any,
    cfg: GenerateConfig,
) -> list[dict[str, Any]]:
    """
    并发生成入口：
    - 读取 processed jsonl
    - 并发生成 querys
    - 写入 output jsonl
    """

    records = read_jsonl(input_jsonl)
    if cfg.limit is not None:
        records = records[: cfg.limit]

    ctx = StrategyContext(
        n_questions=cfg.n_questions,
        offline=cfg.offline,
        difficulty_level=cfg.difficulty_level,
    )
    results: list[dict[str, Any]] = []
    vcfg = OutputValidationConfig(min_questions=cfg.n_questions, require_multi_image_refs_in_solution=not cfg.offline)

    with ThreadPoolExecutor(max_workers=max(1, int(cfg.concurrency))) as ex:
        futures = [
            ex.submit(
                _one,
                r,
                strategy=strategy,
                ctx=ctx,
                client=client,
                vcfg=vcfg,
                regen_attempts=cfg.regen_attempts,
            )
            for r in records
        ]
        for fut in as_completed(futures):
            res = fut.result()
            if cfg.strict and (not res.get("querys")):
                raise RuntimeError(f"生成失败（strict 模式）：{res.get('meta', {}).get('generator_error')}")
            results.append(res)

    # 为了可复现：按 sample_id 排序（若存在）
    def key(r: dict[str, Any]) -> str:
        meta = r.get("meta") or {}
        return str(meta.get("sample_id") or "")

    results.sort(key=key)
    write_jsonl(output_jsonl, results)
    return results

