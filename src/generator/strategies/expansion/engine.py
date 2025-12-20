"""
策略引擎：负责从 8 个策略中选择/组合，生成满足多样性与复杂性要求的 querys。

设计：
- 每条样本至少生成 N 个问题；
- 尽量覆盖不同策略（template_id 不重复）；
- 难度可控（difficulty.level=1/2/3）；
- 生成后统一做质检（多图强依赖、结构、<image> 对齐）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.generator.validators.qa_validators import ValidationConfig, ValidationError, validate_all

from .context_extractor import extract_context
from .strategies_8_biz import build_8_strategies
from .types import DifficultyProfile, GeneratedQA


@dataclass(frozen=True)
class EngineConfig:
    n_questions: int = 3
    difficulty_level: int = 2
    # 多样性：优先使用不同策略
    prefer_unique_strategies: bool = True
    # 允许的最大重试（换模板/换策略）
    max_attempts: int = 24


class ExpansionEngine:
    """离线扩展策略引擎（在线可复用同结构，只替换策略实现）。"""

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self._strategies = build_8_strategies()

    def generate(self, *, record: dict[str, Any]) -> list[dict[str, str]]:
        images: list[str] = record.get("images") or []
        meta: dict[str, Any] = record.get("meta") or {}
        if len(images) < 2:
            raise ValueError("多图强依赖要求：images 数量必须 >=2")

        ctx = extract_context(record=record)
        if not ctx.verifiable_offline:
            # 离线模式必须能给出“标准答案”，否则会产生不可验收的数据
            raise ValueError("离线模式缺少可验证答案：meta.label 为空（建议使用在线模式或选择有 label 的样本）")
        difficulty = DifficultyProfile(
            level=int(self.cfg.difficulty_level),
            require_error_analysis=(self.cfg.difficulty_level >= 3),
            require_counterfactual=(self.cfg.difficulty_level >= 3),
            require_consistency_check=True,
            noise_factors=1 if self.cfg.difficulty_level >= 3 else 0,
        )

        # 轮换模板：每个策略 3 个模板
        template_cursor = {s.name: 0 for s in self._strategies}

        picked: list[GeneratedQA] = []
        used_strategy_names: set[str] = set()

        attempts = 0
        # 优先：先用不同策略生成，若不够再允许复用策略换模板
        while len(picked) < self.cfg.n_questions and attempts < self.cfg.max_attempts:
            attempts += 1

            # 选择策略
            if self.cfg.prefer_unique_strategies:
                # 按注册顺序依次覆盖不同策略（避免因为候选集长度变化导致跳选）
                strat = next((s for s in self._strategies if s.name not in used_strategy_names), None)
                if strat is None:
                    # 兜底：允许复用策略时再轮询
                    strat = self._strategies[(attempts - 1) % len(self._strategies)]
            else:
                # 简单轮询（稳定可复现）
                strat = self._strategies[(attempts - 1) % len(self._strategies)]
            v = template_cursor[strat.name] % 3
            template_cursor[strat.name] += 1

            qa = strat.generate_one(images=images, ctx=ctx, meta=meta, difficulty=difficulty, template_variant=v)

            # 质检：每次新增后做快速校验（失败则换模板/换策略）
            try:
                validate_all([qa], n_images=len(images), cfg=ValidationConfig())
            except ValidationError:
                continue

            # 去重（template_id + 内容）
            if any((x.template_id == qa.template_id or x.query == qa.query) for x in picked):
                continue

            picked.append(qa)
            used_strategy_names.add(strat.name)

        if len(picked) < self.cfg.n_questions:
            raise RuntimeError(f"策略引擎生成不足：need={self.cfg.n_questions} got={len(picked)} attempts={attempts}")

        # 最终整体验证（多样性兜底）
        validate_all(picked, n_images=len(images), cfg=ValidationConfig())

        return [{"query": qa.query, "solution": qa.solution} for qa in picked]

