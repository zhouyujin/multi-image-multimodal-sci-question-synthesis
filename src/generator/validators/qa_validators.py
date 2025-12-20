"""
问题质量与约束校验器（步骤 5：8 策略落地）

目标：
- 多图强依赖（>=2 图证据）
- <image> 占位符严格对齐
- 基本可验证性结构：solution 必须包含“证据/取数/计算/判据”等要素（规则化检查）
- 模板多样性：同一条样本内 template_id 不重复（由引擎保证，校验器兜底）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from src.generator.strategies.expansion.types import GeneratedQA


class ValidationError(ValueError):
    """QA 校验失败。"""


IMG_REF_RE = re.compile(r"图(\d+)")


@dataclass(frozen=True)
class ValidationConfig:
    min_distinct_images_in_solution: int = 2
    require_evidence_keywords: bool = True


def _distinct_image_refs(text: str) -> set[int]:
    refs = set()
    for m in IMG_REF_RE.finditer(text):
        try:
            refs.add(int(m.group(1)))
        except Exception:
            continue
    return refs


def validate_placeholders(query: str, n_images: int) -> None:
    if query.count("<image>") != n_images:
        raise ValidationError(f"<image> 数量不匹配：need={n_images} got={query.count('<image>')}")


def validate_multi_image_dependency(solution: str, *, cfg: ValidationConfig) -> None:
    refs = _distinct_image_refs(solution)
    if len(refs) < cfg.min_distinct_images_in_solution:
        raise ValidationError(f"solution 引用的图号不足：need>={cfg.min_distinct_images_in_solution} got={len(refs)}")


def validate_solution_structure(solution: str, *, cfg: ValidationConfig) -> None:
    if not cfg.require_evidence_keywords:
        return
    # 轻量规则：包含“证据/取数/计算/判定/结论”至少命中两类（避免纯口语猜测）
    keywords = ["证据", "取数", "计算", "判定", "结论", "误差"]
    hit = sum(1 for k in keywords if k in solution)
    if hit < 2:
        raise ValidationError("solution 结构过弱：未包含足够的“证据/计算/判定”等关键词")


def validate_diversity(qas: Iterable[GeneratedQA]) -> None:
    seen = set()
    for qa in qas:
        if qa.template_id in seen:
            raise ValidationError(f"template_id 重复：{qa.template_id}")
        seen.add(qa.template_id)


def validate_all(qas: list[GeneratedQA], *, n_images: int, cfg: ValidationConfig) -> None:
    validate_diversity(qas)
    for qa in qas:
        validate_placeholders(qa.query, n_images)
        validate_multi_image_dependency(qa.solution, cfg=cfg)
        validate_solution_structure(qa.solution, cfg=cfg)

