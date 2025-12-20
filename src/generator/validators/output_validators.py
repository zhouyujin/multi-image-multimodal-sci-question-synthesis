"""
生成结果的格式与质量校验（用于自动重生成）。

要求对齐：
- JSON 语法：由写入时 json.dumps 保证；这里主要校验结构与字段完整性；
- <image> 占位符一致性：query 内 <image> 次数 == images 数量；
- solution 完整性：至少包含“取数/计算/结论”之一，并且不是空串；
- 多图强依赖：solution 至少出现两个不同的“图1/图2...”引用（在线模式强制）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


class OutputValidationError(ValueError):
    """生成输出不合格。"""


IMG_REF_RE = re.compile(r"图(\d+)")


@dataclass(frozen=True)
class OutputValidationConfig:
    min_questions: int = 3
    require_multi_image_refs_in_solution: bool = True
    min_distinct_image_refs: int = 2


def _distinct_image_refs(text: str) -> set[int]:
    refs = set()
    for m in IMG_REF_RE.finditer(text or ""):
        try:
            refs.add(int(m.group(1)))
        except Exception:
            continue
    return refs


def validate_record_output(record: dict[str, Any], *, cfg: OutputValidationConfig) -> None:
    images: list[str] = record.get("images") or []
    if len(images) < 2:
        raise OutputValidationError("images 数量必须 >=2")

    querys = record.get("querys")
    if not isinstance(querys, list):
        raise OutputValidationError("querys 必须为 list")
    if len(querys) < cfg.min_questions:
        raise OutputValidationError(f"querys 数量不足：need>={cfg.min_questions} got={len(querys)}")

    for i, qa in enumerate(querys):
        if not isinstance(qa, dict):
            raise OutputValidationError(f"querys[{i}] 不是对象")
        q = str(qa.get("query", "")).strip()
        s = str(qa.get("solution", "")).strip()
        if not q:
            raise OutputValidationError(f"querys[{i}].query 为空")
        if not s:
            raise OutputValidationError(f"querys[{i}].solution 为空")
        if q.count("<image>") != len(images):
            raise OutputValidationError(
                f"querys[{i}] <image> 数量不匹配：need={len(images)} got={q.count('<image>')}"
            )

        # solution 完整性：至少命中一个关键结构词（更宽松，适配开放式任务）
        if not any(k in s for k in ["结论", "答案", "计算", "取数", "推理", "因此"]):
            raise OutputValidationError(f"querys[{i}].solution 结构过弱（缺少关键步骤/结论）")

        if cfg.require_multi_image_refs_in_solution:
            refs = _distinct_image_refs(s)
            if len(refs) < cfg.min_distinct_image_refs:
                raise OutputValidationError(
                    f"querys[{i}].solution 多图引用不足：need>={cfg.min_distinct_image_refs} got={len(refs)}"
                )

