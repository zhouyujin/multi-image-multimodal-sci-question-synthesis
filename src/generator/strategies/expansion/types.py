"""
扩展策略的通用类型定义（步骤 5：8 策略落地）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class DifficultyProfile:
    """
    难度配置（统一控制“推理层数、变量数、干扰因素、误差分析”等）。

    - level: 1=基础复杂（2层推理），2=中等，3=高阶复杂（>=3层推理）
    """

    level: int = 2
    require_error_analysis: bool = False
    require_counterfactual: bool = False
    require_consistency_check: bool = True
    noise_factors: int = 0


@dataclass(frozen=True)
class GeneratedQA:
    """策略生成的单个问题。"""

    strategy_name: str
    template_id: str
    difficulty_level: int
    query: str
    solution: str
    # 证据映射：用于自动质检（至少要引用 >=2 张图）
    evidence_images_min: int = 2
    # 可选调试信息（不写入最终数据）
    debug: Optional[dict[str, Any]] = None

