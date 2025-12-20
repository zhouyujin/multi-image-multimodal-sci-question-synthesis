"""
扩展策略基类（8 个策略共用）
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .context_extractor import BizContext
from .types import DifficultyProfile, GeneratedQA


class BaseExpansionStrategy(ABC):
    """扩展策略基类：输入特征与难度配置，输出一个问题。"""

    name: str

    @abstractmethod
    def generate_one(
        self,
        *,
        images: list[str],
        ctx: BizContext,
        meta: dict[str, Any],
        difficulty: DifficultyProfile,
        template_variant: int,
    ) -> GeneratedQA:
        """
        生成一个问题。

        template_variant:
        - 0/1/2 对应同策略下 3 种不同句式模板（用于格式多样性）
        """

    def _imgs_placeholder(self, n: int) -> str:
        # 题目硬约束：<image> 顺序与 images 一致，这里统一生成 n 个占位符
        return " ".join(["<image>"] * n)

