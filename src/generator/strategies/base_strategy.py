"""
问题合成策略抽象层（步骤 5 交付）

要求对齐：
- 策略可插拔：新增策略仅需继承 BaseStrategy；
- 预留创新扩展点：通过注释明确可扩展的位置（题型、打分器、自检器等）；
- 所有核心类/函数提供中文注释与 docstring。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StrategyContext:
    """
    策略执行上下文（由并发调度层传入）。

    - n_questions: 每条样本需要生成的问题数量
    - offline: 是否启用离线模式（用于无 API Key 环境的可复现验收）
    - difficulty_level: 难度等级（1/2/3），用于控制“基础复杂→高阶复杂”
    """

    n_questions: int = 3
    offline: bool = False
    difficulty_level: int = 2


class BaseStrategy(ABC):
    """策略基类（所有策略必须实现 generate）。"""

    name: str = "base"
    version: str = "0.0"

    @abstractmethod
    def generate(
        self,
        record: dict[str, Any],
        *,
        ctx: StrategyContext,
        client: Any,
    ) -> list[dict[str, str]]:
        """
        输入：一条 processed 记录（至少包含 images/meta）
        输出：querys 列表，每个元素包含 query/solution
        """

    def ensure_image_placeholders(self, query: str, n_images: int) -> None:
        """
        校验 query 中 <image> 的数量与顺序约束。

        题目硬性要求：
        - query 中 <image> 顺序要与 images 数组一致；
        - 为了验收简单，本项目默认要求：<image> 出现次数 == n_images。
        """

        count = query.count("<image>")
        if count != n_images:
            raise ValueError(f"query 中 <image> 数量不匹配：need={n_images} got={count}")

