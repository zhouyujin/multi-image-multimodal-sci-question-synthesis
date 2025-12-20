"""
业务语义上下文抽取（替代像素/颜色/格式特征）。

目标：
- 图片仅作为“业务数据的载体”（热力图/曲线图/表格/流程图/影像等）；
- 问题围绕：数据关联、业务决策、实际意义解读、异常诊断、约束下方案设计；
- 离线模式的“可验证性”优先依赖数据集自带的 meta.label（或对话中显式答案），而非像素统计。

注意：
- 对于没有 label 的数据（如部分开放对话型数据集），离线模式无法保证标准答案可验证；
  建议在线模式调用多模态模型读取图中数据并生成答案。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional


_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class BizContext:
    """从 record/meta 中抽取的业务语义上下文。"""

    n_images: int
    task: str
    source_question: str
    label: Optional[str]
    label_number: Optional[float]
    numbers_in_text: list[float]
    scenario_hint: str

    @property
    def verifiable_offline(self) -> bool:
        """离线可验证：必须有 label（数值或离散答案均可）。"""

        return bool(self.label and str(self.label).strip())


def _to_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s == "":
            return None
        return float(s)
    except Exception:
        return None


def _extract_numbers(text: str) -> list[float]:
    if not text:
        return []
    out: list[float] = []
    for m in _NUM_RE.finditer(text):
        v = _to_float(m.group(0))
        if v is None:
            continue
        out.append(v)
    return out


def _scenario_from_task(task: str, question: str) -> str:
    """把 task/问题文字映射到更贴近“真实应用”的场景提示。"""

    t = (task or "").lower()
    q = (question or "").lower()

    # 优先从 ReMI 常见任务/字样粗分类（不依赖具体数据集实现细节）
    if "chart" in t or "plot" in t or "graph" in t or "curve" in q or "heatmap" in q:
        return "数据可视化（运营/实验/监控指标图表）"
    if "table" in t or "spreadsheet" in q:
        return "结构化数据表（报表/清单/对账）"
    if "map" in t or "route" in q:
        return "地理/路径信息（调度/选址/导航）"
    if "medical" in t or "x-ray" in q or "ct" in q or "mri" in q:
        return "医疗检测/影像辅助判读（指标与风险解释）"
    if "diagram" in t or "flow" in q or "process" in q:
        return "流程/结构图（机制解释/故障定位/方案设计）"

    # 兜底
    return "通用业务/科研场景（从多图读取数据并做决策）"


def extract_context(*, record: dict[str, Any]) -> BizContext:
    """
    从统一 record（processed.jsonl 的一行）中抽取 BizContext。

    record 结构（约定）：
    - images: [str, ...]
    - meta: { task?, question?, label?, ... }
    """

    images: list[str] = record.get("images") or []
    meta: dict[str, Any] = record.get("meta") or {}

    # processed.jsonl 约定：原始数据通常被放入 meta.meta_source（步骤 3 生成）
    meta_source: dict[str, Any] = {}
    if isinstance(meta.get("meta_source"), dict):
        meta_source = meta["meta_source"]

    task = str(meta_source.get("task") or meta.get("task") or meta.get("type") or "").strip()
    source_question = str(meta_source.get("question") or meta.get("question") or meta.get("query") or "").strip()
    label = meta_source.get("label") if "label" in meta_source else meta.get("label")
    label_s = None if label is None else str(label).strip()
    label_number = _to_float(label_s)

    # 附加文本来源：部分数据集会把关键信息放在 meta 的其他字段/对话中
    extra_text = ""
    if "conversations" in meta and isinstance(meta["conversations"], list):
        try:
            extra_text = " ".join(str(x.get("value", "")) for x in meta["conversations"] if isinstance(x, dict))
        except Exception:
            extra_text = ""

    numbers = _extract_numbers(source_question + "\n" + extra_text)
    scenario_hint = _scenario_from_task(task, source_question + "\n" + extra_text)

    return BizContext(
        n_images=len(images),
        task=task,
        source_question=source_question,
        label=label_s,
        label_number=label_number,
        numbers_in_text=numbers,
        scenario_hint=scenario_hint,
    )

