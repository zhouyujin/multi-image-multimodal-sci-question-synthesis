"""
多阶段问题合成策略（步骤 5 交付，已升级为“8 策略引擎”）

策略结构（创新点主体）：
1) 结构化观察（Observation）：对每张图提取可比较/可测量特征，形成结构化中间表示；
2) 多样化出题（Generate）：基于中间表示生成 N 个不同题型的复杂中文问题；
3) 自检重写（Self-check）：检查可验证性、歧义、多图利用程度、<image> 对齐；低分则重写或替换。

实现说明：
- 在线模式：调用 OpenAI 风格 API（client.chat）完成“观察→出题→自检”；
- 离线模式：启用“8 个创新扩展策略引擎（业务语义版）”，在无 Key 环境下基于 meta 语义 + label 生成多样性/复杂性且可验收的问题。

创新策略扩展点（按要求在代码中标注）：
- [扩展点 A] 可新增更强的“结构化数据抽取器”（如 OCR/表格解析/坐标轴读数），替换/增强离线语义抽取；
- [扩展点 B] 可新增题型生成器（反事实对比/实验设计/跨图一致性检验/数值约束推理等）；
- [扩展点 C] 可新增质量打分器（规则+模型自评混合），并接入自动重写循环。
"""

from __future__ import annotations

import json
import math
from typing import Any

from src.utils.api_client import APIError, OpenAIStyleClient, safe_json_loads

from .base_strategy import BaseStrategy, StrategyContext
from .expansion.engine import EngineConfig, ExpansionEngine


class MultiStageStrategy(BaseStrategy):
    name = "multi_stage"
    version = "2.0"

    def generate(self, record: dict[str, Any], *, ctx: StrategyContext, client: Any) -> list[dict[str, str]]:
        images: list[str] = record.get("images") or []
        meta: dict[str, Any] = record.get("meta") or {}
        n_images = len(images)
        if n_images < 2:
            raise ValueError("输入不是多图样本（images 数量 < 2）")

        # 离线模式：8 策略引擎（多样性+复杂性+可验证）
        if ctx.offline:
            return self._offline_generate(record, n=ctx.n_questions, difficulty_level=ctx.difficulty_level)

        # 在线模式：走三阶段策略
        if not isinstance(client, OpenAIStyleClient):
            raise TypeError("在线模式需要传入 OpenAIStyleClient")
        return self._online_generate(images, meta, ctx.n_questions, client)

    def _offline_generate(self, record: dict[str, Any], *, n: int, difficulty_level: int) -> list[dict[str, str]]:
        """
        离线生成：走 8 策略扩展引擎。

        - n: 需要生成的问题数量
        - difficulty_level: 1/2/3（后续可从 CLI 传入）
        """

        engine = ExpansionEngine(
            EngineConfig(n_questions=n, difficulty_level=difficulty_level, prefer_unique_strategies=True)
        )
        querys = engine.generate(record=record)
        for qa in querys:
            self.ensure_image_placeholders(qa["query"], len(record.get("images") or []))
        return querys

    def _online_generate(
        self,
        images: list[str],
        meta: dict[str, Any],
        n: int,
        client: OpenAIStyleClient,
    ) -> list[dict[str, str]]:
        """
        在线生成：三阶段提示词。

        说明：
        - 为保证 OpenAI 风格通用性，这里先以“文本+占位符”方式传递多图；
        - 后续可在扩展点 A 引入“图片 base64/data-url”输入（不同平台对多模态字段支持不一致）。
        """

        n_images = len(images)
        imgs_placeholder = " ".join(["<image>"] * n_images)
        meta_text = json.dumps(meta, ensure_ascii=False)[:4000]

        # 阶段 A：结构化观察
        obs_messages = [
            {
                "role": "system",
                "content": "你是科学数据标注与出题专家。请用中文输出严格 JSON（不要输出额外文本）。",
            },
            {
                "role": "user",
                "content": (
                    f"{imgs_placeholder}\n"
                    "请对多图输入做结构化观察，输出 JSON：\n"
                    "{\n"
                    '  "per_image": [{"image_index":1,"key_objects":[],"measurable_attributes":[],"notable_patterns":[],"uncertainties":[]}],\n'
                    '  "cross_image_relations": ["..."],\n'
                    '  "candidate_science_axes": ["物理/化学/生物/地学/数学/工程等"]\n'
                    "}\n"
                    f"可参考 meta（原始信息）：{meta_text}"
                ),
            },
        ]
        obs_text = client.chat(messages=obs_messages, response_format_json=True, temperature=0.2, max_tokens=1200)
        obs = safe_json_loads(obs_text)

        # 阶段 B：多样化出题（扩展点 B：可插入更多题型生成器）
        gen_messages = [
            {
                "role": "system",
                "content": "你是多图推理出题专家。请用中文输出严格 JSON（不要输出额外文本）。",
            },
            {
                "role": "user",
                "content": (
                    f"{imgs_placeholder}\n"
                    "基于 observation 生成不少于 N 个高难度、可验证、尽量多样的中文问题，每个问题必须包含标准答案 solution。\n"
                    "硬约束：每个 query 必须包含 <image> 占位符，且出现次数必须等于图片数，顺序与 images 一致。\n"
                    "输出 JSON：\n"
                    '{ "querys": [{"query":"...","solution":"..."}] }\n'
                    f"N={n}\n"
                    f"observation={json.dumps(obs, ensure_ascii=False)[:6000]}"
                ),
            },
        ]
        gen_text = client.chat(messages=gen_messages, response_format_json=True, temperature=0.3, max_tokens=1800)
        gen = safe_json_loads(gen_text)
        querys = gen.get("querys") or []

        # 阶段 C：自检与重写（扩展点 C：可加入规则+模型混合打分）
        check_messages = [
            {
                "role": "system",
                "content": "你是严格的数据质检员。请用中文输出严格 JSON（不要输出额外文本）。",
            },
            {
                "role": "user",
                "content": (
                    f"{imgs_placeholder}\n"
                    "请对给定 querys 做自检：可验证性、歧义、是否真正使用多图、题型是否重复、<image> 数量是否正确。\n"
                    "若发现问题，请直接重写为合格版本，并确保不少于 N 条。\n"
                    "输出 JSON：{ \"querys\": [...] }\n"
                    f"N={n}\n"
                    f"querys_in={json.dumps(querys, ensure_ascii=False)[:7000]}"
                ),
            },
        ]
        out_text = client.chat(messages=check_messages, response_format_json=True, temperature=0.2, max_tokens=2000)
        out = safe_json_loads(out_text)
        final_querys = out.get("querys") or []

        # 最终硬校验
        cleaned: list[dict[str, str]] = []
        for qa in final_querys:
            if not isinstance(qa, dict):
                continue
            q = str(qa.get("query", "")).strip()
            s = str(qa.get("solution", "")).strip()
            if not q or not s:
                continue
            self.ensure_image_placeholders(q, n_images)
            cleaned.append({"query": q, "solution": s})
            if len(cleaned) >= n:
                break
        if len(cleaned) < n:
            raise APIError(f"在线策略输出不足：need={n} got={len(cleaned)}")
        return cleaned

