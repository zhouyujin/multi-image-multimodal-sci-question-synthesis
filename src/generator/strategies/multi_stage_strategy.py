"""
多阶段问题合成策略（步骤 5 交付）

策略结构（创新点主体）：
1) 结构化观察（Observation）：对每张图提取可比较/可测量特征，形成结构化中间表示；
2) 多样化出题（Generate）：基于中间表示生成 N 个不同题型的复杂中文问题；
3) 自检重写（Self-check）：检查可验证性、歧义、多图利用程度、<image> 对齐；低分则重写或替换。

实现说明：
- 在线模式：调用 OpenAI 风格 API（client.chat）完成上述 3 阶段；
- 离线模式：不依赖 API，直接从本地图片计算可验证特征，生成 3 道“可判定”复杂题（用于无 Key 环境验收）。

创新策略扩展点（按要求在代码中标注）：
- [扩展点 A] 可新增更强的“局部目标检测/结构解析”特征提取器（替换离线特征部分）；
- [扩展点 B] 可新增题型生成器（反事实对比/实验设计/跨图一致性检验/数值约束推理等）；
- [扩展点 C] 可新增质量打分器（规则+模型自评混合），并接入自动重写循环。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.utils.api_client import APIError, OpenAIStyleClient, safe_json_loads

from .base_strategy import BaseStrategy, StrategyContext


@dataclass(frozen=True)
class ImageStats:
    """用于离线可验证出题的基础统计特征。"""

    width: int
    height: int
    mean_luma: float
    std_luma: float
    entropy: float


def _compute_image_stats(path: str) -> ImageStats:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    # 亮度（近似）：BT.709
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    mean = float(luma.mean())
    std = float(luma.std())
    # 熵（用 256-bin 直方图估计）
    hist, _ = np.histogram(luma, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    entropy = float(-(hist * np.log2(hist)).sum())
    return ImageStats(width=img.width, height=img.height, mean_luma=mean, std_luma=std, entropy=entropy)


def _fmt(x: float, ndigits: int = 2) -> str:
    return f"{x:.{ndigits}f}"


class MultiStageStrategy(BaseStrategy):
    name = "multi_stage"
    version = "1.0"

    def generate(self, record: dict[str, Any], *, ctx: StrategyContext, client: Any) -> list[dict[str, str]]:
        images: list[str] = record.get("images") or []
        meta: dict[str, Any] = record.get("meta") or {}
        n_images = len(images)
        if n_images < 2:
            raise ValueError("输入不是多图样本（images 数量 < 2）")

        # 离线模式：用图片像素特征出“可验证”题（便于无 Key 环境验收）
        if ctx.offline:
            return self._offline_generate(images, meta, ctx.n_questions)

        # 在线模式：走三阶段策略
        if not isinstance(client, OpenAIStyleClient):
            raise TypeError("在线模式需要传入 OpenAIStyleClient")
        return self._online_generate(images, meta, ctx.n_questions, client)

    def _offline_generate(self, images: list[str], meta: dict[str, Any], n: int) -> list[dict[str, str]]:
        """
        离线生成：保证“可验证 + 多图利用 + 多样性”。

        注意：这里生成的问题属于“通用多图科学测量/信息论特征”方向，
        后续可在扩展点 B 引入更丰富的题型（例如局部结构/几何/时序关系）。
        """

        stats = [_compute_image_stats(p) for p in images]
        n_images = len(images)

        # 构造 <image> 占位串：严格与 images 顺序一致，出现次数 == n_images
        imgs_placeholder = " ".join(["<image>"] * n_images)

        # 题 1：多图分辨率/面积推理（可判定）
        areas = [s.width * s.height for s in stats]
        max_i = int(np.argmax(np.array(areas)))
        min_i = int(np.argmin(np.array(areas)))
        ratio = areas[max_i] / max(1, areas[min_i])
        q1 = (
            f"{imgs_placeholder}\n"
            "任务：跨图比较每张图的分辨率（像素宽×高）。\n"
            f"问题：哪一张图的像素面积最大？哪一张最小？并计算最大/最小的面积比值（保留2位小数）。"
        )
        sol1 = (
            f"最大：第{max_i+1}张（{stats[max_i].width}×{stats[max_i].height}={areas[max_i]}）。"
            f"最小：第{min_i+1}张（{stats[min_i].width}×{stats[min_i].height}={areas[min_i]}）。"
            f"比值={_fmt(ratio,2)}。"
        )

        # 题 2：亮度与对比度联合判别（可判定，要求多步）
        mean_l = [s.mean_luma for s in stats]
        std_l = [s.std_luma for s in stats]
        mean_rank = int(np.argmax(np.array(mean_l)))
        std_rank = int(np.argmax(np.array(std_l)))
        q2 = (
            f"{imgs_placeholder}\n"
            "任务：把每张图转为灰度亮度，比较“平均亮度”和“亮度标准差（对比度强弱）”。\n"
            "问题：平均亮度最高的是哪一张？对比度（亮度标准差）最大的是哪一张？"
            "若两者不是同一张，请解释这意味着什么（用统计量语言解释）。"
        )
        sol2 = (
            f"平均亮度最高：第{mean_rank+1}张（mean={_fmt(mean_l[mean_rank])}）。"
            f"对比度最大：第{std_rank+1}张（std={_fmt(std_l[std_rank])}）。"
            "若不相同：表示“更亮”不等于“反差更强”；平均值描述整体偏亮/偏暗，标准差描述明暗变化幅度。"
        )

        # 题 3：信息熵综合题（可判定 + 解释）
        ent = [s.entropy for s in stats]
        ent_hi = int(np.argmax(np.array(ent)))
        ent_lo = int(np.argmin(np.array(ent)))
        q3 = (
            f"{imgs_placeholder}\n"
            "任务：用灰度直方图信息熵衡量图像“灰度分布复杂度”。\n"
            "问题：哪一张图的信息熵最高、哪一张最低？并给出两者熵差（保留2位小数）。"
            "进一步说明：熵高通常对应哪类视觉特征（从“灰度分布更分散/更均匀”角度解释）。"
        )
        sol3 = (
            f"最高：第{ent_hi+1}张（H={_fmt(ent[ent_hi])}）。"
            f"最低：第{ent_lo+1}张（H={_fmt(ent[ent_lo])}）。"
            f"差值={_fmt(ent[ent_hi]-ent[ent_lo])}。"
            "熵高通常意味着灰度直方图更分散（灰度层次更丰富/纹理更复杂），熵低则更单一（大面积同色/简单背景）。"
        )

        querys = [{"query": q1, "solution": sol1}, {"query": q2, "solution": sol2}, {"query": q3, "solution": sol3}]

        # 若用户要求 n>3，可在此扩展更多题型（扩展点 B）
        querys = querys[: max(1, n)]

        for qa in querys:
            self.ensure_image_placeholders(qa["query"], len(images))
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

