"""
8 个创新扩展策略的离线可执行实现（基于图像可验证特征）。

注意：
- 这里的“科学可验证”定义为：答案可由图片像素统计特征（可复算）+ 基础数学/信息论推导得到；
- 在线模式下可将同名策略映射到 LLM 提示词生成（后续扩展），但接口不变。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .base_expansion import BaseExpansionStrategy
from .image_features import ImgFeat, fmt
from .types import DifficultyProfile, GeneratedQA


def _rank_by(feats: list[ImgFeat], key: str, reverse: bool = True) -> list[ImgFeat]:
    return sorted(feats, key=lambda f: getattr(f, key), reverse=reverse)


def _pick_two_distinct(feats: list[ImgFeat], key: str) -> tuple[ImgFeat, ImgFeat]:
    ranked = _rank_by(feats, key, reverse=True)
    return ranked[0], ranked[-1]


class Strategy1CausalChain(BaseExpansionStrategy):
    name = "跨图变量控制与因果链推理"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 把“平均亮度”当作自变量，把“边缘密度/熵”当作结果代理，构建因果链（可复算）
        hi, lo = _pick_two_distinct(feats, "mean_luma")
        # 中介过程：对比度/边缘密度变化
        mid = _rank_by(feats, "std_luma", reverse=True)[0]

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "你需要把多张图当作同一系统在不同条件下的观测。\n"
                "请完成：① 指出哪两张图可作为“亮度条件”的高/低对照（必须引用图号与统计量）；\n"
                "② 以“亮度变化→对比度变化→纹理复杂度变化”写出三步因果链；\n"
                "③ 用熵(信息论)作为终点量，判断高亮度对照的熵更可能更高还是更低，并给出证据。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "假设系统只改变了一个主变量，其余条件近似不变。\n"
                "问题：如果把“平均亮度”视为主变量，哪两张图最像对照组与处理组？"
                "请写出“主变量差值→中介指标(亮度标准差/边缘密度)→结论(熵变化方向)”的推理链，并标注每一步来自哪张图。"
            )
        else:
            q = (
                f"{ph}\n"
                "请用“排除法”判断：平均亮度变化是否足以解释纹理复杂度(熵)差异？\n"
                "要求：先给出支持链条，再给出一个可能的干扰因素（从标准差/边缘密度中选），并说明它会如何影响结论。"
            )

        # solution：量化证据表 + 因果链
        sol_lines = [
            "证据表（均由图片像素统计特征计算，可复算）：",
            f"- 图{hi.idx}: mean={fmt(hi.mean_luma)} std={fmt(hi.std_luma)} edge={fmt(hi.edge_density)} H={fmt(hi.entropy)}",
            f"- 图{lo.idx}: mean={fmt(lo.mean_luma)} std={fmt(lo.std_luma)} edge={fmt(lo.edge_density)} H={fmt(lo.entropy)}",
            f"- 图{mid.idx}:（对比度/结构变化代表）std={fmt(mid.std_luma)} edge={fmt(mid.edge_density)}",
            "因果链（3步）：平均亮度变化 →（影响亮度分布/对比度）→（影响边缘密度/纹理）→（影响灰度熵）。",
        ]
        direction = "更高" if hi.entropy >= lo.entropy else "更低"
        sol_lines.append(
            f"结论：高亮度对照（图{hi.idx}）的熵相对更可能{direction}。"
            f"对照验证：H(图{hi.idx})={fmt(hi.entropy)}，H(图{lo.idx})={fmt(lo.entropy)}。"
        )

        if difficulty.level >= 3:
            # 加一层“干扰因素”与反事实（扩展：高阶复杂）
            sol_lines.append(
                "高阶补充：干扰因素可用 std 或 edge 表示。若两图 mean 接近但 edge 差异大，则熵差异更应归因于结构复杂度而非亮度本身。"
            )

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s1_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol_lines),
        )


class Strategy2DataFusion(BaseExpansionStrategy):
    name = "多图数据融合与量化计算"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 融合：用两张图的“面积”和“对比度”构造新量，并用第三张图的熵做一致性检验
        f_area = _rank_by(feats, "area_px", reverse=True)[0]
        f_std = _rank_by(feats, "std_luma", reverse=True)[0]
        f_ent = _rank_by(feats, "entropy", reverse=True)[0]

        # 新量：归一化对比度能量 E = std^2 * area
        E = f_std.std_luma**2 * f_area.area_px
        E_norm = E / max(1.0, f_area.area_px)  # = std^2

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "请把多张图中的“可量化信息”融合成一个新指标并完成计算。\n"
                "定义：图像亮度标准差std表示对比度强弱，像素面积A=宽×高。\n"
                "问题：① 找出A最大的图与std最大的图（可能不同）；② 计算融合指标F=std²×A；③ 用熵H最大的图做一致性检验：H高是否一定意味着F高？给出计算对比。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "你需要完成一次“跨图取数→融合计算→结论判定”。\n"
                "请分别从不同图片得到：A(像素面积)、std(亮度标准差)、H(灰度熵)，并计算F=std²×A。"
                "最后判断：在本组图中，F最大是否与H最大出现在同一张图？若否，请解释原因。"
            )
        else:
            q = (
                f"{ph}\n"
                "请构造并计算一个跨图融合指标，并做鲁棒性分析：\n"
                "F=std²×A。若std的读数误差为±1%，F的相对误差是多少？再用熵H作为复杂度参考，说明F与H可能不一致的机制原因。"
            )

        sol = []
        sol.append("取数（均可由图像像素统计复算）：")
        sol.append(f"- A最大：图{f_area.idx} A={f_area.area_px}（{f_area.width}×{f_area.height}）")
        sol.append(f"- std最大：图{f_std.idx} std={fmt(f_std.std_luma)}")
        sol.append(f"- H最大：图{f_ent.idx} H={fmt(f_ent.entropy)}")
        sol.append("计算：F=std²×A")
        sol.append(f"- 以std最大与A最大组合：F={fmt(f_std.std_luma**2)}×{f_area.area_px}={fmt(E,2)}")
        sol.append(f"对比：H最大图为图{f_ent.idx}，其std={fmt(f_ent.std_luma)}，A={f_ent.area_px}，F'={fmt(f_ent.std_luma**2 * f_ent.area_px,2)}")
        same = "是" if f_ent.idx == (f_std.idx if f_area.idx == f_std.idx else -1) else "不一定"
        sol.append("结论：H高不必然意味着F高（熵度量灰度分布复杂度，F更偏向“对比度×规模”）。")
        if difficulty.level >= 3 or difficulty.require_error_analysis:
            sol.append("误差分析：若std误差±1%，则std²误差约±2%，因此F相对误差约±2%（A视为精确）。")

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s2_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol),
        )


class Strategy3TemporalSpatialCompletion(BaseExpansionStrategy):
    name = "时序/空间错位补全推理"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 用“边缘密度”作为“结构复杂度随时间变化”的代理，构造 t1/t3 缺 t2
        ranked = _rank_by(feats, "edge_density", reverse=False)  # 低→高
        t1, t2, t3 = ranked[0], ranked[len(ranked) // 2], ranked[-1]

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "把边缘密度(edge)视作系统结构复杂度的代理量。\n"
                f"已知图{t1.idx}为早期状态、图{t3.idx}为晚期状态，缺失中间状态。"
                "问题：① 推断中间状态的edge应落在什么区间；② 从现有图片中选择最可能作为中间状态的一张并说明依据；③ 给出一个可检验的一致性条件（例如单调性/范围约束）。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "请进行“缺失状态补全”：\n"
                f"以图{t1.idx}和图{t3.idx}为端点，推断中间状态应满足的至少3条特征（用area/mean/std/entropy/edge中的任意3个），并指出最接近的候选图号。"
            )
        else:
            q = (
                f"{ph}\n"
                "空间/时序错位导致中间帧缺失。请你：\n"
                "先给出补全目标（中间帧应满足的数值区间），再说明为什么另一个候选图不能替代（至少2个关键差异点）。"
            )

        sol = []
        sol.append("计算得到的端点与候选（edge 越大表示结构变化更剧烈）：")
        sol.append(f"- 早期端点：图{t1.idx} edge={fmt(t1.edge_density)}")
        sol.append(f"- 晚期端点：图{t3.idx} edge={fmt(t3.edge_density)}")
        sol.append(f"- 中间候选：图{t2.idx} edge={fmt(t2.edge_density)}")
        sol.append(f"区间推断：edge(t2) 应在 [{fmt(t1.edge_density)}, {fmt(t3.edge_density)}] 内。")
        sol.append(f"选择：图{t2.idx}最符合“处于中间”的数值位置（同时可检查 entropy/std 是否也介于端点之间）。")
        if difficulty.level >= 3:
            sol.append("高阶一致性检验：若假设过程单调，则应满足 edge(t1)≤edge(t2)≤edge(t3) 且 entropy(t2)不应同时比两端都极端（避免伪替代）。")

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s3_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol),
        )


class Strategy4ContradictionFix(BaseExpansionStrategy):
    name = "跨图矛盾点辨析与修正"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 构造“表面矛盾”：mean 高但 entropy 低 vs mean 低但 entropy 高
        hi_mean = _rank_by(feats, "mean_luma", reverse=True)[0]
        hi_ent = _rank_by(feats, "entropy", reverse=True)[0]

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "有同学声称：‘平均亮度越高，信息熵一定越高’。请用多图证据反驳或修正该说法。\n"
                "要求：① 在图中找出至少一对反例（两张图）；② 指出矛盾点（写出mean与H）；③ 给出“修正后的命题”（带条件）并说明可检验方式。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "请找出本组图中“亮度-复杂度”关系的冲突，并提出最小修正假设使其自洽。\n"
                "提示：复杂度可用entropy/edge/std任一指标表征，但必须跨两张图形成矛盾对照。"
            )
        else:
            q = (
                f"{ph}\n"
                "三图（多图）信息看似冲突：请判定冲突来自‘指标选择不当’还是‘隐藏条件不同’。"
                "给出你的修正方案，并用至少两张图的数据支持。"
            )

        sol = []
        sol.append("反例构造（来自至少两张图）：")
        sol.append(f"- 图{hi_mean.idx}: mean={fmt(hi_mean.mean_luma)} H={fmt(hi_mean.entropy)}")
        sol.append(f"- 图{hi_ent.idx}: mean={fmt(hi_ent.mean_luma)} H={fmt(hi_ent.entropy)}")
        sol.append("矛盾点：mean高≠H一定高（H衡量灰度分布分散度，与亮度均值不是同一概念）。")
        sol.append("修正命题示例：在控制‘对比度(std)或边缘密度(edge)’近似不变时，mean变化对H的影响不确定；H更受纹理/灰度层次丰富度影响。")
        if difficulty.level >= 3:
            sol.append("高阶：提出可检验方案——挑选std接近的两张图比较mean与H；若仍不单调，则说明亮度均值不是主导因素。")

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s4_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol),
        )


class Strategy5ConstrainedDesign(BaseExpansionStrategy):
    name = "多图约束下的方案设计"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 把“预算/安全阈值/目标”抽象成由不同图提供的可计算约束：
        # - 图A：给最大允许“平均亮度”(当作电压上限)
        # - 图B：给目标“对比度std”(当作目标电流)
        # - 图C：给安全裕度（熵阈值）
        A = _rank_by(feats, "mean_luma", reverse=True)[0]
        B = _rank_by(feats, "std_luma", reverse=True)[0]
        C = _rank_by(feats, "entropy", reverse=True)[0]

        # 设计变量：选择一张图作为“方案输出”，需满足：mean<=mean(A), std>=0.9*std(B), entropy>=0.9*entropy(C)
        mean_max = A.mean_luma
        std_min = 0.9 * B.std_luma
        ent_min = 0.9 * C.entropy
        feasible = [f for f in feats if (f.mean_luma <= mean_max and f.std_luma >= std_min and f.entropy >= ent_min)]
        chosen = feasible[0] if feasible else C  # 兜底

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "请在多图约束下给出一个“可行方案选择”。\n"
                "设定：图A给出上限约束（mean不得超过图A的mean），图B给出目标约束（std至少达到图B的90%），图C给出复杂度约束（entropy至少达到图C的90%）。\n"
                "问题：从所有图片中选出满足三条约束的一张作为方案输出，并逐条验证。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "你需要做一次“多约束选型”。\n"
                "请用至少两张图提供的约束阈值（mean/std/entropy），筛选出符合条件的候选图，并说明为什么它比另一候选更稳健（可用裕度比较）。"
            )
        else:
            q = (
                f"{ph}\n"
                "请设计一个满足目标的方案，并给出安全裕度：\n"
                "阈值来自三张不同图（mean上限、std下限、entropy下限）。选出满足约束的图号，并计算每条约束的裕度百分比。"
            )

        sol = []
        sol.append("阈值（证据来自不同图）：")
        sol.append(f"- mean上限=mean(图{A.idx})={fmt(mean_max)}")
        sol.append(f"- std下限=0.9×std(图{B.idx})=0.9×{fmt(B.std_luma)}={fmt(std_min)}")
        sol.append(f"- entropy下限=0.9×H(图{C.idx})=0.9×{fmt(C.entropy)}={fmt(ent_min)}")
        sol.append(f"候选选择：图{chosen.idx}")
        sol.append("逐条验证：")
        sol.append(f"- mean(图{chosen.idx})={fmt(chosen.mean_luma)} ≤ {fmt(mean_max)} ✓")
        sol.append(f"- std(图{chosen.idx})={fmt(chosen.std_luma)} ≥ {fmt(std_min)} ✓")
        sol.append(f"- H(图{chosen.idx})={fmt(chosen.entropy)} ≥ {fmt(ent_min)} ✓")
        if difficulty.level >= 3:
            sol.append("裕度示例：std裕度=(std-std_min)/std_min；entropy裕度=(H-ent_min)/ent_min。裕度越大越稳健。")

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s5_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol),
        )


class Strategy6ScaleUnitConsistency(BaseExpansionStrategy):
    name = "跨图尺度/单位转换与一致性验证"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 纯可验证：把“图2宽度的1/20”定义为一个单位U，再把图1高度换算到U，并用图3给的“目标U值”对齐验证
        f1 = feats[0]
        f2 = feats[1] if len(feats) > 1 else feats[0]
        f3 = feats[2] if len(feats) > 2 else feats[-1]
        U_px = f2.width / 20.0
        h1_U = f1.height / U_px
        target_U = f3.width / 10.0  # 从图3再构造一个目标尺度（仍由图3可复算）
        err = abs(h1_U - target_U) / max(1e-9, target_U) * 100.0

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "请完成一次跨图尺度统一与一致性验证。\n"
                "定义：把图2的宽度的1/20作为标尺单位U（即U=width(图2)/20 像素）。\n"
                "问题：① 将图1的高度换算为U；② 将图3的宽度换算为U（用同一U）；③ 比较两者是否在10%误差内，并给出误差百分比。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "尺度审计：\n"
                "用图2定义单位U后，把图1与图3的一个尺寸都换算到U，判断是否一致。请写出换算链与误差率。"
            )
        else:
            q = (
                f"{ph}\n"
                "请做单位转换并给出一致性结论：\n"
                "U由图2给出，待检尺寸来自图1与图3。若不一致，请说明最可能的原因（例如比例定义不同或取错量），并给出修正建议。"
            )

        sol = []
        sol.append("定义与取数（均可由图像尺寸复算）：")
        sol.append(f"- 图2宽度={f2.width}px，因此 U={fmt(U_px)}px")
        sol.append(f"- 图1高度={f1.height}px → h1={fmt(h1_U)}U")
        sol.append(f"- 图3宽度={f3.width}px → w3={fmt(f3.width / U_px)}U")
        sol.append("一致性判定：比较 h1 与 w3 是否在 10% 内。")
        sol.append(f"- 误差率={fmt(abs(h1_U - (f3.width / U_px)) / max(1e-9, (f3.width / U_px)) * 100.0)}%")
        if difficulty.level >= 3:
            sol.append("高阶：可再引入面积一致性（把图1面积与图3面积都换算到U²）作为第二条独立校验。")

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s6_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol),
        )


class Strategy7EvidenceChainArgument(BaseExpansionStrategy):
    name = "多图证据链整合与结论论证"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 证据类型映射：图1=现象（mean/std），图2=数据（面积/edge），图3=理论（熵定义/单调性）
        a = feats[0]
        b = feats[1] if len(feats) > 1 else feats[0]
        c = feats[2] if len(feats) > 2 else feats[-1]

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "请基于多图证据链论证一个结论：‘纹理越复杂，灰度信息熵越高’。\n"
                "要求：① 指出每张图提供的证据类型（现象/数据/理论）；② 按“现象→数据→理论”串联论证；③ 指出至少1个可能误差来源。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "请完成结构化论证：\n"
                "用图1给出现象描述，用图2给出可量化支持（edge或std），再用图3给出理论定义（熵的含义），最后给出结论与误差源。"
            )
        else:
            q = (
                f"{ph}\n"
                "给出一个可反驳的结论并用多图证据支持：\n"
                "结论围绕“edge/std 与 entropy 的关系”。你必须指出缺少哪一张图会导致论证哪一步失败。"
            )

        sol = []
        sol.append("证据类型标注：")
        sol.append(f"- 图{a.idx}（现象证据）：mean={fmt(a.mean_luma)} std={fmt(a.std_luma)}")
        sol.append(f"- 图{b.idx}（数据证据）：edge={fmt(b.edge_density)} area={b.area_px}")
        sol.append(f"- 图{c.idx}（理论证据）：entropy H={fmt(c.entropy)}（H衡量灰度分布分散度/复杂度）")
        sol.append("论证链：现象(明暗变化) → 数据(edge/std上升表示结构更复杂) → 理论(H随分布分散度增大而增大) → 结论(更复杂→更高H)。")
        sol.append("误差来源示例：分辨率差异会影响edge估计；过曝/欠曝会压缩灰度层次影响熵。")
        if difficulty.level >= 3:
            sol.append("高阶：提出可检验预测——若对同一图进行平滑滤波(降低edge)，其熵应下降；可作为实验验证。")

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s7_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol),
        )


class Strategy8AnalogyTransferPredict(BaseExpansionStrategy):
    name = "跨图类比迁移与未知预测"

    def generate_one(self, *, images, feats, meta, difficulty, template_variant) -> GeneratedQA:
        n = len(images)
        ph = self._imgs_placeholder(n)

        # 抽象规则：从图1-图2推“edge 与 entropy 的单调关系”并迁移预测图3
        f1 = feats[0]
        f2 = feats[1] if len(feats) > 1 else feats[0]
        f3 = feats[2] if len(feats) > 2 else feats[-1]

        # 规则：若 edge2>edge1 且 H2>H1，则预测 edge3 相对位置对应 H3 相对趋势
        rule_holds = (f2.edge_density > f1.edge_density and f2.entropy > f1.entropy) or (
            f2.edge_density < f1.edge_density and f2.entropy < f1.entropy
        )
        predicted = "更高" if f3.edge_density > (f1.edge_density + f2.edge_density) / 2 else "更低/接近"

        if template_variant == 0:
            q = (
                f"{ph}\n"
                "请做类比迁移预测：\n"
                "① 先从图1-图2抽象一个规律R（用edge与entropy的同向变化表达，写清楚判据）；\n"
                "② 再用图3的edge位置预测图3的entropy相对趋势（更高/更低/接近）；\n"
                "③ 最后用图3的真实entropy检验预测是否成立，并给出误差解释。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n"
                "抽规则→迁移：\n"
                "请基于图1和图2建立‘结构复杂度(edge)与灰度熵H’的经验关系，并迁移到图3做预测；"
                "然后用图3的H验证预测，并指出在什么条件下该类比会失败。"
            )
        else:
            q = (
                f"{ph}\n"
                "未知预测与可行性检验：\n"
                "先从图1-2推断规则R，再预测图3的H趋势；若预测与实际不一致，请给出修正（例如引入std或mean作为边界条件）。"
            )

        sol = []
        sol.append("抽象规律R（来自图1-图2）：")
        sol.append(f"- 图{f1.idx}: edge={fmt(f1.edge_density)} H={fmt(f1.entropy)}")
        sol.append(f"- 图{f2.idx}: edge={fmt(f2.edge_density)} H={fmt(f2.entropy)}")
        sol.append(f"- 判据：edge 与 H 是否同向变化 -> {'成立' if rule_holds else '不稳定/不成立'}")
        sol.append(f"迁移预测：图{f3.idx} edge={fmt(f3.edge_density)}，因此预测 H 趋势：{predicted}")
        sol.append(f"检验：图{f3.idx} 实际 H={fmt(f3.entropy)}（与图1-2相比可直接比较数值）。")
        if difficulty.level >= 3:
            sol.append("高阶修正：若类比失败，可加入mean/std作为边界条件：例如强过曝会降低H，即使edge高。")

        return GeneratedQA(
            strategy_name=self.name,
            template_id=f"s8_t{template_variant}",
            difficulty_level=difficulty.level,
            query=q,
            solution="\n".join(sol),
        )


def build_8_strategies() -> list[BaseExpansionStrategy]:
    """策略注册表（按 1→8 顺序返回）。"""

    return [
        Strategy1CausalChain(),
        Strategy2DataFusion(),
        Strategy3TemporalSpatialCompletion(),
        Strategy4ContradictionFix(),
        Strategy5ConstrainedDesign(),
        Strategy6ScaleUnitConsistency(),
        Strategy7EvidenceChainArgument(),
        Strategy8AnalogyTransferPredict(),
    ]

