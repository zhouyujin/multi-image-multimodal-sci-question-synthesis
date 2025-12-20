"""
8 个创新扩展策略（业务语义版）。

设计目标（按用户要求）：
- 多图强依赖：每题必须依赖 ≥2 张图携带的数据/结构信息；
- 业务/科学可验证：离线模式以 meta.label 作为“由图中真实数据推导出的标准答案”进行核对；
- 不关注颜色/像素/格式：图像仅是信息载体，问题聚焦数据关联、业务决策、实际意义解读；
- 格式多样：每个策略提供 3 个不同句式模板；
- 难度分层：difficulty.level=1/2/3 控制是否加入误差、反事实、鲁棒性等要求。
"""

from __future__ import annotations

from typing import Any

from .base_expansion import BaseExpansionStrategy
from .context_extractor import BizContext
from .types import DifficultyProfile, GeneratedQA


def _short(text: str, n: int = 160) -> str:
    t = (text or "").strip().replace("\n", " ")
    return t if len(t) <= n else (t[: n - 1] + "…")


def _ctx_block(ctx: BizContext) -> str:
    task = ctx.task or "未知任务"
    src = _short(_sanitize_text(ctx.source_question), 200) if ctx.source_question else "（meta 未提供原始问题文本）"
    return f"业务场景：{ctx.scenario_hint}；任务域：{task}。\n参考背景（脱敏摘要）：{src}"


def _ans(ctx: BizContext) -> str:
    return str(ctx.label).strip() if ctx.label is not None else ""


def _sanitize_text(text: str) -> str:
    """
    脱敏/去视觉化描述：
    - 删除常见颜色词与“像素/颜色”导向表达，避免问题围绕视觉表现；
    - 保留“对象/指标/约束/规则”等业务语义。
    """

    t = (text or "").replace("\n", " ")
    # 英文颜色
    for w in ["orange", "blue", "red", "purple", "green", "yellow", "black", "white", "grey", "gray", "pink", "brown"]:
        t = t.replace(w, "")
        t = t.replace(w.capitalize(), "")
    # 中文颜色
    for w in ["红色", "蓝色", "绿色", "黄色", "黑色", "白色", "紫色", "橙色", "灰色", "粉色", "棕色", "红", "蓝", "绿", "黄", "黑", "白", "紫", "橙", "灰"]:
        t = t.replace(w, "")
    # 视觉/图像导向词（轻量清理）
    for w in ["pixel", "pixels", "颜色", "像素", "色彩", "RGB", "hue", "saturation"]:
        t = t.replace(w, "")
        t = t.replace(w.capitalize(), "")
    # 多余空格规整
    t = " ".join(t.split())
    return t.strip()


def _infer_image_roles(ctx: BizContext) -> list[str]:
    """
    从 meta.question 中尽量“对齐真实业务语义”，推断每张图承载的信息角色。

    仅做轻量启发式：
    - 在 <imagei> 前后截取一小段描述作为角色
    - 若提取失败，则退化为“图i”
    """

    q = _sanitize_text(ctx.source_question)
    roles: list[str] = []
    for i in range(1, ctx.n_images + 1):
        token = f"<image{i}>"
        pos = q.find(token)
        if pos < 0:
            roles.append(f"图{i}")
            continue
        left = q[max(0, pos - 90) : pos].strip()
        # 取最后一个句子片段
        for sep in [".", "?", "!", ";"]:
            if sep in left:
                left = left.split(sep)[-1].strip()
        # 常见冗余前缀清理
        for prefix in [
            "the image below shows",
            "image below shows",
            "the following image",
            "following image",
            "the image",
            "image",
            "below shows",
            "shows",
            "is",
            ":",
        ]:
            left = left.replace(prefix, " ").strip()
        role = left.strip(" ,") or f"图{i}"
        # 控制长度，避免过长
        role = _short(role, 36)
        roles.append(role)
    return roles


def _task_reasoning_lines(*, ctx: BizContext, roles: list[str], difficulty: DifficultyProfile) -> list[str]:
    """
    生成更“像真实业务答题”的 solution 结构：证据→取数→计算→判定→结论。
    """

    q = (ctx.source_question or "").lower()
    task = (ctx.task or "").lower()
    ans = _ans(ctx)

    lines: list[str] = []
    lines.append("证据：图像是业务数据载体，至少需要结合图1与图2的信息完成推理。")
    if roles:
        # 只展示前 3 个角色，防止太长
        role_show = ", ".join([f"图{i+1}={roles[i]}" for i in range(min(3, len(roles)))])
        lines.append(f"取数：{role_show}（按图中数据读取/统计）。")

    # 任务特化：Schedule（时刻表/下一班）
    if "schedule" in task or ("departure" in q and "current time" in q):
        lines.append("计算：从图1读取当前时间；在图2的发车列表中筛选出“晚于当前时间且最早”的一班。")
        if "destination" in q:
            lines.append(f"判定：该班次对应的目的地城市为 {ans}。")
        elif "train name" in q:
            lines.append(f"判定：该班次对应的车次/列车名为 {ans}。")
        else:
            lines.append(f"结论：按上述筛选规则得到的答案为 {ans}。")
    # 任务特化：Maps（A/B/equal 比较）
    elif ans in {"A", "B", "equal"}:
        lines.append("计算：分别在两张地图（图A/图B）中统计目标对象数量（如指定类型设施/标志），并比较大小。")
        lines.append(f"判定：数量更多的一侧为 {ans}（若相同则为 equal）。")
    # 任务特化：几何成本/用量（GeomCost）
    elif "geomcost" in task or ("price per unit" in q and ("area" in q or "length" in q or "perimeter" in q)):
        lines.append("取数：从图1读取几何尺寸/形状信息；从图2读取单价（单位面积或单位长度）。")
        lines.append("计算：先算面积/周长，再与单价相乘得到总成本/总用量，并按题意四舍五入。")
        lines.append(f"结论：最终结果为 {ans}。")
    # 任务特化：时钟差（Clocks）
    elif "clock" in task or "clocks" in task or "absolute difference" in q:
        lines.append("取数：分别读取两张图上指示的时间点。")
        lines.append("计算：将两时间转换为分钟并求绝对差。")
        lines.append(f"结论：时间差为 {ans} 分钟。")
    # 任务特化：Charts（均值/变化/差值）
    elif "chart" in task or "charts" in task or "mean" in q or "subtract" in q or "changed" in q:
        if "mean" in q:
            lines.append("取数：跨图取出指定对象/系列的统计值，并对齐样本量/口径。")
            lines.append("计算：按题意求均值/加权均值，并按指定精度取整/四舍五入。")
        elif "subtract" in q or "absolute change" in q or "changed" in q:
            lines.append("取数：在图1与图2中定位同一位置/同一指标的数值。")
            lines.append("计算：按题意做差（必要时取绝对值）得到变化幅度。")
        else:
            lines.append("计算：按题意完成跨图对齐与统计计算。")
        lines.append(f"结论：计算结果为 {ans}。")
    else:
        lines.append("计算：按题意对齐口径并完成推导/计算。")
        lines.append(f"结论：标准答案为 {ans}。")

    if difficulty.level >= 3:
        lines.append("误差/鲁棒性：检查单位与时间轴是否一致；对读数误差给出容差或复核步骤。")
    return lines


def _solution_skeleton(*, ctx: BizContext, difficulty: DifficultyProfile) -> str:
    roles = _infer_image_roles(ctx)
    return "\n".join(_task_reasoning_lines(ctx=ctx, roles=roles, difficulty=difficulty))


class Strategy1CausalChain(BaseExpansionStrategy):
    name = "跨图变量控制与因果链推理"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "你需要解释一次“指标变化”的业务原因（不要描述颜色/像素）。\n"
                "请：① 指出对照组/处理组分别对应哪张图，并说明控制变量是什么；\n"
                "② 给出≥3步因果链（变量变化→机制/过程→KPI结果）；\n"
                "③ 输出该KPI的标准答案（单一结论）。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "你是数据分析负责人，需要把“现象图/数据表/规则说明”串成闭环。\n"
                "请输出：主变量 → 两个中间环节 → 最终KPI（含可核对答案）。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请做反事实推理：如果只允许改变一个主变量，其余不变，哪个主变量最可能导致图间KPI差异？\n"
                "要求：写出推理链，并给出最终KPI的可核对答案。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s1_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


class Strategy2DataFusion(BaseExpansionStrategy):
    name = "多图数据融合与量化计算"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请融合多张图中的量化数据，计算一个“跨图派生指标”用于决策。\n"
                "要求：逐步写清楚每一步取数来自哪张图；给出计算步骤；输出最终答案。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "多图分别给出同一对象的不同视角（现象/统计/说明）。\n"
                "请跨图取数并完成量化计算，最后给出该计算结果在业务上的含义与结论值。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请完成“对齐口径→融合取数→量化计算→结论判定”，并给出单一可核对答案。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s2_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


class Strategy3TemporalSpatialCompletion(BaseExpansionStrategy):
    name = "时序 / 空间错位补全推理"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "多图代表同一对象的不同阶段/区域观测，但报告需要补齐一个关键字段。\n"
                "请说明：为了补齐该字段，需要依赖哪两张图的哪些信息，并输出最终应填的结论值（单一答案）。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请对齐多图时间轴/空间位置，推断缺失环节的最小必要变化量，并给出该变化量的数值/结论答案。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请先给出补全假设（如单调/守恒/线性分段），再用多图数据验证假设合理性，最后输出可核对的结论值。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s3_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


class Strategy4ContradictionFix(BaseExpansionStrategy):
    name = "跨图矛盾点辨析与修正"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "多图信息出现表面矛盾（现象 vs 统计/机制）。\n"
                "请：① 指出矛盾发生在哪两张图之间；② 推测最可能的口径遗漏/采样偏差原因；③ 给出修正后应输出的标准答案。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请做一次跨图一致性审计：找出不一致点，并提出最小修正（补充条件/统一单位/对齐时间窗）。\n"
                "最后给出修正后的结论值。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请从“业务规则/物理约束/统计一致性”三条线索定位矛盾根源，并输出：矛盾点 + 修正方案 + 最终单一答案。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s4_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


class Strategy5ConstrainedDesign(BaseExpansionStrategy):
    name = "多图约束下的方案设计"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请在多图给定的资源/参数/安全约束下，设计一个可执行方案以达成目标。\n"
                "要求：列出关键约束来自哪张图，并给出最终必须满足的核心结果（单一可核对答案）。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "把图中的限制条件转写成可计算约束（阈值/容量/不等式），并给出满足约束的方案。\n"
                "输出：方案 + 验证步骤 + 最终答案。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "进行多目标方案设计：既要满足目标指标，又要满足成本/风险上限。\n"
                "请给出最优/可行方案并输出关键结果值。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s5_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


class Strategy6ScaleUnitConsistency(BaseExpansionStrategy):
    name = "跨图尺度 / 单位转换与一致性验证"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "多图使用不同尺度/单位/坐标轴口径。\n"
                "请先完成单位/尺度转换，再验证数据一致性，最后输出需要提交的结论值。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请完成“单位统一→一致性检验→误差率评估”，输出：转换后的关键量 + 判定标准 + 最终答案。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请给出一个可执行的跨图口径对齐流程，并据此给出最终单一可核对答案。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s6_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


class Strategy7EvidenceChainArgument(BaseExpansionStrategy):
    name = "多图证据链整合与结论论证"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请从多图抽取不同类型证据（现象/数据/规则或机制），形成证据链来论证一个结论。\n"
                "最后给出需要提交的标准答案。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请按“现象→数据→机制/规则”顺序写出论证链，并指出一个可能误差来源。\n"
                "输出：论证链 + 误差来源 + 最终答案。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "把每张图当作一条证据：一条界定对象/条件，一条给出关键数值，一条给出判定规则。\n"
                "综合证据链得到唯一结论值。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s7_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


class Strategy8AnalogyTransferPrediction(BaseExpansionStrategy):
    name = "跨图类比迁移与未知预测"

    def generate_one(self, *, images: list[str], ctx: BizContext, meta: dict[str, Any], difficulty: DifficultyProfile, template_variant: int) -> GeneratedQA:
        ph = self._imgs_placeholder(len(images))
        bg = _ctx_block(ctx)
        roles = _infer_image_roles(ctx)
        roles_line = "；".join([f"图{i+1}：{roles[i]}" for i in range(min(len(roles), len(images)))])
        if template_variant == 0:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请从图1-图2总结可迁移规律，并迁移到图3所代表的新场景做预测。\n"
                "要求：写出类比成立条件、为什么成立，并给出最终预测值（单一答案）。"
            )
        elif template_variant == 1:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "请做“类比→外推→可行性校验”：先基于前两张图给出规律，再预测第三张图的结果，最后给出验证标准。\n"
                "输出：预测结果 + 验证标准 + 答案。"
            )
        else:
            q = (
                f"{ph}\n{bg}\n"
                f"信息角色提示：{roles_line}\n"
                "当新场景可能存在反常/非线性时，直接套用旧规律可能失败。\n"
                "请指出旧规律适用边界，并在边界内给出对新场景的预测值（单一可核对答案）。"
            )
        return GeneratedQA(strategy_name=self.name, template_id=f"s8_t{template_variant}", difficulty_level=difficulty.level, query=q, solution=_solution_skeleton(ctx=ctx, difficulty=difficulty))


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
        Strategy8AnalogyTransferPrediction(),
    ]

