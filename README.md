## 多图场景多模态科学问题合成工作流（ReMI + MMDU）

本项目实现一个可复现的“多图场景多模态科学问题合成工作流”，覆盖 **数据加载 → 图片归档 → 并发问题合成 → 存储与校验** 的全流程交付。

### 覆盖数据集
- **ReMI**：`mehrankazemi/ReMI`（Hugging Face dataset）
- **MMDU**：`laolao77/MMDU`（Hugging Face dataset）

每个数据集固定随机种子抽样 100 条多图样本（每条图片数 ≥2），并转为统一 JSONL schema。

---

## 目录结构（关键）
- `src/`：代码（数据适配器、图片归档、生成器、并发、校验）
- `data/raw/`：抽样后的原始数据（jsonl）
- `data/processed/`：待合成的标准化数据（jsonl，图片路径为项目内相对路径）
- `data/images/`：归档图片（按数据集/样本ID组织）
- `data/generated/`：最终合成数据（jsonl）
- `docs/`：验证报告与设计文档

---

## 安装与环境

### 依赖安装

```bash
python3 -m pip install -r requirements.txt
```

### （可选）在线 API 配置
若需要走 OpenAI 风格 API（在线生成模式），在根目录 `.env` 配置：

```bash
OPENAI_API_KEY=...
OPENAI_BASE_URL=...
OPENAI_MODEL=...
```

---

## 快速运行（核心脚本）

### 1）数据加载（抽样 100 条）与格式转换
生成：
- `data/raw/ReMI_raw_100.jsonl`、`data/raw/MMDU_raw_100.jsonl`
- `data/processed/ReMI_sample_100.jsonl`、`data/processed/MMDU_sample_100.jsonl`

```bash
python3 -m src.data_adapters.build_raw_and_processed
```

如需对“多图候选全量”生成（不采样）：

```bash
python3 -m src.data_adapters.build_raw_and_processed --all
```

### 2）图片归档与路径修正
归档到 `data/images/<dataset>/<sample_id>/`，并修正 processed.jsonl 中 `images` 路径：

```bash
python3 -m src.image.step4_archive_images
```

### 3）问题合成（并发）

#### 在线模式（推荐：可读图生成）
输出：
- `data/generated/ReMI_sample_100_generate_querys.jsonl`
- `data/generated/MMDU_sample_100_generate_querys.jsonl`

```bash
python3 -m src.generator.run_generate_100 --concurrency 6 --n 3 --difficulty 2 --regen-attempts 2
```

说明：
- 会把本地图片编码为 `data-url` 发送给 OpenAI 风格多模态接口
- 生成后自动校验 `<image>` 对齐、solution 完整性、多图引用等，不合格自动重生成

#### 离线模式（用于无 Key 环境验收）
离线模式基于规则/元信息生成，可用于流程联调与格式验收（不代表最终质量上限）：

```bash
python3 -m src.generator.run_test_5 --difficulty 3
```

---

## 输出 JSONL 格式（最终交付）

每行一个 JSON 对象，字段如下：
- **images**：`list[str]`，图片路径（相对项目根目录）
- **meta**：`dict`，原始元信息（含样本ID、任务类型、原始对话/问题等）
- **querys**：`list[{"query": str, "solution": str}]`，每条至少 3 个

硬约束：
- `query` 内 `<image>` 出现次数必须等于 `len(images)`，且顺序与 `images` 完全一致
- `solution` 必须给出标准答案或可复算步骤（避免无依据猜测）

---

## 创新性说明（面向扩展）
- **策略抽象层**：`src/generator/strategies/base_strategy.py` 定义可插拔策略接口
- **在线 5 策略库**：`src/generator/strategies/online_strategies_5.py` 提供 5 种差异化题型约束（对齐、融合计算、规则裁决、证据链、缺口补全）
- **自动质检与重生成**：`src/generator/validators/output_validators.py` + `src/generator/concurrent.py` 支持不合格自动重生成

---

## 文档与报告
- `docs/系统详细设计文档.md`
- `docs/项目配置说明.md`
- `docs/数据加载验证报告.md`
- `docs/图片路径验证清单.md`
- `docs/问题合成策略说明.md`

---

## 交付物清单（本阶段）
- `README.md`
- `AI工具利用记录.md`
- `requirements.txt`
- `src/` 全部代码
- `data/raw/`、`data/processed/`、`data/images/`、`data/generated/`
- `docs/` 全部文档

