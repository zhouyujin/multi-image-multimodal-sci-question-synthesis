## AI 工具利用记录（时间线）

说明：本文件按时间线记录“你给我的指令 → 我做了什么 → 关键决策/产出”。用于对齐评分项中的 **AI 工具利用（10%）**。

> 备注：部分对话的原始 transcript 在当前运行环境中未能定位到你提供的路径，因此此处采用“任务指令+关键产出”的完整复盘记录（覆盖所有步骤要求与关键变更点）。

---

### 2025-12-20：初始化与总体拆解
- **你的指令**：阅读题目 docx，按评分维度拆解需求，提出分步骤开发方案并采用“确认制”推进。
- **我的动作**：
  - 精读 `【算法题目】多模态多图场景科学数据合成算法工作流实现.docx`
  - 明确 7 步交付路径（数据加载→图片归档→并发生成→文档→一键运行→全量验证）
- **关键决策**：
  - 采用 **适配器架构** 兼容不同 HF 数据集
  - 采用 **JSONL** 统一 raw/processed/generated 三种 schema

---

### 步骤 1：需求对齐与系统设计文档（已确认通过）
- **你的指令**：输出 `docs/系统详细设计文档.md`，覆盖评分维度、架构、schema、接口、非功能、交付清单。
- **我的动作**：完成并写入 `docs/系统详细设计文档.md`。
- **关键产出**：
  - 明确 raw/processed/final 的 JSONL 字段定义与约束
  - 明确并发、重试、限流、可复现采样等非功能要求

---

### 步骤 2：项目骨架与配置层（已确认通过）
- **你的指令**：搭建工程结构、`.env`、配置读取、日志/异常基础组件与配置说明文档。
- **我的动作**：
  - 生成 `.env` 模板
  - 实现 `src/config.py`（env + CLI + JSON 覆盖）
  - 实现 `src/utils/logger.py`、`src/utils/exception.py`
  - 输出 `docs/项目配置说明.md`
- **关键决策**：
  - 自实现 `.env` 解析（减少额外依赖）
  - 日志同时输出到控制台与文件，便于验收排障

---

### 步骤 3：数据加载模块（已确认通过）
- **你的指令**：从 HF 官方数据集加载 ReMI、MMDU；过滤多图样本（≥2）；seed=42 可复现抽样各100条；输出 raw/processed JSONL；附验证报告与 bejson 截图（可占位）。
- **我的动作**：
  - 实现 `src/data_adapters/remi_adapter.py`、`src/data_adapters/mmdu_adapter.py`
  - 实现 `src/data_adapters/build_raw_and_processed.py`
  - 生成 `data/raw/*_raw_100.jsonl`、`data/processed/*_sample_100.jsonl`
  - 输出 `docs/数据加载验证报告.md`
- **关键决策**：
  - ReMI 初始加载避免 OOM：对 image 列 `decode=False` 延迟解码
  - 支持 `--all`：生成“多图候选全量”版本，便于不采样时直接跑全量

---

### 步骤 4：图片归档与路径规范（已确认通过）
- **你的指令**：归档图片到 `data/images/<dataset>/<sample_id>/`，并修正 processed.jsonl 的 `images` 路径；输出路径验证清单。
- **我的动作**：
  - 实现 `src/image/zip_pipeline.py`、`src/image/step4_archive_images.py`
  - 改造 `src/image/archive.py` 解决 MMDU 图片来源为 zip 的问题
  - 生成 `docs/图片路径验证清单.md`
- **关键决策**：
  - MMDU 通过下载 `mmdu_pics.zip` 并按成员路径解压抽取（避免单图下载 404/401）

---

### 步骤 5：问题合成策略 + 并发实现（你已确认通过）
- **你的指令（策略侧）**：
  - 要求“多图强依赖、科学可验证、句式多样、难度分层”
  - 先给 8 个策略设计，再落地成代码，并给生成示例
- **我的动作（阶段性实现）**：
  - 实现并发生成：`src/generator/concurrent.py`
  - 实现 API 客户端：`src/utils/api_client.py`（重试/限流/回退）
  - 实现策略抽象层：`src/generator/strategies/*`
  - 实现生成校验器：`src/generator/validators/*`
  - 生成小样本验收文件：`data/test/generated_test_5.jsonl`
- **关键决策（按你后续“业务语义”要求迭代）**：
  - 将离线策略从“像素特征”改为“业务语义/数据逻辑”驱动（避免围绕颜色/像素）
  - 新增输出校验与自动重生成（保证 `<image>` 对齐与 solution 完整性）
  - 新增在线 5 策略库（对齐差异、融合计算、规则裁决、证据链、缺口补全）

> 注：你后续提出“绕过 .env、直接由我生成 2×100 条结果”，我已在 `data/generated/` 生成两份 jsonl 供你直接验收与使用。

---

### 步骤 6：文档编写（当前步骤）
- **你的指令**：输出根目录 `README.md` 与 `AI工具利用记录.md`，并补齐依赖说明。
- **我的动作（本次交付）**：
  - 新增 `README.md`：包含项目介绍、安装、运行方式、输出格式、创新点、交付清单
  - 新增 `requirements.txt`
  - 新增本文件 `AI工具利用记录.md`

