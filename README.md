# 社区糖尿病风险筛查 · MLOps 项目实战

按课程教师版讲义《架构设计与分步开发方案》的做法，从 `incident.db` 原始库出发，
跑通「数据 → 训练 → 解释 → 模型包 → 服务 → 漂移监控 → 自动预警 → 人工处置」的完整闭环。

> 仅用于分诊，不构成诊断。

## 一、这是什么

一个可交付、可复现、能被检查的机器学习项目：

- **数据**：严格时点（strict PIT）口径，只用预测那一刻已经存在的信息；
- **模型**：逻辑回归基线，按化验名额（前 15%）标定决策阈值，而不是默认 0.5；
- **解释**：线性精确 SHAP + 树模型 `explain_auto`，贡献可严格加回模型原始输出（有测试）；
- **服务**：FastAPI，只加载模型包，不导入训练代码；四项指纹校验任一不符即拒绝加载；
- **监控**：PSI 漂移检测，明显漂移退出码 2；预测记录带 schema 版本落盘；
- **预警**：四级分档（OK/WARN/ALERT/CRITICAL）+ 冷却去重 + 多渠道分发，参考指纹不符拒绝计算；
- **处置**：告警可确认/关闭/重开，事件溯源留痕；关闭释放冷却，持续漂移可再次通知；
- **看板**：6 个单文件零依赖 HTML（SHAP / 单患者 / PSI / 模型对比 / 解释分歧 / 预警处置）。

## 二、快速开始

```bash
# 1. 环境
python -m venv .venv
uv pip install --python .venv/Scripts/python.exe -e . -r requirements.txt  # 或 pip install -e .

# 2. 放入原始数据（不进 Git）
cp <课程数据>/incident.db data/raw/incident.db

# 3. 一键验收（质量门七步全绿）
.venv/Scripts/python scripts/ci.py

# 4. 端到端
.venv/Scripts/python scripts/drisk.py prepare     # 构建 + 冻结 manifest
.venv/Scripts/python scripts/drisk.py train       # 训练 + 评估 + 发模型包
.venv/Scripts/python scripts/drisk.py serve       # 启动服务 http://127.0.0.1:8000
.venv/Scripts/python scripts/drisk.py monitor     # 漂移检测

# 5. 自动预警 + 人工处置
.venv/Scripts/python scripts/psi_alert.py --check       # CI 干跑，不落盘
.venv/Scripts/python scripts/psi_alert.py --reset       # 正式跑一次，出 artifacts 看板
.venv/Scripts/python scripts/alert_workflow.py list     # 待处置告警
.venv/Scripts/python scripts/alert_workflow.py ack <ID> --operator 张三
.venv/Scripts/python scripts/alert_workflow.py close <ID> --operator 张三 --note 已核实
```

接口：
- `GET /health`、`GET /v1/model`（当前模型、阈值、策略、输入列、指标）
- `POST /api/v1/predictions`（字段级 422，响应含 `request_id` / 分数 / 分层 / 主要因素）

## 三、实测结果（2026-11-29，真实 incident.db）

数据：
- 训练 53,162 条（阳性 6,325，患病率 11.90%）；验证 16,677 条（阳性 1,638，9.82%）
- 19 个输入字段 → 23 个模型列（8 数值 + 4 派生 + 11 编码）

指标（验证集，名额 15%）：

| 指标 | 值 | 指标 | 值 |
|---|---|---|---|
| ROC AUC | 0.9104 | AP (PR-AUC) | 0.5843 |
| 名额内精确率 | 0.4808 | 名额内召回 | 0.7344 |
| Lift | 4.90 | Brier | 0.0569 |
| 名额内 F1 | 0.5802 | 特异性 | 0.9692 |

决策阈值：`capacity_quantile` 在验证分数 85% 分位标定，final15 完整精度 `0.145913563547828`（不四舍五入）。

HistGBDT 对照（同数据同预处理，已打包过质量门）：AP 0.6411 / ROC 0.9388 /
名额内精确率 0.5160 / 召回 0.7882，阈值 `0.16510986291087051`。

**口径说明**：讲义第 0 阶段 v2 的冻结集是训练 32,632 / 验证 13,067、AP 0.766；
本项目标签口径稍宽（窗口 90 天 + 报告延迟 30 天内任一阳性化验即判 1，未化验且窗口成熟判 0），
因此样本量与指标不同。所有数字均为本地真实运行所得，可在自己的 `incident.db` 上复现。

## 四、目录与分层

```
packages/drisk_core/       注册表 · 特征目录 · 决策策略 · 特征工程 · 解释 · ModelBundle
packages/drisk_training/   配置 · 数据 · 标签 · 指标 · 训练 · 监控 · 预警 · 人工处置
packages/drisk_api/        predictor · 预测记录 · FastAPI 接口
configs/                   base.yaml + features.yaml + monitoring.yaml + 三个实验配置
tests/                     unit / data / architecture / integration（30 条）
scripts/                   drisk CLI + ci.py 质量门 + psi_alert.py + alert_workflow.py
artifacts/                 6 个看板 + 预警报告/审计/索引（运行时生成，不进 Git）
```

注：`artifacts/` 由脚本产出，`.gitignore` 已排除；仓库只收源码、配置、测试与文档。

依赖方向：前端 → 服务 → 训练 → 核心（只有 core 无内部依赖）。架构测试守这条规则：
服务包不得 import 训练包，core 不得 import 上层包，禁止 `sys.path` / `os.chdir`。

## 五、讲义做法对照

| 讲义要点 | 本项目落点 |
|---|---|
| 五份契约 | ① manifest `artifacts/manifest.json` ② 评估 `evaluation.json` ③ ModelBundle `artifacts/final15/` ④ OpenAPI ⑤ 预测记录 `predictions.jsonl` |
| 注册表必设五类 | `core/registry.py`：MODELS / DATASET_BUILDERS / METRICS / DECISION_POLICIES / GATES |
| 一份 features.yaml 派生六样 | `configs/features.yaml` → 模型输入列 / 请求模型 / 数据契约 / 显示中文名 / catalog_hash |
| 两种名额口径分开 | `capacity_quantile` 与 `fixed_threshold` 分注册，阈值完整 float 精度 |
| SHAP 三条要求 | `explain_linear`：给基准值+贡献、可加回原始输出（单测）、中文名显示 |
| 四项指纹校验 | `ModelBundle.verify`：catalog_hash / feature_code_hash / runtime / decision_policy |
| 数据泄漏防住 | `known_diabetes` 等 10 个禁用字段不进模型；age 按随访时点算，不用 as_of |
| 漂移检测 | `monitoring/drift.py`：PSI 数值/类别两种，alert 退出码 2，参考指纹不符拒绝运行 |
| 漂移自动预警 | `monitoring/alerts.py` + `configs/monitoring.yaml`：四级分档、冷却去重、console/jsonl/webhook 分发 |
| 告警人工处置 | `monitoring/workflow.py`：确认/关闭/重开状态机、事件溯源、关闭释放冷却 |
| 树模型可解释 | `explain_auto`：线性走精确解，树模型走 `shap.TreeExplainer`，贡献统一在 logit 空间 |

## 六、复用声明

数据来自课程提供的 `incident.db`（唯一原始库，不进 Git）。工程做法（分层、注册表、
特征目录、决策策略、ModelBundle、严格时点、质量门）参照课程教师版讲义，
本项目代码为独立实现。未使用他人作业代码或课程标准仓库源码。
