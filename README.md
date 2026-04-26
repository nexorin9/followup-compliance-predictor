# 出院随访依从性预测与失访风险分层系统

出院随访依从性预测与失访风险分层系统 — 用 LightGBM 对出院患者进行失访风险二分类预测，输出高风险失访患者清单和分层预警报表，辅助随访管理部门主动干预。

## 项目背景

失访患者可能是疾病进展未被及时发现的高危人群。随访管理部门人力有限，需要优先干预高风险患者。本系统通过机器学习预测失访风险，帮助随访管理部门合理分配资源。

## 核心功能

- **多格式数据加载器**：支持 CSV、Excel、JSON 三种格式的随访数据和 HIS 出院数据
- **特征工程引擎**：从患者基础数据中提取预测特征（年龄分段、住院天数、费用、手术数量等）
- **LightGBM 预测模型**：二分类预测患者失访风险
- **失访风险分层**：将患者分为高/中/低风险层
- **HTML 可视化报告**：生成风险分布图、特征重要性图、高风险患者清单
- **TypeScript CLI 交互工具**：命令行查看报告、导出 CSV、查看高风险列表
- **SHAP 可解释性分析**：使用 SHAP 解释模型预测结果，生成特征贡献度报告

## 技术栈

- **Python**：数据处理、特征工程、LightGBM 模型训练、报告生成
- **TypeScript/Node.js**：CLI 交互工具

## 目录结构

```
followup-compliance-predictor/
├── buymeacoffee.png          # 打赏图片
├── README.md                 # 本文件
├── .gitignore                # Git 忽略配置
├── requirements.txt          # Python 依赖
├── package.json              # Node.js 依赖
├── tsconfig.json             # TypeScript 配置
├── src/                      # Python 源代码
│   ├── __init__.py
│   ├── data/                  # 数据加载
│   ├── features/             # 特征工程
│   ├── model/                # 模型训练与评估
│   ├── reports/              # HTML 报告生成
│   └── cli/                  # Python CLI
├── cli/                      # TypeScript CLI
├── templates/                # Jinja2 模板
├── data/                     # 示例数据
└── output/                   # 输出报告
```

## 环境准备

- Python 3.9+
- Node.js 18+

## 安装

### Python 依赖

```bash
pip install -r requirements.txt
```

### Node.js 依赖

```bash
npm install
```

## 使用方法

### 生成模拟数据

```bash
python -m src.cli.main --generate-data --output-dir ./data
```

### 训练模型

```bash
python -m src.cli.main --train --data-dir ./data --output-dir ./output
```

### 预测

```bash
python -m src.cli.main --predict --data-dir ./data --model-path ./output/model.pkl --output-dir ./output
```

### 完整流程

```bash
python -m src.cli.main --full --data-dir ./data --output-dir ./output
```

### SHAP 可解释性分析

```bash
python -m src.cli.main --explain --model-path ./output/model.pkl --data-dir ./data --output-dir ./output
```

SHAP 分析输出：
- `shap/shap_feature_importance.csv`：特征重要性排名
- `shap/shap_summary_bar.svg`：SHAP 条形图
- `shap/shap_summary_beeswarm.svg`：SHAP 蜂群图（显示方向性）
- `shap/shap_report.html`：完整 HTML 报告
- `shap/patient_shap_details.json`：每个患者的风险因子详情

### 使用 TypeScript CLI

```bash
# 查看报告汇总（显示高/中/低风险人数、Top 5 重要特征）
npx ts-node cli/index.ts summary --data-dir ./output

# 导出高风险患者 CSV
npx ts-node cli/index.ts export-csv --output ./high_risk.csv

# 查看高风险患者详情（含风险因子解读）
npx ts-node cli/index.ts list-high-risk --data-dir ./output --limit 20

# 解释指定患者的失访风险因子
npx ts-node cli/index.ts explain-patient --patient-id P001 --data-dir ./output

# 查看优先级随访清单
npx ts-node cli/index.ts priority-list --data-dir ./output --limit 50

# 按科室过滤生成优先随访清单
npx ts-node cli/index.ts priority-list --data-dir ./output --dept 肿瘤科 --limit 20

# 导出优先级随访清单到 CSV 文件
npx ts-node cli/index.ts priority-list --data-dir ./output --limit 50 --output ./priority_followups.csv

# 查看科室风险分布
npx ts-node cli/index.ts dept-summary --data-dir ./output
```

### CLI 交互式菜单

直接运行 `npx ts-node cli/index.ts` 可进入交互式菜单模式，支持：

1. 查看报告汇总
2. 导出高风险患者清单
3. 查看高风险患者列表
4. 生成优先随访清单
5. 查看科室风险分布
6. 解释患者风险因子
7. 退出

## 输出文件说明

| 文件名 | 说明 |
|--------|------|
| `report.html` | HTML 可视化报告，包含风险分布饼图、特征重要性条形图、高风险患者明细表 |
| `high_risk_patients.csv` | 高风险患者清单（含患者ID、科室、风险评分、风险等级） |
| `risk_report.csv` | 全部患者的失访风险评分和分层结果 |
| `risk_summary.json` | 风险分层汇总统计（高/中/低风险人数和比例） |
| `feature_importance.svg` | 特征重要性条形图，展示对失访预测贡献最大的特征 |
| `dept_risk_summary.json` | 科室维度失访风险汇总（各科室高/中/低风险人数和比例） |
| `high_risk_details.json` | 高风险患者详情（含每位患者的前5个驱动风险因子） |
| `shap/` | SHAP 可解释性分析结果目录（启用 --explain 时生成） |

## 报告解读说明

### 风险分层定义

| 风险等级 | 预测失访概率 | 建议措施 |
|----------|--------------|----------|
| **高风险** | ≥ 0.7 | 优先随访，建议本周内完成首次随访联系 |
| **中风险** | 0.4 - 0.7 | 定期随访，纳入常规随访计划 |
| **低风险** | < 0.4 | 常规随访，保持既定随访周期 |

### 特征重要性解读

`feature_importance.svg` 展示对模型预测贡献最大的特征。常见的高预测力特征包括：

- **历史失访次数（no_show_count）**：既往有失访记录的患者更可能再次失访
- **随访响应率（followup_response_rate）**：历史响应率越低，失访风险越高
- **最近随访距今天数（days_since_last_followup）**：久未随访的患者风险升高
- **住院天数（los）**：住院时间过长或过短均可能增加失访风险
- **总费用（total_cost）**：费用水平与疾病严重程度相关

### 科室风险分布

`dept_risk_summary.json` 提供各科室的失访风险对比，便于随访管理部门：
- 识别高风险科室，重点配置随访资源
- 对比不同科室的风险水平，支持绩效考评

## 数据准备说明

### 数据文件要求

本系统需要两类数据文件：

**1. 患者数据**（必需）：`patients.csv` / `patients.xlsx` / `patients.json`

| 字段名 | 类型 | 说明 | 示例 |
|--------|------|------|------|
| patient_id | string | 患者唯一标识 | P001 |
| age | int | 年龄（岁） | 65 |
| gender | string | 性别 | 男/女 |
| diagnosis | string | 主要诊断 | 肺癌 |
| secondary_diagnosis | string | 次要诊断（可选） | 高血压 |
| procedure_count | int | 手术操作数量 | 2 |
| los | int | 住院天数 | 7 |
| total_cost | float | 总费用（元） | 25000.00 |
| drug_cost_ratio | float | 药占比（0-1） | 0.45 |
| icu_flag | int/bool | 是否入住ICU（1=是，0=否） | 0 |
| discharge_dept | string | 出院科室 | 肿瘤科 |
| discharge_date | string | 出院日期 | 2026-03-15 |

**2. 随访记录**（可选，用于提取历史随访特征）：`followups.csv` / `followups.xlsx` / `followups.json`

| 字段名 | 类型 | 说明 | 示例 |
|--------|------|------|------|
| patient_id | string | 患者唯一标识（需与患者数据关联） | P001 |
| followup_date | string | 随访日期 | 2026-03-20 |
| followup_result | string | 随访结果 | 依从/失访/死亡 |
| followup_method | string | 随访方式 | 电话/门诊/短信 |

### 数据文件放置位置

将数据文件放入指定目录后，使用 `--data-dir` 参数指定目录路径：

```bash
# 假设数据目录结构如下
# data/
# ├── patients.csv
# └── followups.csv

python -m src.cli.main --full --data-dir ./data --output-dir ./output
```

### 模拟数据生成

如无真实数据，可使用系统自带的模拟数据生成功能：

```bash
# 生成 1000 条患者数据，失访率约 30%
python -m src.cli.main --generate-data --output-dir ./data --n-patients 1000 --no-show-rate 0.3
```

### 数据格式转换

系统自动识别文件格式（CSV/Excel/JSON），无需手动指定。列名会自动标准化（统一大小写、去除空格）。

## 数据格式要求

### 患者数据（CSV/Excel/JSON）

| 字段名 | 说明 |
|--------|------|
| patient_id | 患者ID |
| age | 年龄 |
| gender | 性别 |
| diagnosis | 主要诊断 |
| procedure_count | 手术操作数量 |
| los | 住院天数 |
| total_cost | 总费用 |
| drug_cost_ratio | 药占比 |
| icu_flag | 是否入住ICU |
| discharge_dept | 出院科室 |

### 随访记录（CSV/Excel/JSON）

| 字段名 | 说明 |
|--------|------|
| patient_id | 患者ID |
| followup_date | 随访日期 |
| followup_result | 随访结果（依从/失访/死亡） |
| followup_method | 随访方式（电话/门诊/短信） |

## 常见问题

**Q: 预测准确率如何？**
A: 本系统使用 LightGBM 二分类，通过模拟数据验证技术路径。实际准确率取决于数据质量、特征工程效果和是否使用真实历史随访数据训练模型。

**Q: 如何调整风险分层阈值？**
A: 可以在 `src/model/risk_scorer.py` 中修改 `stratify_risk` 函数的阈值参数：
```python
stratify_risk(proba, thresholds={'high': 0.7, 'medium': 0.4})
```
也可以使用 `--thresholds` 参数（如果已实现）。

**Q: 没有历史随访数据怎么办？**
A: 系统支持只使用患者基础数据（age, gender, diagnosis, los, total_cost 等）进行预测。缺少历史随访特征时，模型将主要依赖患者基础信息进行预测，准确率可能略有下降。

**Q: 如何使用真实 HIS 数据？**
A: 确保 HIS 数据包含患者数据必要的字段（见「数据格式要求」），将数据导出为 CSV/Excel/JSON 格式，放置到 `--data-dir` 指定目录即可。列名会自动标准化匹配。

**Q: 如何进行超参数调优？**
A: 系统提供完整的超参数网格搜索功能。使用 `src/model/hyperparameter_tuning.py` 模块：

```python
from src.model.hyperparameter_tuning import tune_and_save
from src.features.engine import build_feature_matrix

# 构建特征矩阵
X, y = build_feature_matrix(patients_df, followups_df, reference_date='2026-04-01')

# 执行调优（5 折交叉验证，27 组参数组合）
best_params, results_df = tune_and_save(X, y, output_dir='./config', n_folds=5)
```

调优参数网格：
- `max_depth`: [3, 5, 7]
- `n_estimators`: [100, 200, 300]
- `learning_rate`: [0.01, 0.05, 0.1]

调优结果保存在：
- `config/best_params.json`：最优参数
- `config/tuning_results.csv`：所有参数组合的交叉验证结果

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
