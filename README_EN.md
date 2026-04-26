# Discharge Follow-up Compliance Prediction and Loss-to-Follow-up Risk Stratification System

A system that uses LightGBM for binary classification of loss-to-follow-up risk in discharged patients, outputting high-risk patient lists and tiered alert reports to assist follow-up management departments in proactive intervention.

## Project Background

Patients lost to follow-up may be high-risk populations whose disease progression was not detected in time. Follow-up management departments have limited manpower and need to prioritize high-risk patients. This system uses machine learning to predict loss-to-follow-up risk, helping follow-up management departments allocate resources rationally.

## Core Features

- **Multi-format Data Loader**: Supports CSV, Excel, and JSON formats for follow-up data and HIS discharge data
- **Feature Engineering Engine**: Extracts predictive features from patient basic data (age groups, length of stay, costs, procedure counts, etc.)
- **LightGBM Prediction Model**: Binary classification to predict patient loss-to-follow-up risk
- **Loss-to-Follow-up Risk Stratification**: Divides patients into high/medium/low risk tiers
- **HTML Visualization Report**: Generates risk distribution charts, feature importance charts, and high-risk patient lists
- **TypeScript CLI Interactive Tool**: Command-line to view reports, export CSV, view high-risk lists
- **SHAP Explainability Analysis**: Uses SHAP to explain model prediction results and generate feature contribution reports

## Tech Stack

- **Python**: Data processing, feature engineering, LightGBM model training, report generation
- **TypeScript/Node.js**: CLI interactive tool

## Directory Structure

```
followup-compliance-predictor/
├── buymeacoffee.png          # Donation image
├── README.md                 # This file
├── .gitignore                # Git ignore configuration
├── requirements.txt          # Python dependencies
├── package.json              # Node.js dependencies
├── tsconfig.json             # TypeScript configuration
├── src/                      # Python source code
│   ├── __init__.py
│   ├── data/                  # Data loading
│   ├── features/             # Feature engineering
│   ├── model/                # Model training and evaluation
│   ├── reports/              # HTML report generation
│   └── cli/                  # Python CLI
├── cli/                      # TypeScript CLI
├── templates/                # Jinja2 templates
├── data/                     # Sample data
└── output/                   # Output reports
```

## Environment Setup

- Python 3.9+
- Node.js 18+

## Installation

### Python Dependencies

```bash
pip install -r requirements.txt
```

### Node.js Dependencies

```bash
npm install
```

## Usage

### Generate Sample Data

```bash
python -m src.cli.main --generate-data --output-dir ./data
```

### Train Model

```bash
python -m src.cli.main --train --data-dir ./data --output-dir ./output
```

### Predict

```bash
python -m src.cli.main --predict --data-dir ./data --model-path ./output/model.pkl --output-dir ./output
```

### Full Pipeline

```bash
python -m src.cli.main --full --data-dir ./data --output-dir ./output
```

### SHAP Explainability Analysis

```bash
python -m src.cli.main --explain --model-path ./output/model.pkl --data-dir ./data --output-dir ./output
```

SHAP analysis outputs:
- `shap/shap_feature_importance.csv`: Feature importance ranking
- `shap/shap_summary_bar.svg`: SHAP bar chart
- `shap/shap_summary_beeswarm.svg`: SHAP beeswarm chart (shows directionality)
- `shap/shap_report.html`: Complete HTML report
- `shap/patient_shap_details.json`: Risk factor details for each patient

### Using TypeScript CLI

```bash
# View report summary (shows high/medium/low risk patient counts, Top 5 important features)
npx ts-node cli/index.ts summary --data-dir ./output

# Export high-risk patients to CSV
npx ts-node cli/index.ts export-csv --output ./high_risk.csv

# View high-risk patient details (with risk factor interpretation)
npx ts-node cli/index.ts list-high-risk --data-dir ./output --limit 20

# Explain loss-to-follow-up risk factors for a specific patient
npx ts-node cli/index.ts explain-patient --patient-id P001 --data-dir ./output

# View priority follow-up list
npx ts-node cli/index.ts priority-list --data-dir ./output --limit 50

# Filter by department to generate priority follow-up list
npx ts-node cli/index.ts priority-list --data-dir ./output --dept 肿瘤科 --limit 20

# Export priority follow-up list to CSV file
npx ts-node cli/index.ts priority-list --data-dir ./output --limit 50 --output ./priority_followups.csv

# View department risk distribution
npx ts-node cli/index.ts dept-summary --data-dir ./output
```

### CLI Interactive Menu

Running `npx ts-node cli/index.ts` directly enters interactive menu mode with:

1. View report summary
2. Export high-risk patient list
3. View high-risk patient list
4. Generate priority follow-up list
5. View department risk distribution
6. Explain patient risk factors
7. Exit

## Output File Description

| Filename | Description |
|----------|-------------|
| `report.html` | HTML visualization report with risk distribution pie chart, feature importance bar chart, high-risk patient detail table |
| `high_risk_patients.csv` | High-risk patient list (including patient ID, department, risk score, risk tier) |
| `risk_report.csv` | Loss-to-follow-up risk scores and stratification results for all patients |
| `risk_summary.json` | Risk stratification summary statistics (high/medium/low risk patient counts and proportions) |
| `feature_importance.svg` | Feature importance bar chart showing features with greatest contribution to loss-to-follow-up prediction |
| `dept_risk_summary.json` | Department-level loss-to-follow-up risk summary (high/medium/low risk counts and proportions by department) |
| `high_risk_details.json` | High-risk patient details (including top 5 driving risk factors for each patient) |
| `shap/` | SHAP explainability analysis results directory (generated when --explain is used) |

## Report Interpretation Guide

### Risk Stratification Definitions

| Risk Tier | Predicted Loss-to-Follow-up Probability | Recommended Action |
|-----------|----------------------------------------|---------------------|
| **High Risk** | ≥ 0.7 | Priority follow-up, initial contact recommended within this week |
| **Medium Risk** | 0.4 - 0.7 | Regular follow-up, include in routine follow-up plan |
| **Low Risk** | < 0.4 | Routine follow-up, maintain established follow-up cycle |

### Feature Importance Interpretation

`feature_importance.svg` shows features with the greatest contribution to model predictions. Common high predictive power features include:

- **Historical no-show count (no_show_count)**: Patients with prior no-show records are more likely to miss follow-ups again
- **Follow-up response rate (followup_response_rate)**: Lower historical response rate indicates higher loss-to-follow-up risk
- **Days since last follow-up (days_since_last_followup)**: Patients without recent follow-up have elevated risk
- **Length of stay (los)**: Extremely long or short hospital stays may increase loss-to-follow-up risk
- **Total cost (total_cost)**: Cost level correlates with disease severity

### Department Risk Distribution

`dept_risk_summary.json` provides loss-to-follow-up risk comparison across departments, enabling follow-up management departments to:
- Identify high-risk departments and prioritize follow-up resource allocation
- Compare risk levels across different departments to support performance evaluation

## Data Preparation Guide

### Data File Requirements

This system requires two types of data files:

**1. Patient Data** (Required): `patients.csv` / `patients.xlsx` / `patients.json`

| Field Name | Type | Description | Example |
|------------|------|-------------|---------|
| patient_id | string | Unique patient identifier | P001 |
| age | int | Age (years) | 65 |
| gender | string | Gender | Male/Female |
| diagnosis | string | Primary diagnosis | Lung cancer |
| secondary_diagnosis | string | Secondary diagnosis (optional) | Hypertension |
| procedure_count | int | Number of surgical procedures | 2 |
| los | int | Length of stay (days) | 7 |
| total_cost | float | Total cost (CNY) | 25000.00 |
| drug_cost_ratio | float | Drug cost ratio (0-1) | 0.45 |
| icu_flag | int/bool | ICU admission (1=yes, 0=no) | 0 |
| discharge_dept | string | Discharge department | Oncology |
| discharge_date | string | Discharge date | 2026-03-15 |

**2. Follow-up Records** (Optional, used to extract historical follow-up features): `followups.csv` / `followups.xlsx` / `followups.json`

| Field Name | Type | Description | Example |
|------------|------|-------------|---------|
| patient_id | string | Unique patient identifier (linked to patient data) | P001 |
| followup_date | string | Follow-up date | 2026-03-20 |
| followup_result | string | Follow-up result | Compliant/Loss-to-follow-up/Deceased |
| followup_method | string | Follow-up method | Phone/Outpatient/SMS |

### Data File Placement

Place data files in the specified directory and use the `--data-dir` parameter to specify the directory path:

```bash
# Assuming the following directory structure
# data/
# ├── patients.csv
# └── followups.csv

python -m src.cli.main --full --data-dir ./data --output-dir ./output
```

### Sample Data Generation

If no real data is available, use the built-in sample data generation:

```bash
# Generate 1000 patient records with approximately 30% loss-to-follow-up rate
python -m src.cli.main --generate-data --output-dir ./data --n-patients 1000 --no-show-rate 0.3
```

### Data Format Conversion

The system automatically detects file format (CSV/Excel/JSON) without manual specification. Column names are automatically standardized (unified case, spaces removed).

## Data Format Requirements

### Patient Data (CSV/Excel/JSON)

| Field Name | Description |
|------------|-------------|
| patient_id | Patient ID |
| age | Age |
| gender | Gender |
| diagnosis | Primary diagnosis |
| procedure_count | Number of surgical procedures |
| los | Length of stay |
| total_cost | Total cost |
| drug_cost_ratio | Drug cost ratio |
| icu_flag | ICU admission |
| discharge_dept | Discharge department |

### Follow-up Records (CSV/Excel/JSON)

| Field Name | Description |
|------------|-------------|
| patient_id | Patient ID |
| followup_date | Follow-up date |
| followup_result | Follow-up result (Compliant/Loss-to-follow-up/Deceased) |
| followup_method | Follow-up method (Phone/Outpatient/SMS) |

## FAQ

**Q: What is the prediction accuracy?**
A: This system uses LightGBM binary classification and validates the technical approach through simulated data. Actual accuracy depends on data quality, feature engineering effectiveness, and whether real historical follow-up data is used for model training.

**Q: How to adjust risk stratification thresholds?**
A: Modify the threshold parameters in the `stratify_risk` function in `src/model/risk_scorer.py`:
```python
stratify_risk(proba, thresholds={'high': 0.7, 'medium': 0.4})
```
You can also use the `--thresholds` parameter (if implemented).

**Q: What if there is no historical follow-up data?**
A: The system supports prediction using only patient basic data (age, gender, diagnosis, los, total_cost, etc.). When historical follow-up features are missing, the model will primarily rely on patient basic information for prediction, with slightly reduced accuracy.

**Q: How to use real HIS data?**
A: Ensure HIS data contains the required fields for patient data (see "Data Format Requirements"), export data to CSV/Excel/JSON format, and place in the directory specified by `--data-dir`. Column names will be automatically standardized for matching.

**Q: How to perform hyperparameter tuning?**
A: The system provides complete hyperparameter grid search functionality. Use the `src/model/hyperparameter_tuning.py` module:

```python
from src.model.hyperparameter_tuning import tune_and_save
from src.features.engine import build_feature_matrix

# Build feature matrix
X, y = build_feature_matrix(patients_df, followups_df, reference_date='2026-04-01')

# Execute tuning (5-fold cross-validation, 27 parameter combinations)
best_params, results_df = tune_and_save(X, y, output_dir='./config', n_folds=5)
```

Tuning parameter grid:
- `max_depth`: [3, 5, 7]
- `n_estimators`: [100, 200, 300]
- `learning_rate`: [0.01, 0.05, 0.1]

Tuning results are saved to:
- `config/best_params.json`: Optimal parameters
- `config/tuning_results.csv`: Cross-validation results for all parameter combinations
