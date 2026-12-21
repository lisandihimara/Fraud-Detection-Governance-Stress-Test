# Credit Card Fraud Detection & Model Governance

**Real-World Stress-Test Series — Episode 04**

An imbalanced-classification experiment exploring why high accuracy is not enough to evaluate a credit-card fraud detection model. This project compares valid modelling approaches, examines precision–recall and decision-threshold trade-offs, demonstrates how target leakage can invalidate an evaluation, and stress-tests model predictions under a hypothetical change in transaction amount.

> **Project status:** Educational / portfolio project. The notebook is designed to run locally against the downloaded dataset. Results are intentionally not pre-filled; all reported metrics must come from an actual run of the notebook.

## Project overview

Credit-card fraud is a rare-event classification problem. In the commonly distributed European Credit Card Fraud Detection dataset, the published description reports **284,807 transactions**, including **492 fraud cases**—approximately **0.172%** of the records. A classifier that predicts every transaction as legitimate could therefore achieve approximately **99.83% accuracy** on the full dataset while detecting **none** of the fraudulent transactions. Accuracy alone can create a misleading impression of model performance.

This project asks:

**Can we trust a fraud-detection model because it reports extremely high accuracy?**

The notebook investigates that question through a reproducible workflow using a majority-class baseline, Logistic Regression, and Random Forest. It evaluates models with metrics that reveal performance on the rare fraud class, selects classification thresholds using validation data, and reserves a separate test partition for final evaluation.

## What this project covers

- **Class imbalance:** quantify the fraud prevalence and visualise the difference between legitimate and fraudulent transactions.
- **Baseline comparison:** establish a `DummyClassifier` majority-class baseline to show why accuracy can be deceptive.
- **Model development:** train Logistic Regression and Random Forest classifiers using class weighting.
- **Leakage-aware preprocessing:** fit scaling within a scikit-learn pipeline using training data only.
- **Threshold selection:** select a decision threshold on the validation partition using F2-score, then evaluate the chosen threshold on the held-out test partition.
- **Imbalanced classification metrics:** report precision, recall, F1, F2, Average Precision, ROC-AUC, balanced accuracy, Brier score, and confusion-matrix counts.
- **Synthetic target-leakage demonstration:** deliberately pass a copy of the target into a demonstration model to show how leakage creates invalid, misleading performance.
- **Sensitivity stress test:** increase transaction `Amount` by 20% in a hypothetical test scenario and examine changes in predicted probabilities and alert rates.
- **Model governance:** document feature availability, evaluation limits, error trade-offs, monitoring considerations, and the risks of drawing deployment conclusions from a historical dataset.

## Dataset

**Dataset:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Dataset contributors:** Machine Learning Group at Université Libre de Bruxelles (ULB) and collaborators; the dataset record identifies the research collaboration with Worldline.  
**Original transaction period:** September 2013; the records cover two days.

The dataset contains the following fields:

| Field | Description |
|---|---|
| `Time` | Seconds elapsed between a transaction and the first transaction in the dataset. It is not a calendar timestamp. |
| `Amount` | Transaction amount. |
| `V1`–`V28` | Anonymised numerical variables obtained through Principal Component Analysis (PCA). The original feature meanings are not provided. |
| `Class` | Target label: `1` = fraud, `0` = legitimate. |

The 28 PCA-derived variables protect the original feature information, but they also limit business-level interpretation. A model may identify predictive patterns in these components, but this project cannot reliably translate a component such as `V14` into a customer, merchant, location, or transaction-behaviour explanation.

### Download and local placement

1. Download the dataset from the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Extract the downloaded archive.
3. Place `creditcard.csv` in the repository's `data/` folder:

```text
FraudDetection-ModelGovernance/
└── data/
    └── creditcard.csv
```

The notebook checks these locations by default:

- `data/creditcard.csv`
- `data/raw/creditcard.csv`
- `creditcard.csv` in the repository root
- `datasets/creditcard.csv`

If the file is stored elsewhere, set `DATA_PATH` in the dataset-loading cell of the notebook to its exact path. For example, on Windows:

```python
from pathlib import Path
DATA_PATH = Path(r"C:\Users\YourName\Downloads\creditcard.csv")
```

The notebook validates the expected column names and data types. If it finds multiple candidate files or an incompatible schema, it stops and asks you to specify the correct file rather than silently choosing one.

**The raw dataset is not included in this repository.** Do not commit `creditcard.csv`, the downloaded ZIP file, or other private/local data. Download it from the source and review the dataset page's current terms and attribution requirements.

## Methodology

### 1. Data validation and exploration

The notebook loads the CSV and checks that the expected columns are present: `Time`, `Amount`, `V1`–`V28`, and `Class`. It also checks numeric data types, missing values, and binary target labels, and reports exact duplicate rows. Duplicate rows are reported rather than automatically deleted because removing records requires a justified data-quality rule.

It then calculates the number and proportion of legitimate and fraudulent transactions and saves a class-distribution plot.

### 2. Feature and target separation

For the valid modelling scenario, the predictors are `Time`, `Amount`, and `V1`–`V28`. The target `Class` is stored separately and explicitly excluded from the feature matrix.

This feature set is used for an educational benchmark. It does **not** establish that every variable would necessarily be available, correctly generated, and approved at the exact moment a live payment would be scored. A production system would need a documented point-in-time feature definition and data pipeline.

### 3. Train, validation, and test split

The notebook uses a stratified **60% training / 20% validation / 20% test** split with a fixed random seed. Stratification keeps the fraud proportion approximately consistent across the three partitions.

- **Training set:** fit model parameters.
- **Validation set:** compare candidate models and select a threshold.
- **Test set:** produce the final held-out evaluation after model and threshold decisions have been made.

This is a random stratified split, not a chronological deployment simulation. Because the data cover only two days, a stronger future-use assessment would require an appropriate time-ordered evaluation and newer out-of-time data.

### 4. Baseline and candidate models

The notebook compares:

| Model | Configuration |
|---|---|
| Dummy baseline | `DummyClassifier(strategy="most_frequent")` |
| Logistic Regression | `StandardScaler` and `LogisticRegression(class_weight="balanced")` in a scikit-learn pipeline |
| Random Forest | 300 trees with `class_weight="balanced_subsample"` |

Class weighting changes how the learning algorithm treats the rare class. This notebook does not use SMOTE or other resampling. Any later resampling experiment should be applied only within training data or training folds—not before the train/test split.

### 5. Threshold selection and evaluation

A model's predicted probability and its final classification decision are different things. The decision threshold controls how many transactions are flagged for review.

For each candidate model, the notebook selects a threshold by maximising **F2-score on the validation partition**. F2 weights recall more heavily than precision. This is an illustrative selection rule, not a business-approved fraud policy. The candidate model is selected using validation Average Precision. The selected threshold and model are then evaluated on the untouched test partition.

The notebook reports:

- Precision — among transactions flagged as fraud, the proportion that are actually fraud.
- Recall — among actual fraud cases, the proportion detected by the model.
- F1-score and F2-score — summaries of the precision/recall balance.
- Average Precision — a summary measure based on the precision–recall curve.
- ROC-AUC and balanced accuracy — additional ranking and classification diagnostics.
- Brier score and a reliability diagram — an initial check of probability calibration.
- Confusion matrix — true positives, false positives, true negatives, and false negatives.
- Predicted-fraud / alert rate — the share of transactions that would be flagged at a given threshold.

Precision–recall evaluation is particularly useful when the positive class is rare. Average Precision is not necessarily identical to every alternative numerical calculation referred to as PR-AUC; use the metric name reported by the notebook when presenting results.

### 6. Model B: intentionally invalid target-leakage demonstration

The dataset documentation does not establish a separate post-transaction field—such as a chargeback result or investigation outcome—with a verified timestamp showing when that information becomes available. It would therefore be misleading to select an arbitrary column and claim that it represents a real post-event feature.

Instead, the notebook creates a synthetic feature called `post_outcome_label_leak` by copying the target `Class`. This feature is then supplied to a small demonstration classifier. Since the model receives the correct answer as an input, the resulting performance is expected to be perfect or effectively perfect.

**This is deliberately invalid. It is not a candidate fraud model, a discovery in the dataset, or a valid benchmark.** It illustrates why target-derived or post-outcome information must never be available to a model at scoring time. A realistic leakage audit would require a data dictionary and timestamped records documenting when every feature is created and becomes available.

### 7. Synthetic +20% transaction-amount stress test

The selected valid model is re-scored after multiplying the `Amount` value of every test record by **1.20**. The notebook compares the original and perturbed predictions, including mean predicted fraud probability and the percentage of transactions flagged at the selected threshold.

This is a hypothetical input-sensitivity exercise. It is **not** an observed fraud event, a realistic attack simulation, or evidence that increasing transaction amount causes fraud. The target labels are not changed, and the model is not retrained for this scenario.

## Results

No model metrics are pre-filled in this README. Run the notebook against your local copy of the dataset and use the values it generates.

After execution, complete the summary below with the actual results from `outputs/model_metrics_test.csv` and `outputs/run_summary.json`:

| Result | Value from your run |
|---|---|
| Dataset rows | `Add actual value` |
| Fraud cases | `Add actual value` |
| Fraud prevalence | `Add actual value` |
| Exact duplicate rows | `Add actual value` |
| Selected valid model | `Add actual value` |
| Validation-selected threshold | `Add actual value` |
| Test precision | `Add actual value` |
| Test recall | `Add actual value` |
| Test F1 / F2 | `Add actual value` |
| Test Average Precision | `Add actual value` |
| Test false positives / false negatives | `Add actual values` |
| Test flagged-transaction rate | `Add actual value` |

Do not publish this table with the placeholder text. Replace every placeholder only after completing a successful run. Report the confusion matrix and the threshold alongside the metrics so that the practical trade-off is clear.

## Repository structure

Recommended layout:

```text
FraudDetection-ModelGovernance/
│
├── data/
│   └── creditcard.csv                      # local dataset; excluded from Git
│
├── outputs/                                # generated by the notebook; excluded by default
│   ├── class_distribution.png
│   ├── model_metrics_test.csv
│   ├── selected_model_confusion_matrix.png
│   ├── precision_recall_curves.png
│   ├── threshold_sensitivity_test.csv
│   ├── threshold_tradeoff.png
│   ├── calibration_curve.png
│   ├── valid_vs_leak_demonstration.csv
│   ├── leakage_demonstration.png
│   ├── amount_plus_20pct_stress_summary.csv
│   ├── amount_plus_20pct_stress_predictions.csv
│   ├── amount_stress_probability_change.png
│   ├── random_forest_feature_importance.csv
│   ├── logistic_regression_coefficients.csv
│   └── run_summary.json
│
├── FraudDetection_ModelGovernance.ipynb
├── README.md
└── .gitignore
```

The notebook creates `outputs/` automatically. Some outputs are only generated when their corresponding analysis cell runs successfully. You may choose to publish selected plots in a tracked folder such as `docs/images/`, but inspect each figure first and do not publish the raw dataset.

## Run the project locally

### Requirements

- Python 3.10–3.12 recommended.
- Jupyter Notebook or Jupyter support in Visual Studio Code.
- Internet access to install Python packages and download the dataset.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/FraudDetection-ModelGovernance.git
cd FraudDetection-ModelGovernance
```

Replace `YOUR_USERNAME` with your GitHub username. If the repository is already on your computer, open that existing folder instead.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn jupyter ipykernel
```

### 4. Add the dataset

Download and extract `creditcard.csv`, then place it in `data/creditcard.csv`. The raw data folder should remain local and must not be committed to GitHub.

### 5. Open and run the notebook

Start Jupyter from the repository root:

```bash
python -m jupyter notebook
```

Open `FraudDetection_ModelGovernance.ipynb` and run the cells **from top to bottom**. Alternatively, open the notebook in VS Code and select the Python interpreter from the `.venv` environment as the notebook kernel.

If the notebook cannot find the CSV, update `DATA_PATH` in the data-loading cell. If the schema check fails, verify that you downloaded the intended dataset and that the CSV header has not been changed.

### 6. Review the generated outputs

After a successful run, inspect the `outputs/` folder. The notebook records the Python and library versions, dataset dimensions, split sizes, selected model, threshold, final test metrics, synthetic leakage demonstration metrics, and stress-test summary in `run_summary.json`.

## Generated outputs

| File | Description |
|---|---|
| `class_distribution.png` | Class counts displayed on a logarithmic scale. |
| `model_metrics_test.csv` | Test-set metrics for the baseline and valid candidate models. |
| `selected_model_confusion_matrix.png` | Confusion matrix for the selected valid model at its validation-selected threshold. |
| `precision_recall_curves.png` | Precision–recall curves for the valid candidate models. |
| `threshold_sensitivity_test.csv` | Precision, recall, F1, F2, and alert rate across selected thresholds. |
| `threshold_tradeoff.png` | Visual comparison of threshold-dependent precision, recall, and alert rate. |
| `calibration_curve.png` | Reliability diagram for the selected candidate model. |
| `valid_vs_leak_demonstration.csv` | Metric comparison between the valid model and the intentionally invalid target-copy demonstration. |
| `leakage_demonstration.png` | Visual illustration of the target-leakage demonstration. |
| `amount_plus_20pct_stress_summary.csv` | Mean predicted probability and flagged rate before and after the synthetic amount perturbation. |
| `amount_plus_20pct_stress_predictions.csv` | Row-level original and perturbed probabilities and flags. |
| `amount_stress_probability_change.png` | Distribution of probability changes from the synthetic stress test. |
| `random_forest_feature_importance.csv` | Random Forest impurity-based feature importance. |
| `logistic_regression_coefficients.csv` | Logistic Regression coefficient values. |
| `run_summary.json` | Reproducibility information and key outputs from the run. |

## Limitations and responsible interpretation

1. **Historical data:** the records cover only two days in September 2013. Results should not be treated as evidence of current fraud patterns or current production performance.
2. **Anonymised predictors:** `V1`–`V28` are PCA-derived variables. Their original business meanings are not available, limiting interpretability.
3. **Limited time information:** `Time` is elapsed seconds from the first transaction, not a calendar timestamp.
4. **Random split:** a stratified random split can distribute nearby transactions across train, validation, and test partitions. It does not measure performance on genuinely later transactions and may not reflect deployment drift.
5. **Feature availability:** the dataset does not provide a full feature-generation timeline. The project cannot prove that every selected input is available at the exact point a production transaction would be scored.
6. **Label timing:** the dataset description does not specify the detailed fraud-label adjudication process or when each label would become available operationally.
7. **Synthetic leakage example:** Model B copies the target into a feature and is invalid by design. Its performance must never be presented as a genuine model result.
8. **Synthetic stress scenario:** the +20% `Amount` change is a hypothetical perturbation, not a causal estimate or a realistic fraud simulation.
9. **Operational trade-offs:** false negatives may allow fraud to go undetected; false positives may inconvenience legitimate customers, block transactions, or increase manual-review workload. An acceptable threshold depends on business costs, customer impact, and investigation capacity—none of which are specified in this dataset.
10. **Not production-ready:** this notebook is an educational modelling and governance exercise, not a deployed fraud-prevention system. Real deployment would require additional validation, privacy and security review, operational controls, human oversight, monitoring, and approval by relevant stakeholders.

## Model governance considerations

Before a fraud model is used operationally, an organisation should be able to answer questions such as:

- What does each feature mean, who owns it, and when is it available?
- Can the complete feature-generation process be reproduced using only information available at decision time?
- How are fraud labels created, corrected, and linked to transaction timestamps?
- How are thresholds approved in relation to false-positive costs, false-negative costs, and review capacity?
- How are data drift, fraud-pattern changes, calibration, and performance monitored over time?
- Who reviews model changes, incidents, overrides, and customer-impact concerns?

The [NIST AI Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1) provides a general structure for governing, mapping, measuring, and managing AI risks. It is used here as a governance reference, not as a claim that this project is certified or compliant with a particular regulatory standard.

## Reproducibility

The notebook sets a fixed random seed (`42`) and records the Python, NumPy, pandas, and scikit-learn versions used in the run. For a reproducible result:

1. Use the same dataset version and verify its source.
2. Run the notebook from the repository root.
3. Keep the random seed unchanged unless intentionally testing a different split.
4. Record the package versions and retain the generated `run_summary.json`.
5. Do not adjust model settings after inspecting test results and then continue to describe the same test results as untouched evaluation.

Re-running with different package versions or data files may produce slightly different results.

## GitHub repository description

Use this in the repository's **About** section:

> Credit Card Fraud Detection — a model governance experiment exploring severe class imbalance, precision–recall evaluation, threshold trade-offs, synthetic target leakage, and prediction sensitivity.

Suggested topics: `fraud-detection`, `machine-learning`, `imbalanced-classification`, `model-governance`, `scikit-learn`, `python`, `credit-card-fraud`.

## Dataset attribution and licensing

- Dataset download: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
- Dataset provenance information: [BERD — Credit Card Fraud Detection dataset record](https://berd-platform.de/records/qcqqe-g6q16), which identifies Worldline and ULB's Machine Learning Group as the creators of the dataset.
- This repository does not redistribute the CSV file. Download the data from its source and follow the current source-page terms, attribution instructions, and licensing conditions.
- Any licence you add to this repository for your own notebook or documentation applies only to the material you own. It does not automatically grant rights to the third-party dataset.

## References

1. Machine Learning Group — ULB and collaborators. [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Kaggle dataset page. Dataset description and field information.
2. Worldline and the Machine Learning Group at ULB. [Credit Card Fraud Detection — dataset record](https://berd-platform.de/records/qcqqe-g6q16). Dataset provenance and description.
3. scikit-learn developers. [Precision–Recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html). Guidance on precision–recall evaluation for imbalanced classification.
4. scikit-learn developers. [Precision, recall, and threshold metrics](https://scikit-learn.org/stable/modules/model_evaluation.html). Classification evaluation documentation.
5. scikit-learn developers. [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html). Guidance on data leakage, preprocessing, and pipelines.
6. National Institute of Standards and Technology. [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, 2023.

---

**Author's note:** This project is part of a portfolio series investigating how data-driven models behave when real-world conditions challenge their assumptions. The emphasis is on careful evaluation, transparent limitations, and responsible interpretation—not on claiming that a single model is ready for deployment.
