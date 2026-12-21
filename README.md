# Credit Card Fraud Detection & Model Governance

**Real-World Stress-Test Series — Episode 04**

An imbalanced-classification experiment exploring why high accuracy is not enough to evaluate a credit-card fraud detection model. This project compares valid modelling approaches, examines precision–recall and decision-threshold trade-offs, demonstrates how target leakage can invalidate an evaluation, and stress-tests model predictions under a hypothetical change in transaction amount.

> **Project status:** Educational / portfolio project. The notebook has been executed locally against the Kaggle Credit Card Fraud Detection dataset (`creditcard.csv`), and all metrics reported below come directly from that verified run (`random_state = 42`; Python `3.14.3`, pandas `3.1.2`, NumPy `2.5.5`, scikit-learn `1.10.0`). It is not a production fraud-prevention system.

## Project overview

Credit-card fraud is a rare-event classification problem. In the European Credit Card Fraud Detection dataset, the records contain **284,807 transactions**, including **492 fraud cases** (**0.1727%**) and **284,315 legitimate transactions** (**99.8273%**). A classifier that predicts every transaction as legitimate achieves **99.83% accuracy** on the held-out test set while detecting **none** of the fraudulent transactions. Accuracy alone can create a misleading impression of model performance.

This project asks:

**Can we trust a fraud-detection model because it reports extremely high accuracy?**

The notebook investigates that question through a reproducible workflow using a majority-class baseline, Logistic Regression, and Random Forest. It evaluates models with metrics that reveal performance on the rare fraud class, selects classification thresholds using validation data, and reserves a separate test partition for final evaluation.

## What this project covers

- **Class imbalance:** quantify the fraud prevalence (`0.1727%`), audit exact duplicate rows (`1,081`), and visualise the difference between legitimate and fraudulent transactions.
- **Baseline comparison:** establish a `DummyClassifier` majority-class baseline to show why accuracy can be deceptive.
- **Model development:** train class-weighted Logistic Regression and Random Forest classifiers without resampling.
- **Leakage-aware preprocessing:** fit scaling within a scikit-learn `Pipeline` using training data only.
- **Threshold selection:** select a decision threshold on the validation partition by maximising F2-score, then evaluate the chosen model and threshold on the untouched test partition.
- **Imbalanced classification metrics:** report precision, recall, F1, F2, Average Precision, ROC-AUC, balanced accuracy, Brier score, reliability curve, and confusion-matrix counts.
- **Synthetic target-leakage demonstration:** deliberately pass a copy of the target into a demonstration classifier to show how leakage creates invalid, misleading performance.
- **Sensitivity stress test:** increase transaction `Amount` by 20% in a hypothetical test scenario and examine aggregate and row-level changes in predicted probabilities and alert rates.
- **Feature diagnostics:** inspect Random Forest impurity-based feature importance alongside standardised Logistic Regression coefficients to understand model drivers and sensitivity.
- **Model governance:** document feature availability, evaluation limits, error trade-offs, monitoring considerations, and the risks of drawing deployment conclusions from a historical dataset.

## Dataset

**Dataset:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Dataset contributors:** Machine Learning Group at Université Libre de Bruxelles (ULB) and collaborators; the dataset record identifies the research collaboration with Worldline.  
**Original transaction period:** September 2013; the records cover two days (`Time` ranges from `0.0` to `172,792.0` seconds, or `48.00` hours).

### Verified dataset summary

| Property | Value |
|---|---|
| Total rows / columns | `284,807` / `31` |
| Missing values | `0` |
| Legitimate transactions (`Class = 0`) | `284,315` (`99.8273%`) |
| Fraudulent transactions (`Class = 1`) | `492` (`0.1727%`) |
| Exact duplicate rows | `1,081` (`1,062` legitimate, `19` fraud; retained for analysis) |
| `Time` range | `0.0` – `172,792.0` seconds (`48.00` hours) |
| `Amount` range (median / mean) | `0.00` – `25,691.16` (`22.00` / `88.35`) |

### Fields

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
Fraud-Detection-Governance-Stress-Test/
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

It then calculates the number and proportion of legitimate and fraudulent transactions and saves a logarithmic class-distribution plot.

### 2. Feature and target separation

For the valid modelling scenario, the predictors are `Time`, `Amount`, and `V1`–`V28`. The target `Class` is stored separately and explicitly excluded from the feature matrix.

This feature set is used for an educational benchmark. It does **not** establish that every variable would necessarily be available, correctly generated, and approved at the exact moment a live payment would be scored. A production system would need a documented point-in-time feature definition and data pipeline.

### 3. Train, validation, and test split

The notebook uses a stratified **60% training / 20% validation / 20% test** split with `random_state = 42`. Stratification keeps the fraud proportion consistent across the three partitions:

| Partition | Rows | Share | Fraud cases | Fraud rate |
|---|---:|---:|---:|---:|
| Training | `170,883` | 60% | `295` | `0.1726%` |
| Validation | `56,962` | 20% | `99` | `0.1738%` |
| Test (held out) | `56,962` | 20% | `98` | `0.1720%` |

- **Training set:** fit model parameters and preprocessing scalers.
- **Validation set:** compare candidate models (by Average Precision) and select decision thresholds (by F2-score).
- **Test set:** produce the final held-out evaluation after model and threshold decisions have been made.

This is a random stratified split, not a chronological deployment simulation. Because the data cover only two days, a stronger future-use assessment would require an appropriate time-ordered evaluation and newer out-of-time data.

### 4. Baseline and candidate models

The notebook compares:

| Model | Configuration |
|---|---|
| Dummy baseline | `DummyClassifier(strategy="most_frequent")` |
| Logistic Regression | `Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42))])` |
| Random Forest | `RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=42)` |

Class weighting changes how the learning algorithm treats the rare class. This notebook does not use SMOTE or other resampling. Any later resampling experiment should be applied only within training data or training folds—not before the train/test split.

### 5. Threshold selection and evaluation

A model's predicted probability and its final classification decision are different things. The decision threshold controls how many transactions are flagged for review.

For each candidate model, the notebook selects a threshold by maximising **F2-score on the validation partition** (via `precision_recall_curve`). F2 weights recall more heavily than precision. This is an illustrative selection rule, not a business-approved fraud policy. The candidate model is selected using **validation Average Precision**. The selected threshold and model are then evaluated on the untouched test partition.

The notebook reports:

- Precision — among transactions flagged as fraud, the proportion that are actually fraud.
- Recall — among actual fraud cases, the proportion detected by the model.
- F1-score and F2-score — summaries of the precision/recall balance.
- Average Precision — a summary measure based on the precision–recall curve.
- ROC-AUC and balanced accuracy — additional ranking and classification diagnostics.
- Brier score and a reliability diagram (`n_bins=10`, quantile strategy) — an initial check of probability calibration.
- Confusion matrix — true positives, false positives, true negatives, and false negatives.
- Predicted-fraud / alert rate — the share of transactions that would be flagged at a given threshold.

Precision–recall evaluation is particularly useful when the positive class is rare. Average Precision is not necessarily identical to every alternative numerical calculation referred to as PR-AUC; this README uses the exact metric name reported by the notebook.

### 6. Model B: intentionally invalid target-leakage demonstration

The dataset documentation does not establish a separate post-transaction field—such as a chargeback result or investigation outcome—with a verified timestamp showing when that information becomes available. It would therefore be misleading to select an arbitrary column and claim that it represents a real post-event feature.

Instead, the notebook creates a synthetic feature called `post_outcome_label_leak` by copying the target `Class` and supplies it to a `DecisionTreeClassifier(max_depth=1, random_state=42)`. Since the model receives the correct answer as an input, the resulting performance is perfect by construction.

**This is deliberately invalid. It is not a candidate fraud model, a discovery in the dataset, or a valid benchmark.** It illustrates why target-derived or post-outcome information must never be available to a model at scoring time. A realistic leakage audit would require a data dictionary and timestamped records documenting when every feature is created and becomes available.

### 7. Synthetic +20% transaction-amount stress test

The selected valid model (Random Forest) is re-scored after multiplying the `Amount` value of every test record by **1.20**. The notebook compares the original and perturbed predictions, including mean predicted fraud probability, percentage of transactions flagged at the selected threshold, and row-level changes.

This is a hypothetical input-sensitivity exercise. It is **not** an observed fraud event, a realistic attack simulation, or evidence that increasing transaction amount causes fraud. The target labels are not changed, and the model is not retrained for this scenario.

## Results

All metrics below are generated from the local execution recorded in `outputs/run_summary.json` and the accompanying CSV files in `outputs/` (`random_state = 42`). Exact duplicate counts and confusion-matrix row counts were cross-checked directly against `creditcard.csv`.

### Summary table

| Result | Value from verified run |
|---|---|
| Dataset rows | `284,807` (`31` columns) |
| Fraud cases | `492` |
| Fraud prevalence | `0.1727%` |
| Exact duplicate rows | `1,081` (`19` fraud; retained for analysis) |
| Selected valid model | **Random Forest** (chosen by validation Average Precision) |
| Validation-selected threshold | `0.079863` (max validation F2) |
| Test precision | `67.72%` (`0.6772`) |
| Test recall | `87.76%` (`0.8776`) |
| Test F1 / F2 | `0.7644` / `0.8285` |
| Test Average Precision | `0.8602` |
| Test false positives / false negatives | `41` FP / `12` FN (`86` TP / `56,823` TN; test `n = 56,962`) |
| Test flagged-transaction rate | `0.223%` (`127 / 56,962`; ~`1 in 449`) |

### Held-out test set model comparison (`n = 56,962`; 98 fraud, 56,864 legitimate)

| Metric | Dummy Baseline | Logistic Regression | Random Forest (Selected) |
|---|---:|---:|---:|
| Threshold | `0.500000` | `0.999746` | `0.079863` |
| Accuracy | `99.83%` | `99.90%` | `99.91%` |
| Balanced Accuracy | `50.00%` | `91.80%` | **`93.84%`** |
| Precision | `0.00%` | `66.67%` | **`67.72%`** |
| Recall | `0.00%` | `83.67%` | **`87.76%`** |
| F1 Score | `0.0000` | `0.7421` | **`0.7644`** |
| F2 Score | `0.0000` | `0.7961` | **`0.8285`** |
| Average Precision (AP) | `0.0017` | `0.7179` | **`0.8602`** |
| ROC-AUC | `0.5000` | **`0.9726`** | `0.9661` |
| Brier Score *(lower is better)* | `0.001720` | `0.022053` | **`0.00042
