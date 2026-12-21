# 🔬 Real-World Stress-Test #04 — Credit Card Fraud Detection & Model Governance

> Don't just ask whether a model achieves high accuracy. Ask whether it can detect the rare cases that matter, whether its evaluation is trustworthy, and whether its predictions remain reliable when the input data changes.

This repository is part of the **Real-World Stress-Test Series** — a set of focused analytical experiments designed to examine how data-driven models behave when real-world conditions challenge their assumptions.

For this experiment, the focus is credit-card fraud detection using the European Credit Card Fraud Detection dataset.

The central question is:

**Can we trust a fraud-detection model simply because it reports extremely high accuracy?**

The experiment explores severe class imbalance, model evaluation, decision-threshold trade-offs, target leakage, and prediction sensitivity under a hypothetical change in transaction amount.

> **Project status:** Educational / portfolio project. The results documented below are from the completed local run described in the notebook. This is not a production fraud-prevention system.

## 🎯 Why This Experiment?

Credit-card fraud is a rare-event classification problem. In the dataset used for this project, only **492 out of 284,807 transactions** are labelled as fraudulent.

This means that a model predicting every transaction as legitimate could achieve approximately **99.83% accuracy** while detecting **zero** fraudulent transactions.

That is why accuracy alone is not enough.

This experiment focuses on:

- Severe class imbalance
- Precision and recall trade-offs
- Baseline comparison
- Decision-threshold selection
- Data leakage and unreliable evaluation
- Prediction sensitivity under a controlled input change
- Model interpretability and governance
- Responsible interpretation of model results

The broader question is:

**How should we evaluate a model when the event we want to detect is extremely rare?**

## 📊 Experiment at a Glance

| Component | Description |
| :--- | :--- |
| Dataset | European Credit Card Fraud Detection |
| Dataset source | [Kaggle — ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Business domain | Financial services / Fraud analytics |
| Prediction task | Binary classification |
| Target variable | `Class` (`1` = fraud, `0` = legitimate) |
| Total transactions | `284,807` |
| Fraudulent transactions | `492` |
| Fraud prevalence | `0.1727%` |
| Candidate models | Logistic Regression and Random Forest |
| Baseline | Majority-class Dummy Classifier |
| Class-imbalance approach | Class weighting |
| Threshold selection | Maximum F2-score on validation data |
| Main evaluation | Precision, recall, F1, F2, Average Precision, ROC-AUC, balanced accuracy |
| Leakage experiment | Synthetic target-derived feature |
| Stress scenario | Hypothetical +20% change in transaction amount |
| Main focus | Reliable evaluation and model behaviour under stress |

## 📁 Dataset

**Dataset:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset was created by the Machine Learning Group at the Université Libre de Bruxelles (ULB), with the research collaboration involving Worldline (see [BERD dataset record](https://berd-platform.de/records/qcqqe-g6q16)).

The records cover two days of transactions from September 2013.

### Dataset fields

| Field | Description |
| :--- | :--- |
| `Time` | Seconds elapsed between a transaction and the first transaction in the dataset. It is not a calendar timestamp. |
| `Amount` | Transaction amount. |
| `V1`–`V28` | Anonymised numerical variables obtained through Principal Component Analysis (PCA). |
| `Class` | Target label: `1` = fraudulent transaction, `0` = legitimate transaction. |

The PCA-transformed variables protect the original information, but they also limit business-level interpretation. For example, this project cannot reliably translate a component such as `V14` into a specific customer, merchant, location, or transaction behaviour.

### Dataset summary

| Property | Value |
| :--- | :--- |
| Total transactions | `284,807` |
| Total columns | `31` |
| Legitimate transactions | `284,315` (`99.8273%`) |
| Fraudulent transactions | `492` (`0.1727%`) |
| Missing values | `0` |
| Exact duplicate rows | `1,081` (`1,062` legitimate; `19` fraud) |
| Transaction period | Two days in September 2013 |

Exact duplicate rows were reported rather than automatically removed. Removing them would require a justified data-quality rule.

### Download and local placement

1. Download the dataset from the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Extract the downloaded archive.
3. Place `creditcard.csv` inside the repository's `data/` folder:

```text
Fraud-Detection-Governance-Stress-Test/
└── data/
    └── creditcard.csv
```

The notebook checks common locations, including:

- `data/creditcard.csv`
- `data/raw/creditcard.csv`
- `creditcard.csv` in the repository root
- `datasets/creditcard.csv`

If the file is stored elsewhere, update `DATA_PATH` in the notebook's data-loading section.

**The raw dataset is not included in this repository.** Do not commit the CSV file or downloaded archive to GitHub. Follow the dataset source's current terms and attribution requirements.

## 🧪 Experimental Design

### 1. Inspect and prepare the data

The notebook loads the dataset and checks the expected columns:

- `Time`
- `Amount`
- `V1` to `V28`
- `Class`

It also checks data types, missing values, target labels, class distribution, and exact duplicate rows.

The purpose of these checks is to understand the data before fitting any models and to identify issues that could affect the analysis.

### 2. Examine class imbalance

The number and proportion of legitimate and fraudulent transactions are calculated and visualised.

Because fraud represents only around **0.1727%** of the dataset, a model can achieve very high accuracy by predicting the majority class. The class distribution therefore provides important context for interpreting all later metrics.

### 3. Separate predictors and target

For the valid modelling scenario, the predictors are `Time`, `Amount`, and `V1`–`V28`.

The target `Class` is kept separate and excluded from the valid feature matrix.

This is an educational benchmark using the supplied dataset. It does not prove that every field would be available, correctly generated, and approved at the exact moment a live transaction is scored. A production system would require a documented point-in-time feature definition.

### 4. Split the data

The notebook uses a stratified split with a fixed random seed (`42`):

- **60% training set** (`170,883` rows; `295` fraud cases)
- **20% validation set** (`56,962` rows; `99` fraud cases)
- **20% test set** (`56,962` rows; `98` fraud cases)

The training set is used to fit models. The validation set is used to compare candidate models and select decision thresholds. The test set is kept separate for final evaluation after model and threshold decisions have been made.

This is a random stratified split, not a chronological deployment simulation. The dataset covers only two days, so it cannot establish how a model would perform on genuinely future transactions.

### 5. Establish a baseline and train models

The notebook compares three approaches:

| Model | Purpose / Configuration |
| :--- | :--- |
| Dummy Classifier | Majority-class baseline (`strategy="most_frequent"`) |
| Logistic Regression | Class-weighted linear model (`StandardScaler` + `class_weight="balanced"`, `max_iter=2000`, `solver="lbfgs"`) |
| Random Forest | Class-weighted ensemble (`n_estimators=300`, `class_weight="balanced_subsample"`, `min_samples_leaf=2`) |

Class weighting is used to account for the rare fraud class. Preprocessing for Logistic Regression is placed inside a scikit-learn `Pipeline` so that scaling is fitted using training data only.

The notebook does not apply SMOTE or other resampling methods. If resampling is explored in a future experiment, it should be performed only within the training data or training folds.

### 6. Select a decision threshold

A predicted probability and a final classification decision are not the same thing.

The decision threshold determines when a transaction is flagged as potentially fraudulent. A lower threshold can detect more fraud cases, but it may also generate more false alarms.

For this experiment, the threshold is selected by maximising **F2-score on the validation set**. F2 gives more weight to recall than precision.

This is an illustrative selection rule, not a business-approved fraud policy. The test set is used only after the model and threshold have been selected.

### 7. Evaluate model performance

The notebook reports:

- **Precision:** Of the transactions flagged as fraud, how many were actually fraudulent?
- **Recall:** Of the actual fraud cases, how many did the model detect?
- **F1-score:** A balance between precision and recall.
- **F2-score:** A measure that places greater emphasis on recall.
- **Average Precision:** A summary of performance across the precision–recall curve.
- **ROC-AUC:** A ranking metric based on the receiver operating characteristic curve.
- **Balanced accuracy:** Accuracy averaged across the two classes.
- **Brier score:** A measure of probability prediction error.
- **Confusion matrix:** True positives, false positives, true negatives, and false negatives.
- **Alert rate:** The proportion of transactions flagged at the selected threshold.

Precision–recall evaluation is particularly useful when the positive class is very rare. **Average Precision** is the metric name used in this project; it should not automatically be treated as identical to every alternative calculation called PR-AUC.

## 🧠 Key Methodological Decision — Target Leakage

A model can appear extremely successful if it receives information that would not genuinely be available when a prediction is made.

The dataset does not provide a separately documented post-transaction field, such as a chargeback or investigation outcome, with a verified timestamp showing when that information becomes available. Therefore, it would be misleading to select an arbitrary column and call it a real post-event feature.

Instead, this project creates a synthetic feature named `post_outcome_label_leak` by copying the target variable `Class` and passing it to a small demonstration classifier (`DecisionTreeClassifier(max_depth=1)`).

Since the model is given the correct answer as an input, its performance becomes perfect by construction.

**This is deliberately invalid. It is not a genuine fraud model, a discovery in the dataset, or a valid benchmark.**

The purpose is to demonstrate why target-derived or post-outcome information must never enter a model's scoring features.

A real leakage audit would require a data dictionary and timestamped records showing when each feature is created and when it becomes available.

## ⚡ Synthetic +20% Transaction Amount Stress Test

The selected valid model is re-scored after increasing the `Amount` value of every test transaction by **20%**.

The original and perturbed predictions are compared using:

- Mean predicted fraud probability
- Percentage of transactions flagged
- Number of transactions flagged
- Row-level probability changes
- Changes in alert decisions

This is a hypothetical input-sensitivity exercise. It is not an observed fraud event, a realistic attack simulation, or evidence that increasing transaction amount causes fraud.

The target labels are not changed, and the model is not retrained for this scenario.

## 📈 Results

The following results are from the completed notebook run using `random_state = 42` (`n = 56,962` held-out test transactions: `98` fraud, `56,864` legitimate).

### 1. Overall model comparison

| Metric | Dummy Baseline | Logistic Regression | Random Forest |
| :--- | ---: | ---: | ---: |
| Decision threshold | `0.500000` | `0.999746` | `0.079863` |
| Accuracy | `99.83%` | `99.90%` | `99.91%` |
| Balanced Accuracy | `50.00%` | `91.80%` | `93.84%` |
| Precision | `0.00%` | `66.67%` | `67.72%` |
| Recall | `0.00%` | `83.67%` | `87.76%` |
| F1-score | `0.0000` | `0.7421` | `0.7644` |
| F2-score | `0.0000` | `0.7961` | `0.8285` |
| Average Precision | `0.0017` | `0.7179` | `0.8602` |
| ROC-AUC | `0.5000` | `0.9726` | `0.9661` |
| Brier Score *(lower is better)* | `0.001720` | `0.022053` | `0.000420` |
| Flagged transactions | `0` | `123` | `127` |

The **Random Forest** was selected based on validation Average Precision.

### 2. Selected Random Forest results

| Result | Value |
| :--- | :--- |
| Validation-selected threshold | `0.079863` |
| Test precision | `67.72%` |
| Test recall | `87.76%` |
| Test F1-score | `0.7644` |
| Test F2-score | `0.8285` |
| Test Average Precision | `0.8602` |
| True positives | `86` |
| False negatives | `12` |
| False positives | `41` |
| True negatives | `56,823` |
| Transactions flagged | `127 / 56,962` (`~1 in 449`) |
| Flagged transaction rate | `0.223%` |

### 3. What did the results reveal?

- **High accuracy did not tell the full story.** The Dummy Classifier achieved `99.83%` accuracy while detecting none of the `98` fraud cases in the test set. The Random Forest achieved `99.91%` accuracy and detected `86` of the `98` fraud cases. The accuracy difference was only `0.08` percentage points, but the fraud-detection performance was substantially different.
- **ROC-AUC and Average Precision did not rank the candidate models in the same way.** Logistic Regression had a slightly higher ROC-AUC (`0.9726`) than Random Forest (`0.9661`). However, Random Forest achieved higher Average Precision (`0.8602` compared with `0.7179`). This illustrates why multiple metrics should be examined rather than relying on one score.
- **Class weighting affected raw probability calibration.** Using `class_weight="balanced"` pushed Logistic Regression probabilities near `1.0`, resulting in a validation-tuned threshold of `0.999746` and a Brier score of `0.022053` (`12.82×` higher than the Dummy baseline's `0.001720`). By contrast, Random Forest achieved a Brier score of `0.000420` (`4.10×` better than the Dummy baseline).
- **The decision threshold affected the number of alerts.** At the selected threshold of `0.079863`, the Random Forest flagged `127` transactions, detected `86` fraud cases, generated `41` false positives, and missed `12` fraud cases. This threshold represents an evaluation choice based on validation F2-score — not automatically the correct threshold for a real financial institution.

### 4. Threshold sensitivity

The threshold changes the balance between detected fraud and false alarms.

| Threshold | Flagged | True Positives | False Negatives | False Positives | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.010` | `512` | `88` | `10` | `424` | `17.19%` | `89.80%` |
| `0.025` | `231` | `88` | `10` | `143` | `38.10%` | `89.80%` |
| `0.050` | `147` | `87` | `11` | `60` | `59.18%` | `88.78%` |
| **`0.0799`** *(val-selected)* | **`127`** | **`86`** | **`12`** | **`41`** | **`67.72%`** | **`87.76%`** |
| `0.100` | `120` | `86` | `12` | `34` | `71.67%` | `87.76%` |
| `0.200` | `101` | `84` | `14` | `17` | `83.17%` | `85.71%` |
| `0.300` | `96` | `82` | `16` | `14` | `85.42%` | `83.67%` |
| `0.400` | `89` | `80` | `18` | `9` | `89.89%` | `81.63%` |
| `0.500` *(default)* | `77` | `72` | `26` | `5` | `93.51%` | `73.47%` |

The validation-selected threshold (`0.079863`) was retained for final test reporting. Although other thresholds performed differently on the test threshold grid, selecting a new threshold after inspecting test results would compromise the held-out evaluation.

### 5. Target leakage demonstration

The intentionally invalid model receives a copy of the target as an input feature.

| Metric | Valid Random Forest | Invalid target-leakage demonstration |
| :--- | ---: | ---: |
| Accuracy | `99.91%` | `100.00%` |
| Precision | `67.72%` | `100.00%` |
| Recall | `87.76%` | `100.00%` |
| F1-score | `0.7644` | `1.0000` |
| Average Precision | `0.8602` | `1.0000` |
| Brier Score | `0.000420` | `0.000000` |

The perfect result is artificial because the answer is included in the input. It demonstrates how misleading evaluation can become when information from the target enters the feature set.

### 6. +20% transaction amount stress test

| Scenario | Mean predicted probability | Flagged rate | Transactions flagged |
| :--- | ---: | ---: | ---: |
| Original test inputs | `0.001853` | `0.223%` | `127` |
| Amount increased by 20% | `0.001855` | `0.219%` | `125` |

The average predicted probability increased slightly by `+0.00000169` (`+0.091%` relative). At row level, `56,463` predictions (`99.12%`) were unchanged, `249` increased, and `250` decreased. Two borderline legitimate transactions dropped below the selected threshold, while true positives (`86`) and false negatives (`12`) remained unchanged.

This is a model sensitivity observation under the specified synthetic perturbation. It does not show that higher transaction amounts reduce fraud risk or false alarms.

## 🔍 Feature Diagnostics

The notebook examines Random Forest impurity-based feature importance and standardised Logistic Regression coefficients.

| Feature | Random Forest importance |
| :--- | ---: |
| `V14` | `17.86%` |
| `V12` | `12.26%` |
| `V4` | `9.99%` |
| `V10` | `9.85%` |
| `V17` | `8.43%` |

These five features accounted for **58.40%** of the total Random Forest importance, while `Amount` ranked **17th out of 30** (`1.10%`).

For Logistic Regression, the five largest standardised coefficients by absolute magnitude were **`Amount` (`+2.7571`)**, **`V1` (`+2.0308`)**, **`V10` (`-1.6167`)**, **`V14` (`-1.3955`)**, and **`V5` (`+1.3167`)**.

Feature importance and model sensitivity are different concepts, and neither should be interpreted as a causal relationship. The `+20% Amount` stress test was applied only to the selected Random Forest model. Because `V1`–`V28` are anonymised PCA components, these rankings cannot be translated directly into concrete business attributes.

## 🏗️ Analysis Pipeline

```text
European Credit Card Fraud Dataset
              |
              v
       Data Validation
              |
              v
       Class Imbalance Analysis
              |
              v
      Feature / Target Separation
              |
              v
    Stratified Train / Validation / Test Split
              |
              v
       Majority-Class Baseline
              |
              v
     Logistic Regression + Random Forest
              |
              v
      Validation-Based Threshold Selection
              |
              v
       Held-Out Test Evaluation
              |
              v
     Synthetic Target-Leakage Demonstration
              |
              v
       +20% Amount Stress Test
              |
              v
       Feature Diagnostics
              |
              v
       Model Governance Considerations
```

## 💡 Business Interpretation

A fraud-detection model is not evaluated only by how many transactions it classifies correctly. It must also be assessed by the types of errors it makes:

- **False negatives:** Fraudulent transactions that the model fails to flag. These may allow fraud to go undetected.
- **False positives:** Legitimate transactions incorrectly flagged as suspicious. These may inconvenience customers, interrupt payments, or increase manual-review workload.

A lower threshold may capture more fraud but create more false alarms. A higher threshold may reduce false alarms but allow more fraudulent transactions to pass undetected.

The appropriate operating threshold depends on business costs, customer impact, investigation capacity, and organisational risk appetite. Those values are not provided by this dataset.

Useful questions for a real fraud-detection system include:

- Are all input features available at the exact time of transaction scoring?
- How are fraud labels created and updated?
- How are false positives and false negatives prioritised?
- Is the model's probability output sufficiently calibrated for its intended use?
- How will changing fraud patterns and data drift be monitored?
- Who reviews model changes, incidents, and customer-impact concerns?

## ⚠️ Limitations and Interpretation Boundaries

This experiment does not establish that the selected model is ready for deployment.

1. **Historical data:** The dataset covers only two days in September 2013. It cannot represent current fraud patterns.
2. **Anonymised predictors:** `V1`–`V28` are PCA-derived variables, so their original business meanings are unavailable.
3. **Limited time information:** `Time` is elapsed seconds from the first transaction, not a calendar timestamp.
4. **Random split:** A stratified random split does not measure performance on genuinely later transactions and may not reflect deployment drift.
5. **Duplicate rows across splits:** `1,081` exact duplicate rows were reported and retained; under the random split, `344` test rows (including `8` fraud cases) also appear identically in the training or validation partitions.
6. **Feature availability:** The dataset does not provide a complete feature-generation timeline. The project cannot prove that every selected input would be available at live scoring time.
7. **Label timing:** The detailed fraud-label adjudication process and operational label-availability times are not established here.
8. **Synthetic leakage example:** The target-copy feature is deliberately invalid and must never be presented as a genuine model result.
9. **Synthetic stress scenario:** The `+20% Amount` change is a hypothetical perturbation (run on Random Forest only), not a causal estimate or realistic fraud simulation.
10. **Operational trade-offs:** The dataset does not provide business costs for false positives, false negatives, or manual investigations.
11. **Not production-ready:** Real deployment would require further validation, privacy and security review, operational controls, human oversight, monitoring, and stakeholder approval.

> High accuracy ≠ reliable fraud detection.  
> A perfect score caused by target leakage ≠ a useful model.  
> A stress-test result ≠ proof of real-world causation.

## 📂 Repository Structure

```text
Fraud-Detection-Governance-Stress-Test/
│
├── data/
│   └── creditcard.csv                  # Local dataset; excluded from Git
│
├── outputs/                            # Generated by the notebook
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

The notebook creates the `outputs/` folder automatically. Generated files should be inspected before deciding which figures to publish in the repository. The raw dataset must not be committed.

## ▶️ Run the Project

### Requirements

- Python `3.10` or later (verified run used Python `3.14.3`)
- Jupyter Notebook or Jupyter support in Visual Studio Code
- The downloaded `creditcard.csv` dataset

### 1. Clone the repository

```bash
git clone [https://github.com/YOUR_USERNAME/Fraud-Detection-Governance-Stress-Test.git](https://github.com/YOUR_USERNAME/Fraud-Detection-Governance-Stress-Test.git)
cd Fraud-Detection-Governance-Stress-Test
```

Replace `YOUR_USERNAME` with your GitHub username. If the repository is already on your computer, open that folder instead.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the required packages

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn jupyter ipykernel
```

### 4. Place the dataset

Download and extract the Kaggle dataset. Place `creditcard.csv` inside the repository's `data/` folder.

### 5. Run the notebook

```bash
python -m jupyter notebook
```

Open `FraudDetection_ModelGovernance.ipynb` and run all cells from top to bottom.

If the notebook cannot find the CSV file, update `DATA_PATH` in the dataset-loading cell.

### 6. Review the outputs

After a successful run, inspect the generated `outputs/` folder. The notebook saves evaluation tables, plots, stress-test results, and a `run_summary.json`.

## 📄 Generated Outputs

| Output | Purpose |
| :--- | :--- |
| `class_distribution.png` | Visualises the severe class imbalance. |
| `model_metrics_test.csv` | Compares held-out test metrics. |
| `selected_model_confusion_matrix.png` | Shows the selected model's classification outcomes. |
| `precision_recall_curves.png` | Compares precision–recall performance. |
| `threshold_sensitivity_test.csv` | Reports performance at different thresholds. |
| `threshold_tradeoff.png` | Visualises threshold-dependent trade-offs. |
| `calibration_curve.png` | Displays the selected model's reliability curve. |
| `valid_vs_leak_demonstration.csv` | Compares valid and intentionally invalid model results. |
| `leakage_demonstration.png` | Illustrates the effect of target leakage. |
| `amount_plus_20pct_stress_summary.csv` | Summarises the amount stress test. |
| `amount_plus_20pct_stress_predictions.csv` | Contains row-level stress-test predictions. |
| `amount_stress_probability_change.png` | Visualises probability changes under the stress scenario. |
| `random_forest_feature_importance.csv` | Contains Random Forest feature importance. |
| `logistic_regression_coefficients.csv` | Contains Logistic Regression coefficients. |
| `run_summary.json` | Records key results and environment information. |

## 🛡️ Model Governance Considerations

Before a fraud model is used operationally, an organisation should be able to answer questions such as:

- What does each feature represent, who owns it, and when is it available?
- Can the feature-generation process be reproduced using only information available at decision time?
- How are fraud labels created, corrected, and linked to transaction timestamps?
- How are thresholds approved in relation to false-positive costs, false-negative costs, and review capacity?
- How are data drift, fraud-pattern changes, calibration, and performance monitored?
- Who reviews model changes, incidents, overrides, and customer-impact concerns?

The [NIST AI Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1) provides a general structure for governing, mapping, measuring, and managing AI risks. It is referenced here as a governance resource; this project does not claim certification or regulatory compliance.

## 🔁 Reproducibility

The notebook uses a fixed random seed (`42`) and records Python and library versions in `outputs/run_summary.json`.

**Verified environment:** Python `3.14.3` | pandas `3.1.2` | NumPy `2.5.5` | scikit-learn `1.10.0`

For a reproducible run:

1. Use the same dataset version and verify its source.
2. Run the notebook from the repository root.
3. Keep the random seed unchanged unless intentionally testing another split.
4. Retain the generated `run_summary.json`.
5. Do not change model settings after inspecting test results and then describe the same test results as an untouched evaluation.

Results may vary if the dataset, package versions, or modelling settings change.

## 📚 References and Dataset Attribution

1. Machine Learning Group — ULB and collaborators. [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Kaggle dataset page.
2. Worldline and the Machine Learning Group at ULB. [Credit Card Fraud Detection dataset record](https://berd-platform.de/records/qcqqe-g6q16). Dataset provenance and description.
3. scikit-learn developers. [Precision–Recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html).
4. scikit-learn developers. [Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html).
5. scikit-learn developers. [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).
6. National Institute of Standards and Technology. [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1), 2023.

The repository does not redistribute the dataset. Download it from the original source and follow the current source-page terms, attribution instructions, and licensing conditions. Any licence applied to this repository covers only the material owned by the repository author; it does not automatically grant rights to the third-party dataset.

## 💡 Final Takeaway

This experiment reinforced an important lesson:

**A model should not be judged only by how accurate it appears to be. It should be judged by what it detects, what it misses, how its decisions are made, and whether the evaluation can be trusted.**

A useful stress test is not about proving that a model is perfect or that it fails. It is about challenging assumptions, measuring what changes, and being honest about what the evidence supports.

*This project is part of the Real-World Stress-Test Series, exploring how data-driven models behave when real-world conditions challenge their assumptions.*
