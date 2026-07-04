# 📊 Telco Customer Churn Prediction

A complete, end-to-end machine learning project that predicts customer churn for a telecommunications company. Built with a focus on **business impact**, **interpretability**, and **reproducibility**.

---

## 🎯 Business Problem

Customer churn (when a customer leaves a service) is one of the most expensive problems in the telecom industry. Acquiring a new customer costs **5–25× more** than retaining an existing one.

This project builds a binary classifier that identifies customers at high risk of churning **before they leave**, enabling the business to launch targeted retention campaigns (discounts, outreach calls, loyalty programs) and reduce revenue loss.

---

## 📁 Project Structure

```
Churn-Prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Raw dataset (7,043 customers)
├── models/
│   └── final_model.pkl                         # Serialized model + vectorizer
├── churn_prediction.ipynb                      # Full analysis notebook
├── churn_prediction.py                         # Standalone training script
├── requirements.txt                            # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Dataset Overview

| Property | Value |
|----------|-------|
| **Source** | [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| **Rows** | 7,043 customers |
| **Features** | 20 (after cleaning) |
| **Target** | `churn` (binary: 0 = Stayed, 1 = Left) |
| **Class Distribution** | ~73% Stayed / ~27% Churned (imbalanced) |

---

## 🔍 Key EDA Insights

### 1. The First Year is the Danger Zone
Churn rate by tenure group reveals a dramatic pattern:

| Tenure Group | Churn Rate |
|---|---|
| 0–1 year | **47.9%** |
| 1–2 years | 29.3% |
| 2–4 years | 20.0% |
| 4–6 years | **9.2%** |

Nearly half of all new customers leave within the first 12 months.

### 2. The Security Services "Threshold Effect"
Customers who subscribe to **2 or more** security/support services (Online Security, Online Backup, Device Protection, Tech Support) have dramatically lower churn rates:

| Security Services Count | Churn Rate |
|---|---|
| 0 services | 29.7% |
| 1 service | **38.8%** (peaks — mostly high-churn Fiber Optic users) |
| 2 services | 23.7% |
| 3 services | 12.4% |
| 4 services | **5.3%** |

### 3. The "High-Risk" Customer Profile
Customers with **all three** of these traits churn at extremely high rates:
- Month-to-month contract
- Paperless billing
- Electronic check payment

This combination was engineered into a single binary feature (`is_high_risk`) with a **0.35 correlation** — the strongest predictor in the entire dataset.

---

## 🛠️ Feature Engineering

Features were engineered and validated through correlation analysis to identify non-linear signals and billing interactions:

| Feature | Correlation | Decision | Reasoning |
|---------|-------------|----------|-----------|
| `is_high_risk` | **+0.350** | ✅ Kept | Strongest single predictor. Captures the month-to-month + paperless + electronic check profile. |
| `tenure_charge_interaction` | **−0.199** | ✅ Kept | New high-paying customers behave very differently from loyal high-paying customers. |
| `security_services` | **−0.173** | ✅ Kept | Non-linear retention signal from security/support service bundles. |
| `tenure_group` | *(categorical)* | ✅ Kept | Clear monotonic churn trend across tenure buckets. |
| `avg_monthly_charge` | +0.192 | ✅ Kept | Captures billing patterns over time. |
| `has_streaming` | +0.085 | ✅ Kept | Incorporates streaming entertainment subscriptions. |
| `monthly_charge_diff` | +0.002 | ✅ Kept | Captures monthly price discrepancies. |

---

## 🏆 Model Performance

### Baseline vs. Tuned Comparison (Validation Set)

| Model | Baseline AUC | Tuned AUC (with FE) | Change |
|-------|---|---|---|
| **Logistic Regression** | 0.8414 | **0.8465** | 📈 +0.005 |
| Random Forest | 0.8386 | 0.8455 | 📈 +0.007 |
| Decision Tree | 0.8346 | 0.8400 | 📈 +0.005 |
| XGBoost | 0.8425 | 0.8383 | 📉 −0.004 |

### Cross-Validation Results (5-Fold Stratified)

| Model | CV AUC Mean | CV AUC Std |
|-------|-------------|------------|
| **Logistic Regression** | **0.8493** | 0.0108 |
| Random Forest | 0.8492 | 0.0107 |
| XGBoost | 0.8392 | 0.0121 |
| Decision Tree | 0.8282 | 0.0133 |

### Final Test Set Metrics (Logistic Regression)

| Metric | Score |
|--------|-------|
| **ROC-AUC** | **0.8319** |
| **Recall (Churn)** | **79%** |
| Precision (Churn) | 50% |
| **Accuracy** | **74%** |
| **F1-Score** | **62%** |

**Why Logistic Regression?** It achieves the highest cross-validated AUC, runs instantly, and its coefficients are directly interpretable by business stakeholders — making it ideal for production deployment in a customer retention pipeline.

---

## ⚙️ Setup & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/Churn-Prediction.git
cd Churn-Prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
```bash
python churn_prediction.py
```
This will execute the entire end-to-end pipeline: preprocessing the data, engineering features, comparing multiple baseline and tuned models (Logistic Regression, Random Forest, Decision Tree, XGBoost), and saving the final model to `models/final_model.pkl`.

### 4. Explore the Analysis
Open `churn_prediction.ipynb` in Jupyter Notebook or VS Code to see the full EDA, feature engineering, and model evaluation workflow.

---

## 🧰 Tech Stack

- **Python 3.11+**
- **pandas** & **NumPy** — Data manipulation
- **scikit-learn** — Modeling, evaluation, cross-validation
- **XGBoost** — Gradient boosting baseline
- **Matplotlib** & **Seaborn** — Visualization

---

## 📌 Key Takeaways

1. **Feature engineering matters more than model complexity.** A simple Logistic Regression with well-crafted features outperformed XGBoost.
2. **Not all engineered features work.** Documenting failed hypotheses (like `monthly_charge_diff`) is just as valuable as documenting successful ones.
3. **Class imbalance must be handled at training time.** Using `class_weight='balanced'` traded raw accuracy (~74%) for high Recall (~79%), which is the correct business trade-off for a retention campaign.
4. **Cross-validation is essential.** XGBoost appeared to win on a single validation split, but Logistic Regression proved more robust across 5 folds.
