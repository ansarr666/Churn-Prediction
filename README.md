# Telco Customer Churn Prediction

An end-to-end machine learning system that predicts which telecom customers are likely to churn, served through a **FastAPI** backend and **Streamlit** frontend. Built for actionable retention — not just accuracy metrics.

---

## Table of Contents

- [The Business Problem](#the-business-problem)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Model Selection](#model-selection)
- [Final Model Performance](#final-model-performance)
- [Serving the Model](#serving-the-model)
  - [API Reference](#api-reference)
  - [Streamlit UI](#streamlit-ui)
- [Tech Stack](#tech-stack)
- [Key Learnings](#key-learnings)

---

## The Business Problem

Customer churn — when a subscriber stops using a service — is the single most expensive problem in the telecom industry.

| Cost Factor | Ratio |
|-------------|-------|
| Acquire new customer | **5–25×** cost of retaining one |
| Lost recurring revenue | Every churned customer = perpetually lost MRR |
| Recovery difficulty | Win-back campaigns have <15% success rate |

**The goal:** Build a binary classifier that identifies customers at high risk of churning *before they leave*, so retention teams can intervene with targeted offers, outreach calls, or loyalty rewards.

The business trade-off is deliberate: we optimise for **high recall** (catching churners) over raw accuracy. A false positive means a retained customer gets an unnecessary offer (small cost). A false negative means a churner slips through (large cost).

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model
python train.py

# 3. Start the API server (terminal 1)
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 4. Launch the UI (terminal 2)
streamlit run app.py
```

Open **http://localhost:8501** — the UI connects to the API automatically.

---

## Project Structure

```
Churn-Prediction/
│
├── train.py                 # Full ML pipeline: load → clean → engineer → train → evaluate → save
├── main.py                  # FastAPI application with /predict and /health endpoints
├── app.py                   # Streamlit frontend with interactive customer input form
├── requirements.txt         # Python package dependencies
├── .gitignore
├── README.md
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Kaggle dataset (7,043 customers, 21 columns)
│
├── models/
│   └── final_model.pkl      # Serialised pipeline: LogisticRegression + DictVectorizer
│
└── __pycache__/
```

---

## Dataset

Source: [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Property | Value |
|----------|-------|
| Customers | 7,043 |
| Features | 21 (11 categorical, 9 numerical, 1 target) |
| Target | `Churn` (Yes / No) |
| Class Balance | 73% Stayed / 27% Churned |
| Time Span | Covers entire customer lifecycle (0–72 months) |

### Raw Features

| Category | Columns |
|----------|---------|
| **Demographics** | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| **Account** | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| **Services** | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

---

## Exploratory Data Analysis

### 1. Tenure: The First Year is the Danger Zone

Churn drops monotonically as tenure increases. Nearly half of all new customers leave within 12 months.

| Tenure Group | Churn Rate |
|--------------|-----------:|
| 0–12 months | **47.9%** |
| 12–24 months | 29.3% |
| 24–48 months | 20.0% |
| 48–72 months | **9.2%** |

**Implication:** Onboarding and first-year experience is the highest-leverage retention lever. The `tenure_group` categorical feature captures this non-linear effect.

### 2. Contract Type: The Lock-in Effect

| Contract | Churn Rate |
|----------|-----------:|
| Month-to-month | **42.7%** |
| One year | 11.3% |
| Two year | **2.9%** |

Month-to-month customers churn at **15× the rate** of two-year contract holders.

### 3. Internet Service: Fiber Optic Risk

| Internet Service | Churn Rate |
|-----------------|-----------:|
| Fiber optic | **41.9%** |
| DSL | 19.0% |
| No internet | 7.4% |

Fiber optic customers churn at more than double the rate of DSL users. This is likely driven by price sensitivity and competing fiber offers.

### 4. Security Services: The Bundle Effect

Customers with 2+ security/support add-ons show dramatically lower churn — the product becomes "sticky."

| Security Services | Churn Rate |
|-------------------|-----------:|
| 0 | 29.7% |
| 1 | 38.8% |
| 2 | 23.7% |
| 3 | 12.4% |
| 4 | **5.3%** |

This is non-linear (1 service *increases* churn — likely Fiber optic users who added one service but are still price-sensitive). The `security_services` count feature captures this threshold effect.

---

## Feature Engineering

Every engineered feature was validated through correlation analysis against the target. Failed experiments are kept documented alongside successful ones.

### Features Created

| Feature | Type | Correlation | Description |
|---------|------|:-----------:|-------------|
| `is_high_risk` | Binary | **+0.350** | Month-to-month contract + paperless billing + electronic check. The strongest single predictor. |
| `tenure_charge_interaction` | Numeric | **−0.199** | Tenure × MonthlyCharges. Separates new-high-payers from loyal-high-payers. |
| `security_services` | Numeric | **−0.173** | Count of security/support add-ons (0–4). Non-linear retention signal. |
| `tenure_group` | Categorical | — | Binned tenure into 0-1yr / 1-2yr / 2-4yr / 4-6yr. Captures non-linear decay. |

### Features Engineered but Dropped

These were created during exploration but **dropped** before training because they added no predictive value or were redundant with other features:

| Feature | Reason Dropped |
|---------|----------------|
| `avg_monthly_charge` | TotalCharges / tenure — redundant with tenure + MonthlyCharges |
| `monthly_charge_diff` | MonthlyCharges − avg_monthly_charge — correlation near zero (+0.002) |
| `has_streaming` | Weak correlation (+0.085); signal absorbed by individual streaming flags |
| `gender` | No predictive signal (customer churn does not depend on gender) |
| `phoneservice` / `multiplelines` | Near-uniform distribution, no discriminative power |
| `totalcharges` | Multicollinear with tenure × MonthlyCharges interaction |

### Features in Final Model

```
Categorical (one-hot encoded via DictVectorizer):
  seniorcitizen, partner, dependents, internetservice,
  onlinesecurity, onlinebackup, deviceprotection, techsupport,
  streamingtv, streamingmovies, contract, paperlessbilling,
  paymentmethod, tenure_group

Numerical (passed through as-is):
  tenure, monthlycharges, security_services,
  is_high_risk, tenure_charge_interaction
```

---

## Model Selection

Four classifiers were compared using 5-fold stratified cross-validation after identical feature engineering:

### Baseline (raw features) vs. With Feature Engineering

| Model | Baseline AUC | Tuned AUC (with FE) | Improvement |
|-------|:------------:|:-------------------:|:-----------:|
| **Logistic Regression** | 0.8414 | **0.8465** | +0.005 |
| Random Forest | 0.8386 | 0.8455 | +0.007 |
| Decision Tree | 0.8346 | 0.8400 | +0.005 |
| XGBoost | 0.8425 | 0.8383 | −0.004 |

### Cross-Validation (5-Fold Stratified)

| Model | CV AUC (mean) | CV AUC (std) |
|-------|:-------------:|:------------:|
| **Logistic Regression** | **0.8493** | 0.0108 |
| Random Forest | 0.8492 | 0.0107 |
| XGBoost | 0.8392 | 0.0121 |
| Decision Tree | 0.8282 | 0.0133 |

**Winner: Logistic Regression.** Tied with Random Forest on mean CV AUC, but with full interpretability, instant training (<1s), and linear coefficients that business stakeholders can understand and trust.

---

## Final Model Performance

Evaluated on a held-out test set (20% of data, stratified by churn):

| Metric | Score |
|--------|:-----:|
| **ROC-AUC** | **0.832** |
| **Recall (Churn)** | **79%** |
| Precision (Churn) | 50% |
| Accuracy | 74% |
| F1-Score | 62% |

### Classification Report

```
              precision    recall  f1-score   support
     Stayed       0.86      0.73      0.79      1036
    Churned       0.50      0.79      0.62       373

   accuracy                           0.74      1409
  macro avg       0.68      0.76      0.70      1409
```

### Why 79% Recall Over 74% Accuracy?

The model uses `class_weight='balanced'` during training. This trades precision for recall — we intentionally flag more false positives to catch as many true churners as possible. For a retention campaign, this is the correct trade-off:

- **False positive (FP):** Offer a discount to a customer who wasn't going to churn → minor revenue loss
- **False negative (FN):** Miss a customer who *will* churn → **permanent revenue loss**

---

## Serving the Model

### API Reference

The FastAPI backend exposes three endpoints:

#### `GET /`

Welcome message and API info.

```
Response: { "message": "Welcome to the Churn Prediction API!" }
```

#### `GET /health`

Lightweight health check for monitoring and container orchestration.

```
Response: { "status": "healthy" }
```

#### `POST /predict`

Accepts customer features and returns the churn prediction.

**Request body** (`application/json`):

| Field | Type | Values | Example |
|-------|------|--------|---------|
| `seniorcitizen` | string | Yes / No | `"No"` |
| `partner` | string | Yes / No | `"No"` |
| `dependents` | string | Yes / No | `"No"` |
| `tenure` | integer | 0–120 | `5` |
| `internetservice` | string | DSL / Fiber optic / No | `"Fiber optic"` |
| `onlinesecurity` | string | Yes / No / No internet service | `"No"` |
| `onlinebackup` | string | Yes / No / No internet service | `"No"` |
| `deviceprotection` | string | Yes / No / No internet service | `"No"` |
| `techsupport` | string | Yes / No / No internet service | `"No"` |
| `streamingtv` | string | Yes / No / No internet service | `"Yes"` |
| `streamingmovies` | string | Yes / No / No internet service | `"Yes"` |
| `contract` | string | Month-to-month / One year / Two year | `"Month-to-month"` |
| `paperlessbilling` | string | Yes / No | `"Yes"` |
| `paymentmethod` | string | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) | `"Electronic check"` |
| `monthlycharges` | float | ≥ 0 | `85.0` |

**Example request:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 5,
    "monthlycharges": 85.0,
    "contract": "Month-to-month",
    "paperlessbilling": "Yes",
    "paymentmethod": "Electronic check",
    "internetservice": "Fiber optic",
    "onlinesecurity": "No",
    "onlinebackup": "No",
    "deviceprotection": "No",
    "techsupport": "No",
    "streamingtv": "Yes",
    "streamingmovies": "Yes",
    "seniorcitizen": "No",
    "partner": "No",
    "dependents": "No"
  }'
```

**Response:**

```json
{
  "churn": true,
  "churn_probability": 0.8732,
  "confidence": 87.32,
  "message": "Customer is likely to churn."
}
```

| Response Field | Type | Description |
|----------------|------|-------------|
| `churn` | boolean | `true` if churn probability ≥ 0.5 |
| `churn_probability` | float | Raw probability score (0–1) |
| `confidence` | float | Confidence in the decision as a percentage |
| `message` | string | Human-readable interpretation |

### Streamlit UI

The frontend (`app.py`) provides:

- **Sidebar** — Project info and live API health indicator (green/red)
- **Two-column form** — Demographics & core services on the left, internet add-ons & billing on the right
- **Smart form fields** — Internet-dependent services (Online Security, Tech Support, etc.) auto-disable when "No internet service" is selected
- **Prediction result** — Colour-coded alert (red = churn risk, green = no churn) with confidence score
- **Reset button** — Clears all inputs for a new prediction

Run it:

```bash
streamlit run app.py
```

Optionally override the API URL:

```bash
CHURN_API_URL=http://your-api:8000 streamlit run app.py
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| **Language** | Python 3.11 | |
| **Data** | pandas, NumPy | Cleaning, transformation, feature engineering |
| **Training** | scikit-learn, XGBoost | LogisticRegression, DictVectorizer, cross-validation |
| **Backend** | FastAPI, Pydantic v2 | REST API with automatic request validation |
| **Frontend** | Streamlit | Interactive single-page UI |
| **Transport** | HTTP + JSON | API communication |
| **Serialisation** | pickle | Model persistence |
| **Visualisation** | matplotlib, seaborn | EDA plots (in notebook) |

---

## Key Learnings

1. **Feature engineering beats model complexity.** A tuned Logistic Regression with well-crafted features matched or outperformed XGBoost and Random Forest across cross-validation folds. The model's coefficients provide direct business interpretation (e.g., "month-to-month contract increases log-odds of churn by 1.4").

2. **Document failures.** `monthly_charge_diff` had a +0.002 correlation — effectively random noise. `has_streaming` was weak at +0.085. Logging what *didn't* work is as valuable as logging what did.

3. **Class imbalance demands a business-driven trade-off.** Without `class_weight='balanced'`, the model would achieve ~80% accuracy but catch <40% of churners — useless for retention. The recall-at-all-costs approach incurs more false positives but captures 2× more churners.

4. **Cross-validation prevents overconfidence.** XGBoost appeared to win on a single 80/20 validation split, but Logistic Regression proved more robust across 5 stratified folds (lower std).

5. **Think in systems, not notebooks.** The real value comes from the deployed stack: a Pydantic-validated API with feature engineering that mirrors training exactly, a health-checkable backend, and a frontend that business users can interact with directly.
