import pathlib
import pickle

import numpy as np
import pandas as pd
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# -----------------------------
# 1. Create FastAPI app
# -----------------------------

app = FastAPI(
    title="Churn Prediction API",
    description="Predicting which customers are likely to leave a telecom company using a trained Logistic Regression model.",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# 2. Load trained model (lazy)
# -----------------------------

BASE_DIR = pathlib.Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_model.pkl"

model = None
dv = None

@app.on_event("startup")
def load_model():
    global model, dv
    with open(MODEL_PATH, "rb") as f:
        artefacts = pickle.load(f)
    model = artefacts["model"]
    dv = artefacts["dv"]

# --------------------------------------------------
# 3. Input Schema
# --------------------------------------------------

class ChurnFeatures(BaseModel):

    seniorcitizen: str = Field(..., description="Whether the customer is a senior citizen (Yes/No)")

    partner: str = Field(..., description="Whether the customer has a partner (Yes/No)")

    dependents: str = Field(..., description="Whether the customer has dependents (Yes/No)")

    tenure: int = Field(..., ge=0, le=120, description="Number of months the customer has stayed")

    internetservice: str = Field(..., description="Customer's internet service provider (DSL/Fiber optic/No)")

    onlinesecurity: str = Field(..., description="Whether the customer has online security (Yes/No/No internet service)")

    onlinebackup: str = Field(..., description="Whether the customer has online backup (Yes/No/No internet service)")

    deviceprotection: str = Field(..., description="Whether the customer has device protection (Yes/No/No internet service)")

    techsupport: str = Field(..., description="Whether the customer has tech support (Yes/No/No internet service)")

    streamingtv: str = Field(..., description="Whether the customer has streaming TV (Yes/No/No internet service)")

    streamingmovies: str = Field(..., description="Whether the customer has streaming movies (Yes/No/No internet service)")

    contract: str = Field(..., description="The contract term (Month-to-month/One year/Two year)")

    paperlessbilling: str = Field(..., description="Whether the customer has paperless billing (Yes/No)")

    paymentmethod: str = Field(..., description="The customer's payment method")

    monthlycharges: float = Field(..., ge=0, description="The amount charged to the customer monthly")


    # ------------------------
    # 4. Validators
    # ------------------------

    @field_validator(
        "seniorcitizen",
        "partner",
        "dependents",
        "internetservice",
        "onlinesecurity",
        "onlinebackup",
        "deviceprotection",
        "techsupport",
        "streamingtv",
        "streamingmovies",
        "contract",
        "paperlessbilling",
        "paymentmethod",
        mode="before",
    )
    @classmethod
    def normalize_strings(cls, value):
        """Lowercase and replace spaces with underscores to match training data format."""
        return str(value).lower().replace(" ", "_")


# --------------------------------------------------
# 5. Feature Engineering
# --------------------------------------------------

def prepare_input(data: ChurnFeatures) -> np.ndarray:
    """
    Replicates the exact feature engineering pipeline from train.py
    and transforms the input through the fitted DictVectorizer.
    """

    # a. Security services count
    security_cols = [data.onlinesecurity, data.onlinebackup, data.deviceprotection, data.techsupport]
    security_services = sum(1 for v in security_cols if v == "yes")

    # b. Tenure groups (binning) — mirrors pd.cut(bins=[0, 12, 24, 48, 72])
    tenure = data.tenure
    if tenure <= 0:
        tenure_group = "0-1yr"
    elif tenure > 72:
        tenure_group = "4-6yr"
    elif tenure <= 12:
        tenure_group = "0-1yr"
    elif tenure <= 24:
        tenure_group = "1-2yr"
    elif tenure <= 48:
        tenure_group = "2-4yr"
    else:
        tenure_group = "4-6yr"

    # c. High risk profile indicator
    is_high_risk = 1 if (
        data.contract == "month-to-month"
        and data.paperlessbilling == "yes"
        and data.paymentmethod == "electronic_check"
    ) else 0

    # d. Tenure–charges interaction
    tenure_charge_interaction = data.tenure * data.monthlycharges

    # e. Senior citizen numeric mapping (training stored it as int 0/1)
    seniorcitizen = 1 if data.seniorcitizen == "yes" else 0

    # Construct the feature dict matching training categorical + numerical keys
    input_dict = {
        # Categorical
        "seniorcitizen": seniorcitizen,
        "partner": data.partner,
        "dependents": data.dependents,
        "internetservice": data.internetservice,
        "onlinesecurity": data.onlinesecurity,
        "onlinebackup": data.onlinebackup,
        "deviceprotection": data.deviceprotection,
        "techsupport": data.techsupport,
        "streamingtv": data.streamingtv,
        "streamingmovies": data.streamingmovies,
        "contract": data.contract,
        "paperlessbilling": data.paperlessbilling,
        "paymentmethod": data.paymentmethod,
        "tenure_group": tenure_group,
        # Numerical
        "tenure": float(data.tenure),
        "monthlycharges": data.monthlycharges,
        "security_services": security_services,
        "is_high_risk": is_high_risk,
        "tenure_charge_interaction": tenure_charge_interaction,
    }

    X = dv.transform([input_dict])
    return X


# -----------------------------
# 6. Home route
# -----------------------------

@app.get("/")
def home():
    return {"message": "Welcome to the Churn Prediction API!"}

# -----------------------------
# 6.1 Health Check
# -----------------------------

@app.get("/health")
def health():
    """
    Health check endpoint.
    Used by Streamlit, Docker, Render, Railway, etc.
    to verify that the API is running.
    """
    return {
        "status": "healthy"
    }

# -----------------------------
# 7. Prediction endpoint
# -----------------------------

@app.post("/predict")
def predict_churn(data: ChurnFeatures):
    """
    Accepts customer features and returns churn prediction
    with probability score.
    """
    if model is None or dv is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Try again.")

    try:

        X = prepare_input(data)

        proba = model.predict_proba(X)[0, 1]
        decision = bool(proba >= 0.5)

        return {
            "churn": decision,
            "churn_probability": round(float(proba), 4),
            "confidence": round(float(proba * 100 if decision else (1 - proba) * 100), 2),
            "message": "Customer is likely to churn." if decision else "Customer is likely to stay.",
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
