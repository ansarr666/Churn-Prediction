#!/usr/bin/env python
# coding: utf-8

# Telco Customer Churn Prediction

# Predicting which customers are likely to leave a telecom company using machine learning.

import os
import pickle
import warnings
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

warnings.filterwarnings('ignore')

# 1. Data Loading & Initial Exploration

df = pd.read_csv("data\WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2. Data Cleaning & Preprocessing

df.columns = df.columns.str.lower().str.replace(' ', '_')   # Column normalization

categorical_columns = df.select_dtypes(include="object").columns  

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_')    # Categorical value normalization


df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')  # TotalCharges type fix

df['totalcharges'].isnull().sum()

df = df.dropna(subset=["totalcharges"])  # There are 11 missing values in totalcharges. Inspecting these reveals they all have tenure = 0, representing brand new customers who haven't completed a billing cycle. I have imputed these missing values with 0 since they have not yet accumulated charges.

df["churn"] = df["churn"].map({"no": 0, "yes": 1})  # Target encoding

# 3. Feature Engineering

# a. Average monthly charge
df['avg_monthly_charge'] = df['totalcharges'] / df['tenure'].replace(0, 1)
df['monthly_charge_diff'] = df['monthlycharges'] - df['avg_monthly_charge']

# b. Security services count
security_cols = ['onlinesecurity', 'onlinebackup', 'deviceprotection', 'techsupport']
df['security_services'] = df[security_cols].apply(
    lambda row: sum(1 for v in row if str(v).lower() == 'yes'), axis=1
)

# c. Tenure groups (binning)
df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], 
                            labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr'])

# d. Streaming service indicator
df['has_streaming'] = ((df['streamingtv'] == 'yes') | (df['streamingmovies'] == 'yes')).astype(int)

# e. High risk profile indicator
df['is_high_risk'] = (
    (df['contract'] == 'month-to-month') & 
    (df['paperlessbilling'] == 'yes') & 
    (df['paymentmethod'] == 'electronic_check')
).astype(int)

# f. Tenure charges interaction
df['tenure_charge_interaction'] = df['tenure'] * df['monthlycharges']



categorical = [
    'seniorcitizen', 'partner', 'dependents', 'multiplelines', 'internetservice', 'onlinesecurity', 
    'onlinebackup', 'deviceprotection', 'techsupport', 'streamingtv',  'streamingmovies',
    'contract', 'paperlessbilling', 'paymentmethod', 'tenure_group'
]

numerical = [
    'tenure', 'monthlycharges', 'security_services', 'is_high_risk','tenure_charge_interaction',
    'avg_monthly_charge', 'monthly_charge_diff', 'has_streaming'              
]


# 4. Train/Val/Test Split

df_train, df_test = train_test_split(df, test_size=0.2, random_state=1, stratify=df["churn"])  # Stratified splitting to preserve class distribution

df_train = df_train.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

y_train = df_train.churn.values
y_test = df_test.churn.values

del df_train['churn']
del df_test['churn'] 
'''
 To ensures the model doesn't accidentally "cheat" by looking at the 
 correct answers while it's trying to learn or make predictions
'''

columns_to_drop = [
    'gender', 
    'phoneservice', 
    'multiplelines', 
    'totalcharges', 
    'avg_monthly_charge', 
    'monthly_charge_diff', 
    'has_streaming'
]

df.drop(columns=columns_to_drop, inplace=True, errors='ignore')

dv = DictVectorizer(sparse=False)  # Practical choice that handles both categorical (one-hot) and numerical features in one step

train_dicts = df_train[categorical + numerical].to_dict(orient='records')
X_train = dv.fit_transform(train_dicts)

test_dicts = df_test[categorical + numerical].to_dict(orient='records')
X_test = dv.transform(test_dicts)

# 5. Model Training

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000, random_state=1, class_weight='balanced')
model.fit(X_train, y_train)

y_pred = model.predict_proba(X_test)[:, 1] # Taking the first column cause we are only interested in the churn part
churn_decision = (y_pred >= 0.5)

# 6. Evaluation Metrics


auc_score = roc_auc_score(y_test, y_pred)  # Calculate ROC-AUC
print(f"Test ROC-AUC: {auc_score:.4f}\n")

print(classification_report(y_test, churn_decision, target_names=['Stayed', 'Churned'])) # Classification Report

# 7. Save final serialized model

# a. Create the 'models' folder automatically if it doesn't exist
os.makedirs('models', exist_ok=True)

# b. Save the trained model and vectorizer together
with open('models/final_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'dv': dv}, f)

print("Model and vectorizer saved successfully to 'models/final_model.pkl'!")

