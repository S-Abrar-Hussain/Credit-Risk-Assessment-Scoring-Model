# ==============================================================================
# PROJECT:       Credit Risk Assessment & Scoring Model
# MODULE:        german_credit_classifier.py
# AUTHOR:        Syed Abrar Hussain
# INSTITUTION:   Department of Mechatronics & Control Engineering, UET Lahore
#
# DESCRIPTION:   Preprocessing of the German Credit dataset, categorical 
#                encoding, and comparative evaluation of Logistic Regression, 
#                Decision Trees, and Random Forest classifiers.
#
# DEPENDENCIES:  pandas, numpy, scikit-learn, matplotlib, seaborn
# ==============================================================================

# ==========================
# Import Libraries
# ==========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# ==========================
# Load Dataset
# ==========================

data = pd.read_csv("german_credit_data.csv")

print("\nFirst Five Rows:")
print(data.head())

print("\nDataset Information:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())

# ==========================
# Handle Missing Values
# ==========================

data["Saving accounts"] = data["Saving accounts"].fillna("Unknown")
data["Checking account"] = data["Checking account"].fillna("Unknown")

print("\nMissing Values After Cleaning:")
print(data.isnull().sum())

# ==========================
# Encode Categorical Columns
# ==========================

encoder = LabelEncoder()

categorical_columns = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose",
    "Risk",
]

for col in categorical_columns:
    data[col] = encoder.fit_transform(data[col])

# ==========================
# Define Features & Target
# ==========================

X = data.drop("Risk", axis=1)
y = data["Risk"]

# ==========================
# Train-Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

# ==========================================================
# Logistic Regression
# ==========================================================

print("\n==============================")
print("LOGISTIC REGRESSION")
print("==============================")

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

lr_prob = lr.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, lr_prob))

# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
)

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==========================================================
# Decision Tree
# ==========================================================

print("\n==============================")
print("DECISION TREE")
print("==============================")

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_prob = dt.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, dt_pred))

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))

print("ROC-AUC:", roc_auc_score(y_test, dt_prob))

# ==========================================================
# Random Forest
# ==========================================================

print("\n==============================")
print("RANDOM FOREST")
print("==============================")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_prob = rf.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

print("ROC-AUC:", roc_auc_score(y_test, rf_prob))

# ==========================================================
# Model Comparison
# ==========================================================

comparison = pd.DataFrame(
    {
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
        ],
        "Accuracy": [
            accuracy_score(y_test, y_pred),
            accuracy_score(y_test, dt_pred),
            accuracy_score(y_test, rf_pred),
        ],
        "Precision": [
            precision_score(y_test, y_pred),
            precision_score(y_test, dt_pred),
            precision_score(y_test, rf_pred),
        ],
        "Recall": [
            recall_score(y_test, y_pred),
            recall_score(y_test, dt_pred),
            recall_score(y_test, rf_pred),
        ],
        "F1-Score": [
            f1_score(y_test, y_pred),
            f1_score(y_test, dt_pred),
            f1_score(y_test, rf_pred),
        ],
        "ROC-AUC": [
            roc_auc_score(y_test, lr_prob),
            roc_auc_score(y_test, dt_prob),
            roc_auc_score(y_test, rf_prob),
        ],
    }
)

comparison = comparison.round(3)

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(comparison)

# ==========================================================
# Best Model
# ==========================================================

best_model = comparison.loc[comparison["Accuracy"].idxmax()]

print("\n==============================")
print("BEST PERFORMING MODEL")
print("==============================")

print(best_model)