from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# =========================
# FILE PATHS
# =========================

BASE = Path(__file__).resolve().parent

DATA_PATH = BASE / "data" / "spam_messages.csv"

MODEL_PATH = BASE / "model" / "spam_detector.pkl"

METRICS_PATH = BASE / "model" / "metrics.json"


# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(DATA_PATH)


# Clean columns
df["message"] = (
    df["message"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["label"] = (
    df["label"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
)


# =========================
# INPUT AND TARGET
# =========================

X = df["message"]

y = df["label"]


# =========================
# TRAIN / TEST SPLIT
# =========================

Xtr, Xte, ytr, yte = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =========================
# MACHINE LEARNING MODEL
# =========================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )
    ),

    (
        "nb",
        MultinomialNB()
    )
])


# =========================
# TRAIN MODEL
# =========================

model.fit(
    Xtr,
    ytr
)


# =========================
# PREDICT TEST DATA
# =========================

yp = model.predict(
    Xte
)


# =========================
# EVALUATION METRICS
# =========================

accuracy = accuracy_score(
    yte,
    yp
)

precision = precision_score(
    yte,
    yp,
    pos_label="spam",
    zero_division=0
)

recall = recall_score(
    yte,
    yp,
    pos_label="spam",
    zero_division=0
)

f1 = f1_score(
    yte,
    yp,
    pos_label="spam",
    zero_division=0
)


# =========================
# CONFUSION MATRIX
# =========================

matrix = confusion_matrix(
    yte,
    yp,
    labels=[
        "normal",
        "spam"
    ]
)


# =========================
# SAVE METRICS
# =========================

metrics = {

    "accuracy":
        round(
            accuracy * 100,
            2
        ),

    "precision":
        round(
            precision * 100,
            2
        ),

    "recall":
        round(
            recall * 100,
            2
        ),

    "f1_score":
        round(
            f1 * 100,
            2
        ),

    "confusion_matrix":
        matrix.tolist(),

    "training_samples":
        len(Xtr),

    "testing_samples":
        len(Xte)

}


# =========================
# SAVE MODEL
# =========================

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


joblib.dump(
    model,
    MODEL_PATH
)


# =========================
# SAVE METRICS FILE
# =========================

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# =========================
# DISPLAY RESULTS
# =========================

print()
print("=" * 35)
print("       MODEL EVALUATION")
print("=" * 35)

print(
    "Accuracy :",
    metrics["accuracy"],
    "%"
)

print(
    "Precision:",
    metrics["precision"],
    "%"
)

print(
    "Recall   :",
    metrics["recall"],
    "%"
)

print(
    "F1-Score :",
    metrics["f1_score"],
    "%"
)

print()
print("Confusion Matrix:")
print(matrix)

print()
print(
    "Training Samples:",
    len(Xtr)
)

print(
    "Testing Samples :",
    len(Xte)
)

print()
print(
    "Model saved to:",
    MODEL_PATH
)

print(
    "Metrics saved to:",
    METRICS_PATH
)

print("=" * 35)
