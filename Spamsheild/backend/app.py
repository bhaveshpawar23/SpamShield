from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path
import pandas as pd
import joblib
import json

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "spam_detector.pkl"
DATA_PATH = BASE_DIR / "data" / "spam_messages.csv"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

model = joblib.load(MODEL_PATH)

df = pd.read_csv(DATA_PATH)

df["message"] = (
    df["message"]
    .fillna("")
    .astype(str)
)

df["label"] = (
    df["label"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
)

if METRICS_PATH.exists():

    with open(
        METRICS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        model_metrics = json.load(file)

else:

    model_metrics = {}


@app.route("/")
def home():

    return jsonify({
        "status": "online",
        "service": "SpamShield ML API"
    })


@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    data = request.get_json(
        silent=True
    ) or {}

    message = str(
        data.get(
            "message",
            ""
        )
    ).strip()

    if not message:

        return jsonify({
            "error": "Message is required"
        }), 400


    prediction = str(
        model.predict(
            [message]
        )[0]
    ).lower()


    probabilities = (
        model.predict_proba(
            [message]
        )[0]
    )


    classes = [
        str(item).lower()
        for item in model.classes_
    ]


    probability_data = {}

    for cls, probability in zip(
        classes,
        probabilities
    ):

        probability_data[cls] = round(
            float(probability) * 100,
            2
        )


    return jsonify({

        "prediction":
            prediction,

        "confidence":
            round(
                float(
                    max(probabilities)
                ) * 100,
                2
            ),

        "probabilities":
            probability_data
    })


@app.route("/dataset")
def dataset():

    records = (
        df[
            ["label", "message"]
        ]
        .to_dict(
            orient="records"
        )
    )

    return jsonify(records)


@app.route("/stats")
def stats():

    return jsonify({

        "total":
            int(len(df)),

        "spam":
            int(
                (
                    df["label"] == "spam"
                ).sum()
            ),

        "normal":
            int(
                (
                    df["label"] == "normal"
                ).sum()
            )
    })


@app.route("/metrics")
def metrics():

    return jsonify({

        "accuracy":
            model_metrics.get(
                "accuracy",
                0
            ),

        "precision":
            model_metrics.get(
                "precision",
                0
            ),

        "recall":
            model_metrics.get(
                "recall",
                0
            ),

        "f1_score":
            model_metrics.get(
                "f1_score",
                0
            ),

        "confusion_matrix":
            model_metrics.get(
                "confusion_matrix",
                [
                    [0, 0],
                    [0, 0]
                ]
            )
    })


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
