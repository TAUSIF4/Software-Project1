from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from backend.database import fetch_recent_predictions, init_db, save_prediction
from backend.model_utils import (
    FEATURE_COLUMNS,
    load_metadata,
    predict_score,
    score_label,
    train_and_save_model,
)


app = Flask(__name__, template_folder="frontend/templates", static_folder="frontend/static")
init_db()
load_metadata()


def parse_payload(payload: dict) -> dict:
    return {
        "student_name": str(payload["student_name"]).strip(),
        "hours_studied": float(payload["hours_studied"]),
        "attendance": float(payload["attendance"]),
        "previous_score": float(payload["previous_score"]),
        "assignments_completed": int(payload["assignments_completed"]),
        "sleep_hours": float(payload["sleep_hours"]),
        "sample_question_papers_practiced": int(payload["sample_question_papers_practiced"]),
        "extracurricular_activities": int(payload["extracurricular_activities"]),
    }


@app.route("/")
def index():
    metadata = load_metadata()
    return render_template(
        "index.html",
        model_metrics=metadata["metrics"],
        features=FEATURE_COLUMNS,
    )


@app.get("/api/history")
def history():
    return jsonify(fetch_recent_predictions())


@app.post("/api/predict")
def predict():
    try:
        payload = parse_payload(request.get_json(force=True))
        if not payload["student_name"]:
            return jsonify({"error": "Student name is required."}), 400
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Invalid input. Please check all fields."}), 400

    model_input = {key: value for key, value in payload.items() if key != "student_name"}
    predicted_score = predict_score(model_input)
    performance = score_label(predicted_score)

    record = {
        **payload,
        "predicted_score": predicted_score,
        "performance_label": performance,
    }
    save_prediction(record)

    return jsonify(
        {
            "student_name": payload["student_name"],
            "predicted_score": predicted_score,
            "performance_label": performance,
        }
    )


@app.post("/api/retrain")
def retrain():
    metrics = train_and_save_model()
    return jsonify({"message": "Model retrained successfully.", "metrics": metrics})


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "0") == "1")
