from __future__ import annotations

import csv
import pickle
import random
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = MODEL_DIR / "student_performance_model.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.pkl"
DATASET_PATH = DATA_DIR / "student_performance_dataset.csv"

FEATURE_COLUMNS = [
    "hours_studied",
    "attendance",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
    "sample_question_papers_practiced",
    "extracurricular_activities",
]


@dataclass
class LinearRegressionModel:
    feature_means: list[float]
    feature_stds: list[float]
    weights: list[float]
    bias: float

    def _scale(self, row: list[float]) -> list[float]:
        scaled: list[float] = []
        for value, mean, std in zip(row, self.feature_means, self.feature_stds):
            scaled.append((value - mean) / std if std else 0.0)
        return scaled

    def predict(self, rows: list[list[float]]) -> list[float]:
        predictions: list[float] = []
        for row in rows:
            scaled_row = self._scale(row)
            score = self.bias + sum(weight * value for weight, value in zip(self.weights, scaled_row))
            predictions.append(score)
        return predictions


def mean_absolute_error(y_true: list[float], y_pred: list[float]) -> float:
    absolute_errors = [abs(actual - predicted) for actual, predicted in zip(y_true, y_pred)]
    return sum(absolute_errors) / len(absolute_errors)


def r2_score(y_true: list[float], y_pred: list[float]) -> float:
    y_mean = sum(y_true) / len(y_true)
    total_sum_squares = sum((actual - y_mean) ** 2 for actual in y_true)
    residual_sum_squares = sum((actual - predicted) ** 2 for actual, predicted in zip(y_true, y_pred))
    if total_sum_squares == 0:
        return 1.0
    return 1 - (residual_sum_squares / total_sum_squares)


def generate_dataset(rows: int = 600) -> list[dict[str, float]]:
    rng = random.Random(42)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset: list[dict[str, float]] = []
    for _ in range(rows):
        hours_studied = round(rng.uniform(1, 10), 2)
        attendance = round(rng.uniform(55, 100), 2)
        previous_score = round(rng.uniform(35, 98), 2)
        assignments_completed = rng.randint(0, 10)
        sleep_hours = round(rng.uniform(4.5, 9), 2)
        sample_question_papers_practiced = rng.randint(0, 10)
        extracurricular_activities = rng.randint(0, 1)
        noise = rng.gauss(0, 4.5)

        exam_score = (
            18
            + (hours_studied * 3.7)
            + (attendance * 0.22)
            + (previous_score * 0.33)
            + (assignments_completed * 1.4)
            + (sample_question_papers_practiced * 1.1)
            + (sleep_hours * 1.6)
            - (extracurricular_activities * 1.2)
            + noise
        )
        exam_score = round(max(0.0, min(exam_score, 100.0)), 2)

        dataset.append(
            {
                "hours_studied": hours_studied,
                "attendance": attendance,
                "previous_score": previous_score,
                "assignments_completed": assignments_completed,
                "sleep_hours": sleep_hours,
                "sample_question_papers_practiced": sample_question_papers_practiced,
                "extracurricular_activities": extracurricular_activities,
                "exam_score": exam_score,
            }
        )

    with DATASET_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=[*FEATURE_COLUMNS, "exam_score"])
        writer.writeheader()
        writer.writerows(dataset)

    return dataset


def split_dataset(dataset: list[dict[str, float]], ratio: float = 0.8) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    shuffled = dataset[:]
    random.Random(42).shuffle(shuffled)
    split_index = int(len(shuffled) * ratio)
    return shuffled[:split_index], shuffled[split_index:]


def compute_scaling(rows: list[list[float]]) -> tuple[list[float], list[float]]:
    feature_count = len(rows[0])
    means: list[float] = []
    stds: list[float] = []

    for feature_index in range(feature_count):
        column = [row[feature_index] for row in rows]
        mean = sum(column) / len(column)
        variance = sum((value - mean) ** 2 for value in column) / len(column)
        std = variance ** 0.5
        means.append(mean)
        stds.append(std if std else 1.0)

    return means, stds


def scale_rows(rows: list[list[float]], means: list[float], stds: list[float]) -> list[list[float]]:
    scaled_rows: list[list[float]] = []
    for row in rows:
        scaled_rows.append(
            [(value - mean) / std if std else 0.0 for value, mean, std in zip(row, means, stds)]
        )
    return scaled_rows


def train_linear_regression(rows: list[list[float]], targets: list[float]) -> LinearRegressionModel:
    means, stds = compute_scaling(rows)
    scaled_rows = scale_rows(rows, means, stds)
    feature_count = len(rows[0])
    weights = [0.0] * feature_count
    bias = 0.0
    learning_rate = 0.01
    epochs = 2500
    sample_count = len(rows)

    for _ in range(epochs):
        weight_gradients = [0.0] * feature_count
        bias_gradient = 0.0

        for features, actual in zip(scaled_rows, targets):
            predicted = bias + sum(weight * value for weight, value in zip(weights, features))
            error = predicted - actual
            for index, feature_value in enumerate(features):
                weight_gradients[index] += error * feature_value
            bias_gradient += error

        for index in range(feature_count):
            weights[index] -= learning_rate * (2 / sample_count) * weight_gradients[index]
        bias -= learning_rate * (2 / sample_count) * bias_gradient

    return LinearRegressionModel(feature_means=means, feature_stds=stds, weights=weights, bias=bias)


def train_and_save_model() -> dict[str, float]:
    dataset = generate_dataset()

    train_set, test_set = split_dataset(dataset)
    x_train = [[row[column] for column in FEATURE_COLUMNS] for row in train_set]
    y_train = [row["exam_score"] for row in train_set]
    x_test = [[row[column] for column in FEATURE_COLUMNS] for row in test_set]
    y_test = [row["exam_score"] for row in test_set]

    model = train_linear_regression(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "mae": round(mean_absolute_error(y_test, predictions), 3),
        "r2": round(r2_score(y_test, predictions), 3),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)
    with METADATA_PATH.open("wb") as metadata_file:
        pickle.dump({"metrics": metrics, "features": FEATURE_COLUMNS}, metadata_file)
    return metrics


def ensure_model() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        train_and_save_model()


def load_model():
    ensure_model()
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


def load_metadata() -> dict:
    ensure_model()
    with METADATA_PATH.open("rb") as metadata_file:
        return pickle.load(metadata_file)


def predict_score(student_data: dict[str, float]) -> float:
    model = load_model()
    frame = [[student_data[column] for column in FEATURE_COLUMNS]]
    score = float(model.predict(frame)[0])
    return round(max(0.0, min(score, 100.0)), 2)


def score_label(score: float) -> str:
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Average"
    return "Needs Improvement"
