"""Train, evaluate, and persist the Random Forest request classifier."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import DATA_PATH, write_synthetic_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "request_classifier.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "evaluation_metrics.json"


def train_and_evaluate() -> dict[str, Any]:
    if not DATA_PATH.exists():
        write_synthetic_csv()
    frame = pd.read_csv(DATA_PATH)
    if frame.empty or frame[["text", "category"]].isna().any().any():
        raise ValueError("El conjunto de entrenamiento está vacío o contiene campos sin valor.")

    texts = frame["text"].astype(str)
    labels = frame["category"].astype(str)
    class_names = sorted(labels.unique().tolist())
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode", sublinear_tf=True)),
        ("classifier", RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(train_texts, train_labels)
    predicted = pipeline.predict(test_texts)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels, predicted, labels=class_names, average="weighted", zero_division=0
    )

    file_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    result: dict[str, Any] = {
        "model_name": "RandomForest + TF-IDF",
        "trained_at": datetime.now(UTC).isoformat(),
        "dataset_path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "dataset_sha256": file_hash,
        "samples_total": int(len(frame)),
        "samples_train": int(len(train_texts)),
        "samples_test": int(len(test_texts)),
        "classes": class_names,
        "accuracy": float(accuracy_score(test_labels, predicted)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "confusion_matrix": confusion_matrix(test_labels, predicted, labels=class_names).tolist(),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No hay un modelo entrenado. Entrena el clasificador primero.")
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict[str, Any] | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def predict_request(text: str) -> tuple[str, float]:
    model = load_model()
    category = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    class_index = list(model.classes_).index(category)
    return category, float(probabilities[class_index])


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate(), ensure_ascii=False, indent=2))
