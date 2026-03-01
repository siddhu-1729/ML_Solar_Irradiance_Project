import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "latitude",
    "longitude",
    "avg_solar_irradiance_kwh_m2_day",
    "avg_temp_c",
    "avg_wind_speed_m_s",
    "annual_rainfall_mm",
    "elevation_m",
    "terrain_slope_percent",
]
TARGET = "safe_to_install"


def rule_based_relabel(df: pd.DataFrame) -> pd.Series:
    score = (
        (df["avg_solar_irradiance_kwh_m2_day"] >= 5.0).astype(int)
        + (df["avg_wind_speed_m_s"] <= 8).astype(int)
        + (df["annual_rainfall_mm"] <= 1600).astype(int)
        + ((df["elevation_m"] >= 20) & (df["elevation_m"] <= 1500)).astype(int)
        + (df["terrain_slope_percent"] <= 6).astype(int)
        + ((df["avg_temp_c"] >= 18) & (df["avg_temp_c"] <= 36)).astype(int)
    )
    return (score >= 5).astype(int)


def train(dataset_path: str, model_out: str, metrics_out: str, random_state: int = 42) -> None:
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=FEATURES + [TARGET])

    x = df[FEATURES]
    y = df[TARGET].astype(int)
    class_counts = y.value_counts()

    if y.nunique() < 2:
        print(
            "WARNING: Detected a single class in target. "
            "Applying strict rule-based relabeling from feature values."
        )
        y = rule_based_relabel(df)
        df[TARGET] = y
        class_counts = y.value_counts()
        print(f"Updated class distribution: {class_counts.to_dict()}")

    if y.nunique() < 2:
        raise ValueError(
            "Still only one class after relabeling. Regenerate data with more variability "
            "or larger --n_points."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y if class_counts.min() >= 2 else None,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    proba = pipeline.predict_proba(x_test)
    classes = list(pipeline.classes_)
    if 1 in classes:
        y_prob = proba[:, classes.index(1)]
    else:
        y_prob = (y_pred == 1).astype(float)
    roc_auc = float(roc_auc_score(y_test, y_prob)) if y_test.nunique() > 1 else None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "class_distribution": y.value_counts().to_dict(),
        "rows_used": int(len(df)),
        "features": FEATURES,
    }

    model_dir = os.path.dirname(model_out)
    metrics_dir = os.path.dirname(metrics_out)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)
    joblib.dump(pipeline, model_out)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="data/processed/andhra_solar_dataset.csv")
    parser.add_argument("--model_out", type=str, default="models/solar_safety_model.joblib")
    parser.add_argument("--metrics_out", type=str, default="models/metrics.json")
    args = parser.parse_args()
    train(dataset_path=args.dataset, model_out=args.model_out, metrics_out=args.metrics_out)


if __name__ == "__main__":
    main()
