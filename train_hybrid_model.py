from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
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
from sklearn.preprocessing import StandardScaler


def clean_frame(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(axis=0).copy()
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna(axis=0)
    if target not in frame:
        raise ValueError(f"Target column {target!r} was not found")
    labels = frame.pop(target).astype(int)
    return frame, labels


def metrics(y_true: pd.Series, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "classification_report": classification_report(
            y_true, predictions, target_names=["normal", "attack"], zero_division=0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CICIDS2017 hybrid IDS")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", default=Path("artifacts"), type=Path)
    parser.add_argument("--target", default="Attack_Binary")
    parser.add_argument("--features", default=15, type=int)
    parser.add_argument("--test-size", default=0.2, type=float)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.data} ...")
    features, labels = clean_frame(pd.read_csv(args.data, low_memory=False), args.target)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=args.test_size, stratify=labels, random_state=42
    )

    selector = SelectKBest(mutual_info_classif, k=min(args.features, x_train.shape[1]))
    x_train_selected = selector.fit_transform(x_train, y_train)
    x_test_selected = selector.transform(x_test)
    selected_features = x_train.columns[selector.get_support()].tolist()

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_selected)
    x_test_scaled = scaler.transform(x_test_selected)

    random_forest = RandomForestClassifier(
        n_estimators=250, class_weight="balanced", n_jobs=-1, random_state=42
    )
    random_forest.fit(x_train_selected, y_train)
    rf_probabilities = random_forest.predict_proba(x_test_selected)[:, 1]
    rf_predictions = (rf_probabilities >= 0.5).astype(int)

    normal_train = x_train_scaled[y_train.to_numpy() == 0]
    isolation_forest = IsolationForest(
        n_estimators=200, contamination="auto", n_jobs=-1, random_state=42
    )
    isolation_forest.fit(normal_train)
    anomaly_predictions = (isolation_forest.predict(x_test_scaled) == -1).astype(int)
    anomaly_scores = -isolation_forest.score_samples(x_test_scaled)

    # The hybrid flags an attack when either the trained classifier or the anomaly detector agrees.
    hybrid_predictions = np.maximum(rf_predictions, anomaly_predictions)
    hybrid_probabilities = np.maximum(rf_probabilities, np.clip(anomaly_scores, 0, 1))

    report = {
        "rows": int(len(labels)),
        "features_before_selection": int(features.shape[1]),
        "selected_features": selected_features,
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "class_counts": {str(k): int(v) for k, v in labels.value_counts().sort_index().items()},
        "random_forest": metrics(y_test, rf_predictions, rf_probabilities),
        "hybrid": metrics(y_test, hybrid_predictions, hybrid_probabilities),
        "hybrid_confusion_matrix": confusion_matrix(y_test, hybrid_predictions).tolist(),
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump(
        {
            "selector": selector,
            "scaler": scaler,
            "random_forest": random_forest,
            "isolation_forest": isolation_forest,
            "all_features": features.columns.tolist(),
            "features": selected_features,
            "target": args.target,
        },
        args.output / "hybrid_ids.joblib",
    )

    matrix = confusion_matrix(y_test, hybrid_predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(args.output / "confusion_matrix.png", dpi=150)
    plt.close()
    print(json.dumps({"selected_features": selected_features, "hybrid": report["hybrid"]}, indent=2))


if __name__ == "__main__":
    main()