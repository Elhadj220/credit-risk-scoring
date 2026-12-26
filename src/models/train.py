"""
Entraîne le modèle de scoring et écrit deux artefacts versionnés :

- artifacts/model.joblib : pipeline scikit-learn (standardisation + Random Forest) ;
- artifacts/metrics.json : seuil de décision, métriques et versions utilisées.

Usage : python -m src.models.train
"""
import json
import logging
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.loader import load_config
from src.features.schema import FEATURES, TARGET

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


def build_model(config: dict):
    params = config["model"]
    return make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            class_weight=params["class_weight"],
            random_state=config["data"]["random_state"],
            n_jobs=2,
        ),
    )


def best_f2_threshold(y_true, y_proba) -> float:
    """Seuil maximisant F2 : manquer un défaut coûte plus cher qu'une fausse alerte."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # Le dernier couple (1, 0) n'a pas de seuil associé.
    precision, recall = precision[:-1], recall[:-1]
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    return float(thresholds[np.argmax(f2)])


def evaluate(y_true, y_proba, threshold: float) -> dict:
    y_pred = y_proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(threshold, 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_proba)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(config: dict, df: pd.DataFrame):
    data_cfg = config["data"]
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET],
        test_size=data_cfg["test_size"], random_state=data_cfg["random_state"], stratify=df[TARGET],
    )
    model = build_model(config)

    # Le seuil est choisi par validation croisée sur le train uniquement :
    # le jeu de test ne sert qu'à l'évaluation finale.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=data_cfg["random_state"])
    oof = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    threshold = round(best_f2_threshold(y_train, oof), 2)

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)

    report = {
        "threshold": threshold,
        "cross_validation_roc_auc": round(float(roc_auc_score(y_train, oof)), 4),
        "test": evaluate(y_test, proba, threshold),
        "test_default_threshold": evaluate(y_test, proba, 0.5),
        "baseline_roc_auc": round(
            float(roc_auc_score(y_test, baseline.predict_proba(X_test)[:, 1])), 4
        ),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": FEATURES,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    return model, report


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config()
    df = pd.read_csv(ROOT / config["data"]["processed_path"])
    model, report = train(config, df)

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.joblib", compress=3)
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Artefacts écrits dans %s\n%s", ARTIFACTS, json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
