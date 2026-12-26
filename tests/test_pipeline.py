import json
import unittest

import numpy as np
import pandas as pd
from django.conf import settings
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from predictor.scoring import get_scorer
from src.data.loader import load_config, load_raw_data, validate_data
from src.features.engineering import run_cleaning_pipeline
from src.features.schema import FEATURES, TARGET
from src.models.train import best_f2_threshold

RAW_TARGET = "default payment next month"


def raw_frame():
    row = {
        "ID": 1, "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 5, "MARRIAGE": 0, "AGE": 24,
        **{f"PAY_{i}": 0 for i in (0, 2, 3, 4, 5, 6)},
        **{f"BILL_AMT{i}": 700 - 100 * i for i in range(1, 7)},
        **{f"PAY_AMT{i}": 70 for i in range(1, 7)},
        RAW_TARGET: 1,
    }
    no_balance = {**row, "ID": 2, **{f"BILL_AMT{i}": 0 for i in range(1, 7)}}
    return pd.DataFrame([row, no_balance])


class DataTest(unittest.TestCase):

    def test_validation(self):
        config = load_config()
        self.assertTrue(validate_data(raw_frame(), config))
        with self.assertRaises(ValueError):
            validate_data(raw_frame().drop(columns=RAW_TARGET), config)

    def test_raw_file_missing_is_explicit(self):
        with self.assertRaises(FileNotFoundError):
            load_raw_data({"data": {"raw_path": "data/raw/absent.xls"}})

    def test_cleaning_pipeline(self):
        clean = run_cleaning_pipeline(raw_frame())
        self.assertEqual(set(clean.columns), {*FEATURES, TARGET})
        first = clean.iloc[0]
        self.assertEqual((first["EDUCATION"], first["MARRIAGE"]), (4, 3))
        self.assertEqual((first["BILL_AMT_MEAN"], first["BILL_AMT_TREND"], first["BILL_AMT_MAX"]),
                         (350, 500, 600))
        self.assertAlmostEqual(first["PAY_RATIO"], 0.2)
        self.assertEqual(clean.iloc[1]["PAY_RATIO"], 0)  # pas de division par zéro


class ModelTest(unittest.TestCase):

    def test_threshold_separates_perfect_scores(self):
        self.assertEqual(best_f2_threshold([0, 0, 1, 1], np.array([0.1, 0.2, 0.8, 0.9])), 0.8)

    def test_published_metrics_match_the_shipped_model(self):
        """Les chiffres du README viennent de metrics.json : ils doivent être recalculables."""
        config = load_config()["data"]
        df = pd.read_csv(settings.BASE_DIR / config["processed_path"])
        _, X_test, _, y_test = train_test_split(
            df[FEATURES], df[TARGET], test_size=config["test_size"],
            random_state=config["random_state"], stratify=df[TARGET],
        )
        published = json.loads((settings.MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        proba = get_scorer().pipeline.predict_proba(X_test)[:, 1]
        self.assertAlmostEqual(roc_auc_score(y_test, proba), published["test"]["roc_auc"], places=3)
        recall = (proba[y_test == 1] >= published["threshold"]).mean()
        self.assertAlmostEqual(recall, published["test"]["recall"], places=2)
