"""Chargement du modèle et calcul du score, indépendants de la couche HTTP."""
import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import pandas as pd
from django.conf import settings

from src.features.schema import FEATURES


class ModelUnavailable(Exception):
    """Les artefacts du modèle sont absents."""


@dataclass(frozen=True)
class Scorer:
    pipeline: object
    threshold: float

    def score(self, features: dict) -> float:
        # DataFrame nommé : l'ordre des colonnes ne dépend pas de celui de la requête.
        row = pd.DataFrame([features], columns=FEATURES)
        return float(self.pipeline.predict_proba(row)[0, 1])


@lru_cache(maxsize=1)
def get_scorer() -> Scorer:
    """Charge le modèle au premier appel, puis le garde en mémoire."""
    try:
        pipeline = joblib.load(settings.MODEL_DIR / "model.joblib")
        metrics = json.loads((settings.MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelUnavailable(str(exc)) from exc
    pipeline[-1].n_jobs = 1  # une ligne à la fois : le parallélisme coûterait plus qu'il ne rapporte
    return Scorer(pipeline=pipeline, threshold=metrics["threshold"])


def risk_level(score: float) -> str:
    if score > 0.6:
        return "élevé"
    if score > 0.3:
        return "moyen"
    return "faible"
