"""Contrat des variables d'entrée, partagé par l'entraînement et l'API."""

FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT_MEAN", "BILL_AMT_TREND", "BILL_AMT_MAX",
    "PAY_AMT_MEAN", "PAY_RATIO",
]
TARGET = "target"
