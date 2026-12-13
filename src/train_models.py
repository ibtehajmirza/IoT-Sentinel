

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from config import settings
from src import data_loader
from src.evaluation import binary_metrics, evaluate_model, rank_models
from src.feature_engineering import attack_category, is_benign_label
from src.preprocessing import PreparedData, prepare_training_data

# which feature matrix each algorithm uses
USES_SCALED = {"random_forest": False, "decision_tree": False, "knn": True}


def build_model(key: str):
    if key == "random_forest":
        return RandomForestClassifier(**settings.RANDOM_FOREST_PARAMS)
    if key == "decision_tree":
        return DecisionTreeClassifier(**settings.DECISION_TREE_PARAMS)
    if key == "knn":
        return KNeighborsClassifier(**settings.KNN_PARAMS)
    raise ValueError(f"Unknown model '{key}'")


def _matrices(data: PreparedData, key: str):
    if USES_SCALED[key]:
        return data.Xs_train, data.Xs_test
    return data.X_train, data.X_test


def _knn_training_subset(X, y):
    """Stratified cap on KNN training rows (prediction cost grows with training size)."""
    cap = settings.KNN_MAX_TRAIN_ROWS
    if len(X) <= cap:
        return X, y
    counts = np.bincount(y)
    # classes with a single row cannot be stratified; keep those rows always
    ok = counts[y] >= 2
    Xo, yo = X[ok], y[ok]
    X_keep, _, y_keep, _ = train_test_split(
        Xo, yo, train_size=min(cap, len(Xo) - len(np.unique(yo))), stratify=yo,
        random_state=settings.RANDOM_STATE)
    return (np.concatenate([X_keep, X[~ok]]) if (~ok).any() else X_keep,
            np.concatenate([y_keep, y[~ok]]) if (~ok).any() else y_keep)

def train_one(key: str, data: PreparedData):
    Xtr, Xte = _matrices(data, key)
    ytr = data.y_train
    if key == "knn":
        Xtr, ytr = _knn_training_subset(Xtr, ytr)
    model = build_model(key)
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    train_seconds = time.perf_counter() - t0
    metrics = evaluate_model(model, Xte, data.y_test, data.preprocessor.classes, train_seconds)
    metrics["train_rows_used"] = int(len(Xtr))
    metrics["binary"] = _binary_view(model, Xte, data)
    if hasattr(model, "feature_importances_"):
        metrics["feature_importance"] = {
            f: float(v) for f, v in zip(data.preprocessor.feature_names, model.feature_importances_)}
    return model, metrics


def _binary_view(model, Xte, data: PreparedData) -> dict:
    classes = np.array(data.preprocessor.classes)
    pred = classes[model.predict(Xte)]
    true = classes[data.y_test]
    return binary_metrics(true, pred, is_benign_label)