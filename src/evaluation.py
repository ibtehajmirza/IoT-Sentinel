from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from config import settings


def timed_predict(model, X):
    t0 = time.perf_counter()
    pred = model.predict(X)
    return pred, time.perf_counter() - t0


def evaluate_model(model, X_test, y_test, class_names: list[str], train_seconds: float) -> dict:
    """Return a JSON-serialisable metrics dictionary for one trained model."""
    labels = list(range(len(class_names)))
    pred, pred_seconds = timed_predict(model, X_test)

    p_m, r_m, f_m, _ = precision_recall_fscore_support(
        y_test, pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_test, pred, labels=labels, average="weighted", zero_division=0)

    report = classification_report(
        y_test, pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, pred, labels=labels)

    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(p_m), "recall_macro": float(r_m), "f1_macro": float(f_m),
        "precision_weighted": float(p_w), "recall_weighted": float(r_w), "f1_weighted": float(f_w),
        "train_seconds": float(train_seconds),
        "predict_seconds": float(pred_seconds),
        "predict_ms_per_record": float(1000 * pred_seconds / max(len(X_test), 1)),
        "test_rows": int(len(X_test)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "class_names": class_names,
    }


def binary_metrics(y_true_names, y_pred_names, is_benign) -> dict:
    """Benign-vs-malicious view of multiclass results (detection rate / false alarms)."""
    t = np.array([not is_benign(x) for x in y_true_names])
    p = np.array([not is_benign(x) for x in y_pred_names])
    tp, fn = int((t & p).sum()), int((t & ~p).sum())
    fp, tn = int((~t & p).sum()), int((~t & ~p).sum())
    return {
        "malicious_detection_rate": tp / (tp + fn) if tp + fn else None,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def rank_models(all_metrics: dict, metric: str | None = None) -> list[dict]:
    """Rank models by the configured metric (default macro-F1), ties broken by macro recall."""
    metric = metric or settings.BEST_MODEL_METRIC
    rows = [{"model": k, "name": settings.MODEL_NAMES.get(k, k), "score": m[metric],
             "recall_macro": m["recall_macro"]} for k, m in all_metrics.items()]
    rows.sort(key=lambda r: (r["score"], r["recall_macro"]), reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


METRIC_EXPLANATIONS = {
    "accuracy": "Share of all test records classified correctly. Can look high even when rare attacks are missed.",
    "precision_macro": "Of the records predicted as a class, how many truly belong to it, averaged equally over classes. Low precision = false alarms.",
    "recall_macro": "Of the records that truly belong to a class, how many were found, averaged equally over classes. Low recall = missed attacks (the costliest error in intrusion detection).",
    "f1_macro": "Harmonic mean of macro precision and recall. Every class counts equally, so it is the metric used to choose the best model.",
    "f1_weighted": "F1 averaged by class size. Dominated by the biggest classes, so it is closer to accuracy.",
}