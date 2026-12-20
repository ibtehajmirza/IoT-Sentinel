from __future__ import annotations

import time

import numpy as np
import pandas as pd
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


# ----------------------------------------------------------------------------
# Results comparison (tables and written discussion)
# ----------------------------------------------------------------------------
def comparison_table(models: dict, names: dict | None = None) -> pd.DataFrame:
    """One column per algorithm, one row per metric (used by the app and the CSV download)."""
    names = names or settings.MODEL_NAMES
    cols = {}
    for k, v in models.items():
        b = v.get("binary") or {}
        cols[names.get(k, k)] = {
            "Accuracy": v["accuracy"],
            "Precision (macro)": v["precision_macro"],
            "Recall (macro)": v["recall_macro"],
            "F1 (macro)": v["f1_macro"],
            "F1 (weighted)": v["f1_weighted"],
            "Malicious detection rate": b.get("malicious_detection_rate"),
            "False alarm rate (benign flagged)": b.get("false_alarm_rate"),
            "Train rows used": v.get("train_rows_used"),
            "Training time (s)": v["train_seconds"],
            "Prediction time (s)": v["predict_seconds"],
            "ms / record": v["predict_ms_per_record"],
        }
    return pd.DataFrame(cols)


_TIE_MARGIN = 0.005          # macro-F1 difference below this is called "practically tied"
_NON_CLASS_ROWS = {"accuracy", "macro avg", "weighted avg", "micro avg"}


def comparison_discussion(payload: dict) -> list[str]:
    """
    Plain-language discussion of the results, written ONLY from the saved metrics
    (nothing is assumed). Returns markdown strings, one finding per item.
    """
    models = payload["models"]
    names = settings.MODEL_NAMES
    metric = payload.get("best_model_metric", settings.BEST_MODEL_METRIC)
    ranking = payload.get("ranking") or rank_models(models, metric)
    best = ranking[0]["model"]
    bm = models[best]
    out: list[str] = []

    # 1) who performed best and by how much
    leads = [f"{r['name']} ({bm[metric] - models[r['model']][metric]:+.4f})" for r in ranking[1:]]
    text = (f"**{names[best]} performed best** with macro-F1 {bm[metric]:.4f} "
            f"(accuracy {bm['accuracy']:.4f}, macro recall {bm['recall_macro']:.4f}). "
            f"Its macro-F1 lead over the others: {', '.join(leads)}.")
    if len(ranking) > 1 and bm[metric] - models[ranking[1]["model"]][metric] < _TIE_MARGIN:
        text += (f" The gap to {ranking[1]['name']} is below {_TIE_MARGIN}, so the two are practically tied; "
                 "speed and interpretability should then decide.")
    out.append(text)

    # 2) accuracy versus macro-F1
    gaps = {k: v["accuracy"] - v["f1_macro"] for k, v in models.items()}
    lo, hi = min(gaps.values()), max(gaps.values())
    if lo > 0.01:
        out.append(f"For every model accuracy is higher than macro-F1 (by {lo:.3f} to {hi:.3f}). Large classes such as "
                   "DDoS floods dominate accuracy, while rarer attacks lower macro-F1, which is why macro-F1 is used to rank the models.")
    elif hi <= 0.01:
        out.append(f"Accuracy and macro-F1 are close for every model (gap at most {hi:.3f}), so rare attack classes are handled "
                   "almost as well as the large classes. Macro-F1 is still used for ranking because it cannot hide weak classes.")
    else:
        out.append(f"Accuracy exceeds macro-F1 by up to {hi:.3f} for some models (smallest gap {lo:.3f}); where the gap is large, "
                   "rare attack classes are classified less reliably than the big ones. Macro-F1 is used for ranking for that reason.")

    # 3) security view (benign vs malicious)
    det = {k: (v.get("binary") or {}).get("malicious_detection_rate") for k, v in models.items()}
    fal = {k: (v.get("binary") or {}).get("false_alarm_rate") for k, v in models.items()}

    def _top(d, pick):
        target = pick(d.values())
        return [names[k] for k, v in d.items() if abs(v - target) < 1e-12], target

    if all(x is not None for x in det.values()):
        who, val = _top(det, max)
        line = ("Security view: " + (f"all models detect {val:.2%} of malicious flows. " if len(who) == len(det)
                                     else f"{' and '.join(who)} detect{'s' if len(who) == 1 else ''} the most malicious flows ({val:.2%}). "))
        if all(x is not None for x in fal.values()):
            who, val = _top(fal, min)
            line += (f"All models raise {val:.2%} false alarms on benign traffic." if len(who) == len(fal)
                     else f"{' and '.join(who)} raise{'s' if len(who) == 1 else ''} the fewest false alarms on benign traffic ({val:.2%}).")
        out.append(line)

    # 4) cost
    tr = min(models, key=lambda k: models[k]["train_seconds"])
    pf = min(models, key=lambda k: models[k]["predict_ms_per_record"])
    ps = max(models, key=lambda k: models[k]["predict_ms_per_record"])
    out.append(f"Cost: {names[tr]} trained fastest ({models[tr]['train_seconds']:.2f} s). {names[pf]} predicts fastest "
               f"({models[pf]['predict_ms_per_record']:.4f} ms/record) and {names[ps]} slowest "
               f"({models[ps]['predict_ms_per_record']:.4f} ms/record), which matters for real-time detection.")

    # 5) weakest classes of the best model
    rep = bm.get("classification_report") or {}
    scored = sorted(((c, d["f1-score"], int(d.get("support", 0))) for c, d in rep.items()
                     if c not in _NON_CLASS_ROWS and d.get("support", 0) > 0), key=lambda t: t[1])
    weak = [t for t in scored if t[1] < 0.99][:3]
    if weak:
        out.append(f"Weakest classes for {names[best]} (lowest F1): " +
                   "; ".join(f"{c} (F1 {f:.3f}, {n:,} test rows)" for c, f, n in weak) +
                   ". These are the classes most likely to be missed or mislabelled.")
    elif scored:
        out.append(f"Every class scores F1 of at least 0.99 for {names[best]} on this test set "
                   f"(lowest: {scored[0][0]}, F1 {scored[0][1]:.3f}).")

    # 6) limitations that affect how far the comparison can be trusted
    si = payload.get("split_info") or {}
    capped = [names[k] for k, d in (si.get("models") or {}).items()
              if d.get("train_rows_used", 0) < si.get("train_rows", 0)]
    if capped:
        out.append(f"Fairness note: {', '.join(capped)} was trained on a capped sample of the training split "
                   "(prediction cost grows with training size), which may slightly understate its performance.")
    gen = payload.get("generalisation")
    if gen:
        gtxt = ", ".join(f"{names[k]} {v['unseen_family_flagged_malicious']:.1%}" for k, v in gen["models"].items())
        out.append(f"Unseen-attack check: with the whole {gen['held_out_family']} family removed from training, the share "
                   f"still flagged as malicious was {gtxt}.")
    out.append("All results come from one random stratified split; near-identical flows can sit on both sides, so real-world "
               "accuracy may be lower than shown.")
    return out
