from __future__ import annotations

import argparse
import hashlib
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


def build_split_info(data: PreparedData, all_metrics: dict) -> dict:
    """
    Evidence that every algorithm used the SAME train/test split: split settings, row counts and a
    fingerprint of the test set (labels + row ids). All models are evaluated on data.y_test.
    """
    fp = hashlib.sha1(np.asarray(data.y_test).tobytes()
                      + np.asarray(data.X_test.index.to_numpy()).tobytes()).hexdigest()
    test_rows = {m["test_rows"] for m in all_metrics.values()}
    return {
        "method": "stratified train_test_split",
        "test_size": settings.TEST_SIZE,
        "random_state": settings.RANDOM_STATE,
        "train_rows": int(len(data.X_train)),
        "test_rows": int(len(data.X_test)),
        "test_set_fingerprint": fp,
        "same_test_set_for_all_models": len(test_rows) == 1 and data.X_test.shape[0] in test_rows,
        "models": {k: {"train_rows_used": int(m["train_rows_used"]), "test_rows": int(m["test_rows"]),
                       "features": "scaled" if USES_SCALED[k] else "imputed (unscaled)"}
                   for k, m in all_metrics.items()},
    }


def generalisation_check(data: PreparedData, progress=None) -> dict | None:
    """
    Group-aware robustness check: hold out one whole attack FAMILY (e.g. DDoS), train on
    the rest, and measure how many held-out records are still flagged as malicious
    (i.e. not predicted Benign). Random splits put near-identical flows in both train and
    test, which flatters accuracy; this tests behaviour on an attack type never seen.

    Limitations: only the *malicious-vs-benign* outcome is meaningful (the held-out
    family's own label does not exist in training); one family is held out; trained on
    a capped sample for speed.
    """
    classes = np.array(data.preprocessor.classes)
    fam = np.array([attack_category(c) for c in classes])
    attack_fams = sorted({f for f in fam if f != "Benign"})
    if len(attack_fams) < 2:
        return None
    y_names_train = classes[data.y_train]
    fam_train = np.array([attack_category(c) for c in y_names_train])
    # hold out the attack family with the most training rows
    sizes = {f: int((fam_train == f).sum()) for f in attack_fams}
    held = max(sizes, key=sizes.get)

    mask_tr = fam_train != held
    y_te_names = classes[data.y_test]
    fam_te = np.array([attack_category(c) for c in y_te_names])
    mask_te = fam_te == held
    if mask_te.sum() == 0 or mask_tr.sum() < 10:
        return None

    cap = 100_000
    idx = np.flatnonzero(mask_tr)
    if len(idx) > cap:
        idx = np.random.default_rng(settings.RANDOM_STATE).choice(idx, cap, replace=False)
    ytr = data.y_train[idx]
    benign_mask_te = fam_te == "Benign"

    result = {"held_out_family": held, "held_out_test_rows": int(mask_te.sum()),
              "benign_test_rows": int(benign_mask_te.sum()), "models": {}}
    for i, key in enumerate(settings.MODEL_KEYS):
        Xtr, Xte = _matrices(data, key)
        Xtr_sub = Xtr.iloc[idx]
        if key == "knn":
            Xtr_sub, ytr_k = _knn_training_subset(Xtr_sub, ytr)
        else:
            ytr_k = ytr
        m = build_model(key)
        m.fit(Xtr_sub, ytr_k)
        pred_names = classes[m.predict(Xte[mask_te])]
        flagged = float(np.mean([not is_benign_label(p) for p in pred_names]))
        entry = {"unseen_family_flagged_malicious": flagged}
        if benign_mask_te.any():
            pb = classes[m.predict(Xte[benign_mask_te])]
            entry["benign_false_alarm_rate"] = float(np.mean([not is_benign_label(p) for p in pb]))
        result["models"][key] = entry
        if progress:
            progress((i + 1) / len(settings.MODEL_KEYS))
    return result


def run_training(mode: str = "quick", quick_rows: int | None = None,
                 skip_generalisation: bool = False, progress=None, log=print) -> dict:
    """Full training workflow. Returns the metrics dictionary that was saved."""
    def step(frac, msg):
        log(msg)
        if progress:
            progress(frac, msg)

    step(0.02, f"Loading dataset ({mode} mode)...")
    df, label_col, load_info = data_loader.load_training_data(mode, quick_rows=quick_rows)
    step(0.15, f"Loaded {load_info['rows_loaded']:,} rows. Cleaning and splitting...")
    data = prepare_training_data(df, label_col)
    del df
    step(0.25, f"{data.info['train_rows']:,} train / {data.info['test_rows']:,} test rows, "
               f"{data.info['n_features']} features, {data.info['n_classes']} classes.")

    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for i, key in enumerate(settings.MODEL_KEYS):
        name = settings.MODEL_NAMES[key]
        step(0.25 + 0.15 * i, f"Training {name}...")
        model, metrics = train_one(key, data)
        joblib.dump(model, settings.MODELS_DIR / f"{key}.joblib", compress=3)
        all_metrics[key] = metrics
        log(f"  {name}: acc={metrics['accuracy']:.4f} macro-F1={metrics['f1_macro']:.4f} "
            f"train={metrics['train_seconds']:.1f}s")

    gen = None
    if settings.RUN_GENERALISATION_CHECK and not skip_generalisation:
        step(0.75, "Running unseen-attack-family generalisation check...")
        gen = generalisation_check(data)

    joblib.dump(data.preprocessor, settings.MODELS_DIR / "preprocessor.joblib", compress=3)

    # small held-out sample for the SHAP page (stratified-ish random sample)
    n = min(2000, len(data.X_test))
    sel = np.random.default_rng(settings.RANDOM_STATE).choice(len(data.X_test), n, replace=False)
    joblib.dump({"X": data.X_test.iloc[sel].reset_index(drop=True),
                 "y": data.y_test[sel]}, settings.MODELS_DIR / "explain_sample.joblib", compress=3)

    ranking = rank_models(all_metrics)
    payload = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "load_info": load_info,
        "data_info": data.info,
        "feature_names": data.preprocessor.feature_names,
        "class_names": data.preprocessor.classes,
        "class_categories": {c: attack_category(c) for c in data.preprocessor.classes},
        "best_model_metric": settings.BEST_MODEL_METRIC,
        "split_info": build_split_info(data, all_metrics),
        "ranking": ranking,
        "best_model": ranking[0]["model"],
        "models": all_metrics,
        "generalisation": gen,
        "hyperparameters": {"random_forest": settings.RANDOM_FOREST_PARAMS,
                            "decision_tree": settings.DECISION_TREE_PARAMS,
                            "knn": settings.KNN_PARAMS},
        "author": settings.OWNER_ID,
    }
    with open(settings.MODELS_DIR / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
    step(1.0, f"Done. Best model by {settings.BEST_MODEL_METRIC}: {settings.MODEL_NAMES[ranking[0]['model']]}")
    return payload


def main():
    ap = argparse.ArgumentParser(description="Train IoT Sentinel models on CICIoT2023.")
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--rows", type=int, default=None, help="Quick-mode target row count")
    ap.add_argument("--skip-generalisation", action="store_true")
    args = ap.parse_args()
    try:
        run_training(args.mode, args.rows, args.skip_generalisation)
    except data_loader.DatasetNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
