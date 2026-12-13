from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.tree import export_text

from config import settings

TREE_MODELS = {"random_forest", "decision_tree"}


def _to_3d(sv, n_features: int) -> np.ndarray:
    """Normalise SHAP output to (samples, features, classes) across SHAP versions."""
    if isinstance(sv, list):                       # old API: list of (samples, features)
        return np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:                               # single-output
        return sv[:, :, None]
    return sv


def global_importance(model_key: str, model, feature_names, X_sample=None, y_sample=None,
                      scorer_X=None) -> pd.DataFrame:
    """Global importance table. Tree models: impurity-based. KNN: permutation importance."""
    if hasattr(model, "feature_importances_"):
        df = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        df["method"] = "Impurity decrease (built-in)"
    else:
        if scorer_X is None or y_sample is None:
            raise ValueError("KNN importance needs scaled sample data and labels.")
        n = min(len(scorer_X), 400)
        r = permutation_importance(model, scorer_X.iloc[:n], y_sample[:n], n_repeats=2,
                                   scoring="f1_macro", random_state=settings.RANDOM_STATE, n_jobs=-1)
        df = pd.DataFrame({"feature": feature_names, "importance": np.clip(r.importances_mean, 0, None)})
        df["method"] = "Permutation importance (macro-F1 drop)"
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def shap_explainer(model):
    return shap.TreeExplainer(model)


def shap_values_for(model, X: pd.DataFrame, max_rows: int = 300) -> tuple[np.ndarray, pd.DataFrame]:
    """SHAP values (samples, features, classes) for tree models on a sample of X."""
    Xs = X.iloc[:max_rows]
    sv = shap_explainer(model).shap_values(Xs.to_numpy(), check_additivity=False)
    return _to_3d(sv, X.shape[1]), Xs


def local_contributions_tree(model, x_row: pd.DataFrame, class_index: int) -> pd.DataFrame:
    """SHAP contribution of every feature to the given class for ONE record."""
    sv = shap_explainer(model).shap_values(x_row.to_numpy(), check_additivity=False)
    sv = _to_3d(sv, x_row.shape[1])
    contrib = sv[0, :, class_index]
    df = pd.DataFrame({"feature": x_row.columns, "value": x_row.iloc[0].to_numpy(), "contribution": contrib})
    df["abs"] = df["contribution"].abs()
    return df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)


def local_contributions_occlusion(model, x_row_scaled: pd.DataFrame, baseline_scaled: pd.Series,
                                  class_index: int) -> pd.DataFrame:
    """
    Model-agnostic local explanation for KNN: replace each feature by the training
    median (scaled baseline) and see how much the predicted-class probability drops.
    Positive contribution = the feature's actual value supports this class.
    """
    classes = list(model.classes_)
    col = classes.index(class_index)
    base_p = model.predict_proba(x_row_scaled)[0, col]
    variants = []
    for f in x_row_scaled.columns:
        v = x_row_scaled.copy()
        v[f] = baseline_scaled[f]
        variants.append(v)
    probs = model.predict_proba(pd.concat(variants, ignore_index=True))[:, col]
    df = pd.DataFrame({"feature": x_row_scaled.columns,
                       "value": x_row_scaled.iloc[0].to_numpy(),
                       "contribution": base_p - probs})
    df["abs"] = df["contribution"].abs()
    return df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)


def decision_tree_rules(model, feature_names, max_depth: int = 4) -> str:
    return export_text(model, feature_names=list(feature_names), max_depth=max_depth)


def decision_path_text(model, x_row: pd.DataFrame, feature_names, class_names) -> list[str]:
    """Human-readable rule path followed by one record through the Decision Tree."""
    node_ids = model.decision_path(x_row).indices
    tree = model.tree_
    steps = []
    for nid in node_ids:
        if tree.children_left[nid] == tree.children_right[nid]:
            continue
        f = feature_names[tree.feature[nid]]
        thr = tree.threshold[nid]
        val = x_row.iloc[0][f]
        op = "<=" if val <= thr else ">"
        steps.append(f"{f} = {val:.4g} {op} {thr:.4g}")
    return steps


def narrative(pred_class: str, category: str, contrib: pd.DataFrame, top: int = 5) -> str:
    """Plain-language summary built from the real contribution table."""
    rows = contrib.head(top)
    up = rows[rows["contribution"] > 0]["feature"].tolist()
    down = rows[rows["contribution"] < 0]["feature"].tolist()
    text = f"The model predicted **{pred_class}** ({category}). "
    if up:
        text += "Features pushing towards this class: " + ", ".join(f"`{f}`" for f in up) + ". "
    if down:
        text += "Features pushing against it: " + ", ".join(f"`{f}`" for f in down) + ". "
    text += ("This describes how the model weighed the inputs; it is not proof of what caused the traffic.")
    return text
