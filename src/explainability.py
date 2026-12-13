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