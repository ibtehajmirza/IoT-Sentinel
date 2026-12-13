from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from config import settings
from src.feature_engineering import clean_features


class FeatureMismatchError(ValueError):
    """Uploaded data does not contain the features the models need."""


@dataclass
class Preprocessor:
    feature_names: list[str] = field(default_factory=list)
    medians: dict[str, float] = field(default_factory=dict)
    scaler: StandardScaler = field(default_factory=StandardScaler)
    label_encoder: LabelEncoder = field(default_factory=LabelEncoder)
    label_column: str = "label"
    fitted: bool = False

    # ---- fit (training rows only) ----------------------------------------
    def fit(self, X_train: pd.DataFrame, y_train) -> "Preprocessor":
        self.feature_names = list(X_train.columns)
        self.medians = {c: float(np.nanmedian(X_train[c])) if X_train[c].notna().any() else 0.0
                        for c in self.feature_names}
        imputed = self._impute(X_train)
        self.scaler.fit(imputed)
        self.label_encoder.fit(pd.Series(y_train).astype(str))
        self.fitted = True
        return self

    # ---- transform --------------------------------------------------------
    def _impute(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.feature_names].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        return X.fillna(pd.Series(self.medians)).astype("float64")

    def check_columns(self, df: pd.DataFrame) -> dict:
        cols = {str(c).strip() for c in df.columns}
        missing = [c for c in self.feature_names if c not in cols]
        extra = [c for c in cols if c not in set(self.feature_names)]
        return {"missing": missing, "extra": extra,
                "matched": len(self.feature_names) - len(missing)}

    def transform_frame(self, df: pd.DataFrame, allow_missing: bool = False):
        """
        Align an arbitrary dataframe to the training features.
        Returns (X_imputed, X_scaled, report). Missing columns raise
        FeatureMismatchError unless allow_missing=True (then median-filled).
        """
        self._require_fitted()
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        rep = self.check_columns(df)
        if rep["missing"] and not allow_missing:
            raise FeatureMismatchError(
                f"{len(rep['missing'])} required feature column(s) are missing, e.g. "
                f"{rep['missing'][:5]}. Upload CICIoT2023-style feature CSVs.")
        for c in rep["missing"]:
            df[c] = np.nan
        X = self._impute(df)
        scaled = pd.DataFrame(self.scaler.transform(X), columns=self.feature_names, index=X.index)
        return X, scaled, rep

    def encode_labels(self, y) -> np.ndarray:
        return self.label_encoder.transform(pd.Series(y).astype(str))

    @property
    def classes(self) -> list[str]:
        return list(self.label_encoder.classes_)

    def _require_fitted(self):
        if not self.fitted:
            raise RuntimeError("Preprocessor is not fitted.")