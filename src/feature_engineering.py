from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings

# Ordered: first matching rule wins. Keywords are matched against lower-case labels.
_CATEGORY_RULES: list[tuple[str, list[str]]] = [
    ("Benign", settings.BENIGN_KEYWORDS),
    ("Mirai", ["mirai"]),
    ("DDoS", ["ddos"]),
    ("DoS", ["dos-", "dos_", "dos "]),
    ("Reconnaissance", ["recon", "portscan", "ping_sweep", "vulnerabilityscan", "hostdiscovery", "osscan"]),
    ("Web-based", ["sql", "xss", "commandinjection", "backdoor", "uploading_attack", "browserhijacking", "web"]),
    ("Brute Force", ["bruteforce", "brute_force", "dictionary"]),
    ("Spoofing", ["spoof", "mitm", "arp"]),
]


def attack_category(label: str) -> str:
    """Map one raw label to its attack family."""
    text = str(label).strip().lower()
    # exact "dos" label (no suffix) should still count as DoS
    if text == "dos":
        return "DoS"
    for category, keywords in _CATEGORY_RULES:
        if any(k in text for k in keywords):
            return category
    return "Other Attack"


def is_benign_label(label: str) -> bool:
    return attack_category(label) == "Benign"


def map_categories(labels) -> pd.Series:
    return pd.Series(labels).map(attack_category)


def clean_features(df: pd.DataFrame, label_col: str | None = None, drop_duplicates: bool = True):
    """
    Generic cleaning applied to raw data (training AND uploads).

    * strips whitespace from column names
    * drops identifier columns (IPs, ports, timestamps, ids)
    * converts +/-inf to NaN (values are imputed later, on training statistics)
    * optionally drops exact duplicate rows

    Returns (clean_df, info) where info reports what was changed.
    """
    info: dict = {"rows_in": int(len(df))}
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    ident = {c.lower() for c in settings.IDENTIFIER_COLUMNS}
    dropped = [c for c in df.columns if c.lower() in ident and c != label_col]
    df = df.drop(columns=dropped)
    info["identifier_columns_dropped"] = dropped

    feat_cols = [c for c in df.columns if c != label_col]
    num = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    inf_count = int(np.isinf(num.to_numpy(dtype="float64", na_value=np.nan)).sum()) if len(num) else 0
    num = num.replace([np.inf, -np.inf], np.nan)
    info["infinite_values"] = inf_count
    info["missing_values_after_coercion"] = int(num.isna().sum().sum())
    for c in feat_cols:
        df[c] = num[c]

    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        info["duplicates_removed"] = int(before - len(df))
    else:
        info["duplicates_removed"] = 0
    info["rows_out"] = int(len(df))
    return df.reset_index(drop=True), info
