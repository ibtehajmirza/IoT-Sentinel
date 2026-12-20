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


