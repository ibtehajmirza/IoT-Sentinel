from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import settings
from src.threat_assessment import SEVERITY_ORDER, recommendations_for


def summarize_analysis(results: pd.DataFrame) -> dict:
    """Aggregate numbers used by the dashboard, threat page and PDF."""
    n = len(results)
    malicious = results[results["Attack Category"] != "Benign"]
    sev = results["Severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    return {
        "total": int(n),
        "benign": int(n - len(malicious)),
        "malicious": int(len(malicious)),
        "categories": malicious["Attack Category"].value_counts().to_dict(),
        "classes": malicious["Predicted Class"].value_counts().to_dict(),
        "severity": {k: int(v) for k, v in sev.items()},
        "critical_high": int(sev["Critical"] + sev["High"]),
        "low_confidence_malicious": int(results["Status"].str.contains("low confidence").sum()),
        "mean_confidence": float(results["Confidence"].mean()) if n else 0.0,
    }


def findings_text(summary: dict) -> list[str]:
    """Plain-language findings derived strictly from the summary numbers."""
    out = []
    n = summary["total"]
    if n == 0:
        return ["No records were analysed."]
    out.append(f"{summary['malicious']:,} of {n:,} records ({summary['malicious'] / n:.1%}) were classified as malicious "
               "by the selected model.")
    if summary["categories"]:
        top, cnt = next(iter(summary["categories"].items()))
        out.append(f"The most frequent attack category was {top} ({cnt:,} records).")
    if summary["critical_high"]:
        out.append(f"{summary['critical_high']:,} records were rated Critical or High severity and should be investigated first.")
    if summary["low_confidence_malicious"]:
        out.append(f"{summary['low_confidence_malicious']:,} malicious predictions have low model confidence "
                   f"(below {settings.LOW_CONFIDENCE_THRESHOLD:.0%}) and need manual review.")
    if summary["malicious"] == 0:
        out.append("No malicious activity was detected by the selected model. This does not guarantee the traffic is safe.")
    return out


def results_to_csv_bytes(results: pd.DataFrame) -> bytes:
    return results.to_csv(index=False).encode("utf-8")


