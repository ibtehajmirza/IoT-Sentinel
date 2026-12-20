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


def build_pdf(summary: dict, model_key: str, source_name: str, metrics: dict | None,
              optional_eval: dict | None = None, column_report: dict | None = None) -> bytes:
    buf = io.BytesIO()
    now = datetime.now()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
        title=f"{settings.APP_NAME} Security Analysis Report", author=settings.AUTHOR,
        subject=settings.APP_DESCRIPTION, creator=f"{settings.APP_NAME} v{settings.APP_VERSION}",
        keywords="IoT, intrusion detection, CICIoT2023, machine learning")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#0b3a8a"), fontSize=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1d4ed8"), spaceBefore=10,
                        keepWithNext=True)
    body = ss["BodyText"]
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.grey)

    def table(rows, widths=None, header=True):
        t = Table(rows, colWidths=widths, hAlign="LEFT")
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                 ("FONTSIZE", (0, 0), (-1, -1), 9),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                      ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(style))
        return t

    S = []
    S.append(Paragraph(f"{settings.APP_NAME} - Security Analysis Report", h1))
    S.append(Paragraph(settings.APP_SUBTITLE, small))
    S.append(Spacer(1, 6))
    S.append(table([
        ["Project", settings.APP_NAME],
        ["Report generated", now.strftime("%Y-%m-%d %H:%M")],
        ["Selected model", settings.MODEL_NAMES.get(model_key, model_key)],
        ["Analysed file", source_name],
        ["Project developer", settings.AUTHOR],
    ], widths=[45 * mm, 120 * mm], header=False))

    S.append(Paragraph("Dataset information", h2))
    rows = [["Reference dataset", settings.DATASET_NAME],
            ["Analysed records", f"{summary['total']:,}"]]
    if metrics:
        di, li = metrics.get("data_info", {}), metrics.get("load_info", {})
        rows += [["Model training mode", f"{metrics.get('mode', '?').title()} ({li.get('rows_loaded', 0):,} rows loaded "
                                         f"of {li.get('rows_available', 0):,})"],
                 ["Features / classes", f"{di.get('n_features', '?')} / {di.get('n_classes', '?')}"],
                 ["Training / test rows", f"{di.get('train_rows', 0):,} / {di.get('test_rows', 0):,}"]]
    if column_report:
        rows.append(["Feature columns matched", f"{column_report['matched']}  (missing: {len(column_report['missing'])})"])
    S.append(table(rows, widths=[55 * mm, 110 * mm], header=False))

    S.append(Paragraph("Detection summary", h2))
    S.append(table([["Metric", "Value"],
                    ["Total records", f"{summary['total']:,}"],
                    ["Benign", f"{summary['benign']:,}"],
                    ["Malicious", f"{summary['malicious']:,}"],
                    ["Critical + High severity", f"{summary['critical_high']:,}"],
                    ["Mean confidence", f"{summary['mean_confidence']:.1%}"]],
                   widths=[80 * mm, 40 * mm]))
    S.append(Spacer(1, 4))
    for line in findings_text(summary):
        S.append(Paragraph("- " + line, body))

    S.append(Paragraph("Attack distribution (predicted)", h2))
    if summary["categories"]:
        S.append(table([["Attack category", "Records", "Share of malicious"]] +
                       [[k, f"{v:,}", f"{v / summary['malicious']:.1%}"] for k, v in summary["categories"].items()],
                       widths=[70 * mm, 30 * mm, 40 * mm]))
    else:
        S.append(Paragraph("No malicious records were predicted.", body))

    S.append(Paragraph("Severity breakdown", h2))
    S.append(table([["Severity", "Records"]] + [[k, f"{summary['severity'][k]:,}"] for k in SEVERITY_ORDER],
                   widths=[60 * mm, 40 * mm]))
    S.append(Paragraph("Severity is rule-based on the attack category (see config/settings.py); it is not the model's confidence.", small))

    S.append(Paragraph("Evaluation information", h2))
    if metrics and model_key in metrics.get("models", {}):
        m = metrics["models"][model_key]
        S.append(Paragraph("Held-out test-set results from training (not from the analysed file):", body))
        S.append(table([["Accuracy", "Macro precision", "Macro recall", "Macro F1", "Train time", "Predict time"],
                        [f"{m['accuracy']:.4f}", f"{m['precision_macro']:.4f}", f"{m['recall_macro']:.4f}",
                         f"{m['f1_macro']:.4f}", f"{m['train_seconds']:.1f}s", f"{m['predict_seconds']:.2f}s"]]))
    else:
        S.append(Paragraph("No training evaluation is available.", body))
    if optional_eval:
        S.append(Spacer(1, 4))
        S.append(Paragraph(
            f"The uploaded file contained labels ({optional_eval['labelled_rows']:,} rows). Exact-label agreement: "
            f"{optional_eval['exact_label_accuracy']:.1%}; malicious-vs-benign agreement: "
            f"{optional_eval['malicious_vs_benign_accuracy']:.1%}.", body))

    S.append(Paragraph("Defensive recommendations", h2))
    recs = recommendations_for(summary["categories"].keys())
    if recs:
        for cat, items in recs:
            S.append(Paragraph(f"<b>{cat}</b>", body))
            for it in items:
                S.append(Paragraph("- " + it, body))
    else:
        S.append(Paragraph("No malicious categories were detected, so no category-specific actions apply. "
                           "Continue routine monitoring.", body))
    S.append(Paragraph("IoT Sentinel only recommends actions; it never blocks devices or changes network configuration.", small))

    S.append(Paragraph("Limitations", h2))
    S.append(Paragraph(
        "This report is based on offline analysis of an uploaded CSV of pre-extracted flow features. It is not live "
        "network monitoring. Machine-learning predictions can be wrong, cover only attack types present in "
        "CICIoT2023, and do not prove that an attack occurred.", body))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(18 * mm, 10 * mm, settings.OWNER_ID)
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(S, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
