"""
PDF report generation utility for SYNORA (Phase 5 Research Engine) using ReportLab.
Produces transparent academic research reports with validation status, protocol
provenance, branch outputs, fusion methodology, waveform & CWT representations,
limitations, and non-diagnostic disclaimers.
"""

import base64
import io
import json
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .protocol import default_historical_protocol


CLASS_NAMES = {
    "CD": "Conduction Disturbance (CD)",
    "HYP": "Hypertrophy (HYP)",
    "MI": "Myocardial Infarction (MI)",
    "NORM": "Normal ECG Pattern (NORM)",
    "STTC": "ST/T-Change (STTC)",
}


def _format_provenance_label(val: Any) -> str:
    mapping = {
        "source_verified": "Source-Verified",
        "user_confirmed": "User-Confirmed",
        "legacy_compatibility_assumed": "Legacy Compatibility Assumed",
        "unknown": "Unknown (Pre-Enforcement Record)",
    }
    return mapping.get(str(val or "unknown"), str(val))


def generate_pdf_report(record: Any) -> io.BytesIO:
    """
    Builds a research analysis PDF report from a PredictionRecord ORM object or dictionary.

    Returns:
        io.BytesIO containing the generated PDF binary data.
    """
    buffer = io.BytesIO()
    short_id = str(getattr(record, "id", "report"))[:8]
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
        title=f"SYNORA ECG Research Report ({short_id})",
        author="SYNORA ECG Research & Education Workbench",
        subject="12-Lead ECG Dual-Branch CWT2DCNN Evaluation Report",
        creator="SYNORA Research Report Exporter",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=colors.HexColor("#132A32"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#425961"),
    )
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#054E4D"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=12,
        textColor=colors.HexColor("#263C44"),
    )
    body_bold = ParagraphStyle(
        "DocBodyBold",
        parent=body_style,
        fontName="Helvetica-Bold",
    )
    warning_box_style = ParagraphStyle(
        "WarningBox",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#9B2C2C"),
    )
    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=10.5,
    )
    table_header = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.white,
    )

    meta_cell_style = ParagraphStyle(
        "MetaCell",
        parent=body_style,
        fontSize=7.6,
        leading=10.0,
    )

    story = []

    classes = record.classes if isinstance(record.classes, list) else json.loads(record.classes)
    scalo_probs = record.scalogram_probs if isinstance(record.scalogram_probs, list) else json.loads(record.scalogram_probs)
    scalo_preds = record.scalogram_preds if isinstance(record.scalogram_preds, list) else json.loads(record.scalogram_preds)
    phaso_probs = record.phasogram_probs if isinstance(record.phasogram_probs, list) else json.loads(record.phasogram_probs)
    phaso_preds = record.phasogram_preds if isinstance(record.phasogram_preds, list) else json.loads(record.phasogram_preds)
    fusion_probs = record.fusion_probs if isinstance(record.fusion_probs, list) else json.loads(record.fusion_probs)
    fusion_preds = record.fusion_preds if isinstance(record.fusion_preds, list) else json.loads(record.fusion_preds)

    if len(classes) != 5 or any(
        len(arr) != 5
        for arr in (scalo_probs, scalo_preds, phaso_probs, phaso_preds, fusion_probs, fusion_preds)
    ):
        raise ValueError("Corrupted prediction arrays in record: expected 5 classes.")

    thresholds_dict = record.thresholds if isinstance(record.thresholds, dict) else json.loads(record.thresholds)
    scalo_thresholds = thresholds_dict.get("scalogram", [0.5] * len(classes))
    phaso_thresholds = thresholds_dict.get("phasogram", [0.5] * len(classes))
    fusion_thresholds = thresholds_dict.get("fusion", [0.5] * len(classes))

    proto_dict = default_historical_protocol()
    raw_proto = getattr(record, "protocol_metadata", None)
    if raw_proto:
        try:
            parsed_proto = raw_proto if isinstance(raw_proto, dict) else json.loads(raw_proto)
            if isinstance(parsed_proto, dict):
                proto_dict.update(parsed_proto)
        except Exception:
            pass

    source_filename = str(record.filename or "unknown.csv")
    is_synthetic = "synthetic" in source_filename.lower()

    # Header (SYNORA identity only; zero legacy product branding)
    story.append(Paragraph("SYNORA — ECG Research &amp; Education Report", title_style))
    story.append(
        Paragraph(
            "Phase 5 CWT Research Engine · Continuous Wavelet Transform Dual-Branch 2D-CNN Ensemble Analysis",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 8))

    # Non-diagnostic disclaimer banner
    disclaimer_text = (
        "<b>ACADEMIC RESEARCH PROTOTYPE — NOT CLINICALLY VALIDATED</b><br/>"
        "This output was generated by an experimental dual-branch deep learning system "
        "(CWT Scalogram &amp; Phasogram 2D-CNN, Phase 5 patient-disjoint PTB-XL checkpoints). "
        "Reported numbers are uncalibrated neural-network sigmoid scores compared against fixed "
        "validation cutoffs, not calibrated clinical disease probabilities. Do not use for patient diagnosis or medical decision-making."
    )
    disclaimer_table = Table([[Paragraph(disclaimer_text, warning_box_style)]], colWidths=[540])
    disclaimer_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF5F5")),
            ("BORDER", (0, 0), (-1, -1), 1, colors.HexColor("#FEB2B2")),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(disclaimer_table)
    story.append(Spacer(1, 10))

    # Record Metadata, Validation Status & Protocol Provenance
    sample_origin_note = (
        "SYNTHETIC DEMO SIGNAL (Mathematical sinus waveform, not patient ECG)"
        if is_synthetic
        else "Submitted 12-Lead CSV Recording"
    )
    compat_mode = str(proto_dict.get("compatibility_mode", "strict"))
    if compat_mode == "strict":
        validation_summary_str = "PASSED — Strict 1000×12 finite float32 (100 Hz, mV, PTB-XL I–V6)"
    elif compat_mode == "legacy_compatibility":
        validation_summary_str = "LEGACY COMPATIBILITY — 1000×12 finite float32 (protocol fields assumed)"
    else:
        validation_summary_str = "HISTORICAL RECORD — 1000×12 finite float32 (prior to metadata audit)"

    provenance_detail = (
        f"Rate: {_format_provenance_label(proto_dict.get('sampling_rate_provenance'))} · "
        f"Units: {_format_provenance_label(proto_dict.get('amplitude_unit_provenance'))} · "
        f"Leads: {_format_provenance_label(proto_dict.get('lead_order_provenance'))}"
    )

    meta_data = [
        [
            Paragraph("<b>Session Audit ID:</b>", meta_cell_style),
            Paragraph(escape(str(record.id)), meta_cell_style),
            Paragraph("<b>Inference UTC:</b>", meta_cell_style),
            Paragraph(escape(str(record.timestamp)), meta_cell_style),
        ],
        [
            Paragraph("<b>Source File:</b>", meta_cell_style),
            Paragraph(escape(source_filename), meta_cell_style),
            Paragraph("<b>Input Origin:</b>", meta_cell_style),
            Paragraph(escape(sample_origin_note), meta_cell_style),
        ],
        [
            Paragraph("<b>Input Validation Status:</b>", meta_cell_style),
            Paragraph(escape(validation_summary_str), meta_cell_style),
            Paragraph("<b>Inference Latency:</b>", meta_cell_style),
            Paragraph(f"{float(record.processing_time_ms):.1f} ms", meta_cell_style),
        ],
        [
            Paragraph("<b>Protocol Provenance:</b>", meta_cell_style),
            Paragraph(escape(provenance_detail), meta_cell_style),
            Paragraph("<b>CSV Header Kind:</b>", meta_cell_style),
            Paragraph(escape(str(proto_dict.get("header_kind", "unknown"))), meta_cell_style),
        ],
        [
            Paragraph("<b>Model &amp; Preprocessing:</b>", meta_cell_style),
            Paragraph("CWT2DCNN (11.47M/branch) · (12, 224, 224) · cmor2.0-1.0 · 128 scales (0.5–40 Hz)", meta_cell_style),
            Paragraph("<b>Ensemble Method:</b>", meta_cell_style),
            Paragraph("50:50 equal-weight sigmoid probability average (frozen Phase 5 checkpoints)", meta_cell_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[108, 170, 92, 170])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Results Table (Branch Scores + Fusion + Cutoffs + Threshold Flags)
    story.append(Paragraph("Model Branch &amp; 50:50 Fusion Output Scores", section_heading))
    story.append(
        Paragraph(
            "Values below are uncalibrated sigmoid output scores evaluated against frozen Phase 5 patient-disjoint "
            "validation thresholds (threshold flag marks scores at or above the cutoff; not clinical probabilities).",
            body_style,
        )
    )
    story.append(Spacer(1, 5))

    headers = [
        Paragraph("Superclass Label", table_header),
        Paragraph("Scalogram Score (Cutoff / Flag)", table_header),
        Paragraph("Phasogram Score (Cutoff / Flag)", table_header),
        Paragraph("50:50 Fusion Score", table_header),
        Paragraph("Fusion Cutoff", table_header),
        Paragraph("Fusion Flag", table_header),
    ]
    table_rows = [headers]

    for idx, cls in enumerate(classes):
        s_prob = float(scalo_probs[idx])
        p_prob = float(phaso_probs[idx])
        f_prob = float(fusion_probs[idx])
        s_thresh = float(scalo_thresholds[idx]) if idx < len(scalo_thresholds) else 0.5
        p_thresh = float(phaso_thresholds[idx]) if idx < len(phaso_thresholds) else 0.5
        f_thresh = float(fusion_thresholds[idx]) if idx < len(fusion_thresholds) else 0.5

        s_flag = "&ge; Cutoff" if bool(scalo_preds[idx] == 1) else "&lt; Cutoff"
        p_flag = "&ge; Cutoff" if bool(phaso_preds[idx] == 1) else "&lt; Cutoff"
        is_pos = bool(fusion_preds[idx] == 1)

        badge_color = "#047857" if (is_pos and cls == "NORM") else ("#B91C1C" if is_pos else "#334155")
        badge_text = "POSITIVE (>= Cutoff)" if is_pos else "NEGATIVE (< Cutoff)"
        badge_html = f"<font color='{badge_color}'><b>{escape(badge_text)}</b></font>"

        row = [
            Paragraph(f"<b>{escape(cls)}</b> — {escape(CLASS_NAMES.get(cls, cls))}", table_cell),
            Paragraph(f"{s_prob:.4f} (T:{s_thresh:.3f}, {s_flag})", table_cell),
            Paragraph(f"{p_prob:.4f} (T:{p_thresh:.3f}, {p_flag})", table_cell),
            Paragraph(f"<b>{f_prob:.4f}</b>", table_cell),
            Paragraph(f"{f_thresh:.4f}", table_cell),
            Paragraph(badge_html, table_cell),
        ]
        table_rows.append(row)

    res_table = Table(table_rows, colWidths=[144, 94, 94, 60, 56, 92])
    res_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#132A32")),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(res_table)
    story.append(Spacer(1, 10))

    # Visual Representations Section (grouped tightly with waveform image to avoid orphan headings)
    rep_intro = [
        Paragraph("Signal Waveform &amp; Lead I Wavelet Representations", section_heading),
        Paragraph(
            "12-lead ECG strip and Lead I CWT feature maps generated by the exact frozen research preprocessing "
            "pipeline (per-lead StandardScaler followed by cmor2.0-1.0 wavelet transform across 128 scales from 0.5–40.0 Hz).",
            body_style,
        ),
        Spacer(1, 5),
    ]

    ecg_raw_attr = getattr(record, "ecg_raw_sample", None)
    waveform_block = list(rep_intro)
    if ecg_raw_attr:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np

            sig = np.asarray(json.loads(ecg_raw_attr) if isinstance(ecg_raw_attr, str) else ecg_raw_attr, dtype=float)
            if sig.ndim == 2 and sig.shape == (1000, 12) and np.isfinite(sig).all():
                fig_ecg, axes = plt.subplots(6, 2, figsize=(8.0, 3.2), sharex=True)
                lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
                for idx_lead, name in enumerate(lead_names):
                    r, c = idx_lead % 6, idx_lead // 6
                    ax = axes[r, c]
                    ax.plot(sig[:, idx_lead], linewidth=0.55, color="#132A32")
                    ax.set_ylabel(name, fontsize=6.5, rotation=0, labelpad=14)
                    ax.tick_params(labelsize=5)
                    ax.set_xlim(0, 1000)
                axes[-1, 0].set_xlabel("Samples (0–1000 @ 100 Hz = 10.0 s)", fontsize=6.5)
                axes[-1, 1].set_xlabel("Samples (0–1000 @ 100 Hz = 10.0 s)", fontsize=6.5)
                fig_ecg.suptitle("12-Lead ECG Signal (10.0 s @ 100 Hz, mV)", fontsize=8, fontweight="bold")
                fig_ecg.tight_layout()
                ecg_buf = io.BytesIO()
                fig_ecg.savefig(ecg_buf, format="png", dpi=100, bbox_inches="tight")
                plt.close(fig_ecg)
                ecg_buf.seek(0)
                waveform_block.append(Paragraph("<b>12-Lead ECG Waveform Strip</b>", body_bold))
                waveform_block.append(Spacer(1, 3))
                waveform_block.append(Image(ecg_buf, width=490, height=148))
                waveform_block.append(Spacer(1, 6))
            else:
                waveform_block.append(Paragraph("[12-Lead ECG Waveform Unavailable: stored array invalid]", body_style))
        except Exception:
            waveform_block.append(Paragraph("[12-Lead ECG Waveform Unavailable]", body_style))
    story.append(KeepTogether(waveform_block))

    scalo_b64 = getattr(record, "scalogram_image_b64", "")
    phaso_b64 = getattr(record, "phasogram_image_b64", "")

    scalo_img_flowable = None
    phaso_img_flowable = None

    if scalo_b64:
        try:
            scalo_bytes = base64.b64decode(scalo_b64)
            scalo_img_flowable = Image(io.BytesIO(scalo_bytes), width=155, height=155)
        except Exception:
            scalo_img_flowable = Paragraph("[Scalogram Image Unavailable]", body_style)

    if phaso_b64:
        try:
            phaso_bytes = base64.b64decode(phaso_b64)
            phaso_img_flowable = Image(io.BytesIO(phaso_bytes), width=155, height=155)
        except Exception:
            phaso_img_flowable = Paragraph("[Phasogram Image Unavailable]", body_style)

    if scalo_img_flowable or phaso_img_flowable:
        img_table = Table(
            [
                [
                    Paragraph("<b>Lead I Scalogram (0.0–10.0s · 0.5–40 Hz)</b>", body_bold),
                    Paragraph("<b>Lead I Phasogram (0.0–10.0s · 0.5–40 Hz)</b>", body_bold),
                ],
                [
                    scalo_img_flowable or Paragraph("[Scalogram Image Unavailable]", body_style),
                    phaso_img_flowable or Paragraph("[Phasogram Image Unavailable]", body_style),
                ],
            ],
            colWidths=[265, 265],
        )
        img_table.setStyle(
            TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(KeepTogether(img_table))

    story.append(Spacer(1, 8))

    # Explicit Scientific Limitations Section
    story.append(Paragraph("Known Limitations &amp; Interpretation Scope", section_heading))
    limitations_text = (
        "1. Experimental Validation Size: Phase 5 held-out patient-disjoint evaluation comprised 71 records; "
        "on that benchmark Phasogram Macro ROC-AUC (0.8063) exceeded 50:50 Fusion (0.7648) and Scalogram (0.7018).<br/>"
        "2. Probability Calibration: Sigmoid scores are uncalibrated neural-network outputs and must not be interpreted "
        "as post-test clinical disease probabilities.<br/>"
        "3. Fixed Protocol Assumption: Recordings must natively match 10.0 s at 100 Hz (mV, leads I–V6); non-conforming "
        "signals cannot be resampled or rescaled.<br/>"
        "4. Visual Scope: Displayed CWT heatmaps visualize Lead I (channel 0), while CNN branches ingest all 12 leads."
    )
    story.append(Paragraph(limitations_text, body_style))

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E0"), spaceAfter=5))
    story.append(
        Paragraph(
            f"Generated by SYNORA · Phase 5 Research System · Report UTC: "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            ParagraphStyle(
                "Footer",
                parent=styles["Normal"],
                fontSize=7.5,
                textColor=colors.HexColor("#4A5568"),
                alignment=1,
            ),
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer
