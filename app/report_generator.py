import json
import os
import matplotlib
matplotlib.use('Agg')  # No display needed — saves to file
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, HRFlowable, Image
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime

# ─────────────────────────────────────────
# PDF REPORT GENERATOR
# Part of: AI Interview Behavior Analyzer
# Generates professional report from logs
# ─────────────────────────────────────────

OUTPUT_PDF = "interview_report.pdf"


def load_json(filename):
    if os.path.exists(filename):
        with open(filename, "r") as f:
            return json.load(f)
    return None


def get_risk_color(score):
    if score >= 75: return colors.HexColor("#C0392B")   # dark red
    if score >= 50: return colors.HexColor("#E67E22")   # orange
    if score >= 25: return colors.HexColor("#F1C40F")   # yellow
    return colors.HexColor("#27AE60")                    # green


def get_risk_label(score):
    if score >= 75: return "VERY HIGH RISK"
    if score >= 50: return "HIGH RISK"
    if score >= 25: return "MEDIUM RISK"
    return "LOW RISK"


# ─────────────────────────────────────────
# CHART 1: Module Score Bar Chart
# ─────────────────────────────────────────
def create_bar_chart(report_data):
    scores = report_data.get("module_scores", {})

    labels = [
        "Eye\nTracking", "Head\nPose",
        "Face\nAbsence", "Screen\nMonitor", "Speech"
    ]
    values = [
        scores.get("eye_tracking",   0),
        scores.get("head_pose",      0),
        scores.get("face_absence",   0),
        scores.get("screen_monitor", 0),
        scores.get("speech",         0),
    ]

    bar_colors = []
    for v in values:
        if v >= 75:   bar_colors.append("#C0392B")
        elif v >= 50: bar_colors.append("#E67E22")
        elif v >= 25: bar_colors.append("#F1C40F")
        else:         bar_colors.append("#27AE60")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(labels, values, color=bar_colors, edgecolor="white", linewidth=1.2)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{val}%",
                ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#2C3E50")

    ax.set_ylim(0, 110)
    ax.set_ylabel("Suspicion Score (%)", fontsize=10, color="#2C3E50")
    ax.set_title("Module-wise Suspicion Scores", fontsize=12,
                 fontweight="bold", color="#2C3E50", pad=12)
    ax.set_facecolor("#F8F9FA")
    fig.patch.set_facecolor("#F8F9FA")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#2C3E50")
    ax.axhline(y=50, color="#E74C3C", linestyle="--",
               alpha=0.5, linewidth=1, label="High Risk Threshold")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("chart_scores.png", dpi=150, bbox_inches="tight",
                facecolor="#F8F9FA")
    plt.close()
    print("  ✅ Bar chart created")


# ─────────────────────────────────────────
# CHART 2: Risk Gauge (big score display)
# ─────────────────────────────────────────
def create_gauge_chart(final_score):
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw=dict(aspect="equal"))

    # Background arc zones
    theta = 180  # half circle

    zone_colors  = ["#27AE60", "#F1C40F", "#E67E22", "#C0392B"]
    zone_labels  = ["LOW", "MED", "HIGH", "V.HIGH"]
    zone_ranges  = [(0, 25), (25, 50), (50, 75), (75, 100)]

    for (start, end), col in zip(zone_ranges, zone_colors):
        angle_start = 180 - (start / 100) * 180
        angle_end   = 180 - (end   / 100) * 180
        wedge = mpatches.Wedge(
            center=(0, 0),
            r=1.0,
            theta1=angle_end,
            theta2=angle_start,
            width=0.3,
            facecolor=col,
            alpha=0.85
        )
        ax.add_patch(wedge)

    # Needle
    needle_angle = 180 - (final_score / 100) * 180
    import math
    nx = 0.65 * math.cos(math.radians(needle_angle))
    ny = 0.65 * math.sin(math.radians(needle_angle))
    ax.annotate("",
                xy=(nx, ny),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>",
                                color="#2C3E50",
                                lw=2.5))

    # Center dot
    circle = plt.Circle((0, 0), 0.06, color="#2C3E50", zorder=5)
    ax.add_patch(circle)

    # Score text
    ax.text(0, -0.3, f"{final_score}",
            ha="center", va="center",
            fontsize=28, fontweight="bold",
            color="#C0392B")

    ax.text(0, -0.55, get_risk_label(final_score),
            ha="center", va="center",
            fontsize=9, fontweight="bold", color="#2C3E50")

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.7, 1.1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8F9FA")

    plt.tight_layout()
    plt.savefig("chart_gauge.png", dpi=150, bbox_inches="tight",
                facecolor="#F8F9FA")
    plt.close()
    print("  ✅ Gauge chart created")


# ─────────────────────────────────────────
# CHART 3: Event Timeline
# ─────────────────────────────────────────
def create_timeline_chart(events):
    if not events:
        return False

    # Convert timestamps to seconds
    def ts_to_sec(ts):
        try:
            parts = ts.split(":")
            return int(parts[0]) * 60 + int(parts[1])
        except:
            return 0

    times      = [ts_to_sec(e.get("timestamp", "0:0")) for e in events]
    categories = []
    cat_colors = []

    for e in events:
        etype = e.get("event_type", "").lower()
        if "eye" in etype or "look" in etype:
            categories.append("Eye")
            cat_colors.append("#3498DB")
        elif "head" in etype:
            categories.append("Head")
            cat_colors.append("#9B59B6")
        elif "face" in etype:
            categories.append("Face")
            cat_colors.append("#E74C3C")
        elif "window" in etype or "copy" in etype or "paste" in etype:
            categories.append("Screen")
            cat_colors.append("#E67E22")
        elif "speech" in etype or "response" in etype:
            categories.append("Speech")
            cat_colors.append("#1ABC9C")
        else:
            categories.append("Other")
            cat_colors.append("#95A5A6")

    fig, ax = plt.subplots(figsize=(7, 2.5))

    cat_to_y = {"Eye": 4, "Head": 3, "Face": 2, "Screen": 1, "Speech": 0}
    cat_to_col = {
        "Eye": "#3498DB", "Head": "#9B59B6", "Face": "#E74C3C",
        "Screen": "#E67E22", "Speech": "#1ABC9C", "Other": "#95A5A6"
    }

    for t, cat in zip(times, categories):
        y = cat_to_y.get(cat, 0)
        ax.scatter(t, y, color=cat_to_col.get(cat, "#95A5A6"),
                   s=60, zorder=3, alpha=0.85)

    ax.set_yticks(list(cat_to_y.values()))
    ax.set_yticklabels(list(cat_to_y.keys()), fontsize=9, color="#2C3E50")
    ax.set_xlabel("Time (seconds)", fontsize=9, color="#2C3E50")
    ax.set_title("Suspicious Event Timeline", fontsize=11,
                 fontweight="bold", color="#2C3E50", pad=8)
    ax.set_facecolor("#F8F9FA")
    fig.patch.set_facecolor("#F8F9FA")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("chart_timeline.png", dpi=150, bbox_inches="tight",
                facecolor="#F8F9FA")
    plt.close()
    print("  ✅ Timeline chart created")
    return True


# ─────────────────────────────────────────
# BUILD PDF
# ─────────────────────────────────────────
def build_pdf(report_data, eye_data, head_data,
              face_data, screen_data, speech_data):

    doc  = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize     = A4,
        rightMargin  = 2 * cm,
        leftMargin   = 2 * cm,
        topMargin    = 2 * cm,
        bottomMargin = 2 * cm
    )

    styles = getSampleStyleSheet()

    # ── Custom styles ──
    title_style = ParagraphStyle(
        "CustomTitle",
        parent    = styles["Title"],
        fontSize  = 20,
        textColor = colors.HexColor("#2C3E50"),
        spaceAfter= 6,
        alignment = TA_CENTER,
        fontName  = "Helvetica-Bold"
    )
    subtitle_style = ParagraphStyle(
        "SubTitle",
        parent    = styles["Normal"],
        fontSize  = 10,
        textColor = colors.HexColor("#7F8C8D"),
        alignment = TA_CENTER,
        spaceAfter= 4
    )
    section_style = ParagraphStyle(
        "Section",
        parent    = styles["Normal"],
        fontSize  = 13,
        textColor = colors.HexColor("#2C3E50"),
        fontName  = "Helvetica-Bold",
        spaceBefore=14,
        spaceAfter = 6
    )
    body_style = ParagraphStyle(
        "Body",
        parent    = styles["Normal"],
        fontSize  = 9,
        textColor = colors.HexColor("#2C3E50"),
        leading   = 14
    )
    flag_style = ParagraphStyle(
        "Flag",
        parent    = styles["Normal"],
        fontSize  = 8.5,
        textColor = colors.HexColor("#C0392B"),
        leading   = 13,
        leftIndent= 12
    )

    story = []

    final_score = report_data.get("final_risk_score", 0)
    risk_label  = report_data.get("risk_level", "UNKNOWN")
    gen_time    = report_data.get("generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    # ── HEADER ──
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("AI Interview Behavior Analysis Report", title_style))
    story.append(Paragraph(f"Generated: {gen_time}", subtitle_style))
    # Load candidate name from session metadata
    try:
        with open("session_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        candidate_name = meta.get("candidate_name", "Interview Session #1")
    except:
        candidate_name = "Interview Session #1"
    story.append(Paragraph(f"Candidate: {candidate_name}", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2,
                            color=colors.HexColor("#2C3E50"), spaceAfter=12))

    # ── RISK SCORE SUMMARY TABLE ──
    story.append(Paragraph("Overall Risk Assessment", section_style))

    risk_color   = get_risk_color(final_score)
    score_table  = Table(
        [[f"{final_score} / 100", risk_label]],
        colWidths=[8 * cm, 8 * cm]
    )
    score_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (0, 0), risk_color),
        ("BACKGROUND",   (1, 0), (1, 0), risk_color),
        ("TEXTCOLOR",    (0, 0), (-1, -1), colors.white),
        ("FONTNAME",     (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (0, 0), 28),
        ("FONTSIZE",     (1, 0), (1, 0), 16),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [risk_color]),
        ("ROUNDEDCORNERS", (0, 0), (-1, -1), [6]),
        ("TOPPADDING",   (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 14),
    ]))
    story.append(score_table)
    story.append(Spacer(1, 0.4 * cm))

    # ── GAUGE CHART ──
    if os.path.exists("chart_gauge.png"):
        story.append(Image("chart_gauge.png", width=9 * cm, height=5.5 * cm,
                           hAlign="CENTER"))

    # ── MODULE SCORES TABLE ──
    story.append(Paragraph("Module-wise Scores", section_style))

    mod_scores = report_data.get("module_scores", {})
    table_data = [
        ["Module", "Score", "Risk Level", "Weight"]
    ]
    module_info = [
        ("Eye Tracking",   mod_scores.get("eye_tracking",   0), "25%"),
        ("Head Pose",      mod_scores.get("head_pose",      0), "20%"),
        ("Face Absence",   mod_scores.get("face_absence",   0), "20%"),
        ("Screen Monitor", mod_scores.get("screen_monitor", 0), "20%"),
        ("Speech",         mod_scores.get("speech",         0), "15%"),
    ]
    for name, score, weight in module_info:
        table_data.append([name, f"{score}%", get_risk_label(score), weight])

    mod_table = Table(table_data, colWidths=[5 * cm, 2.5 * cm, 5 * cm, 2.5 * cm])
    mod_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), colors.HexColor("#2C3E50")),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 9),
        ("ALIGN",        (1, 0), (-1, -1), "CENTER"),
        ("ALIGN",        (0, 0), (0, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
            [colors.HexColor("#F8F9FA"), colors.white]),
        ("GRID",         (0, 0), (-1, -1), 0.5, colors.HexColor("#DEE2E6")),
        ("TOPPADDING",   (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 7),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
    ]))
    story.append(mod_table)
    story.append(Spacer(1, 0.4 * cm))

    # ── BAR CHART ──
    if os.path.exists("chart_scores.png"):
        story.append(Image("chart_scores.png", width=15 * cm, height=7 * cm,
                           hAlign="CENTER"))

    # ── TIMELINE CHART ──
    story.append(Paragraph("Suspicious Event Timeline", section_style))
    if os.path.exists("chart_timeline.png"):
        story.append(Image("chart_timeline.png", width=15 * cm, height=5 * cm,
                           hAlign="CENTER"))
    else:
        story.append(Paragraph("No suspicious events recorded.", body_style))

    # ── EVENT LOG TABLE ──
    events = report_data.get("event_timeline", [])
    if events:
        story.append(Paragraph(f"Detailed Event Log  ({len(events)} events)", section_style))

        event_table_data = [["Time", "Event Type", "Details"]]
        for e in events[:30]:   # show max 30 in PDF
            event_table_data.append([
                e.get("timestamp", ""),
                e.get("event_type", ""),
                e.get("details", "")[:60].encode("ascii", "replace").decode()
            ])

        ev_table = Table(event_table_data, colWidths=[2 * cm, 5 * cm, 9 * cm])
        ev_table.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#2C3E50")),
            ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("ALIGN",         (0, 0), (0, -1), "CENTER"),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1),
                [colors.HexColor("#FFF5F5"), colors.white]),
            ("GRID",          (0, 0), (-1, -1), 0.3, colors.HexColor("#DEE2E6")),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ]))
        story.append(ev_table)

    # ── KEY FINDINGS ──
    story.append(Paragraph("Key Findings & Observations", section_style))

    findings = []

    if eye_data:
        count = eye_data.get("total_look_away_count", 0)
        pct   = eye_data.get("suspicion_percentage", 0)
        findings.append(f"• Eye tracking: Candidate looked away from screen "
                        f"{count} times ({pct}% of session).")

    if head_data:
        count = head_data.get("total_head_turn_count", 0)
        pct   = head_data.get("suspicion_percentage", 0)
        findings.append(f"• Head pose: Head was turned suspiciously "
                        f"{count} times ({pct}% of session).")

    if face_data:
        count = face_data.get("total_absence_count", 0)
        pct   = face_data.get("absence_percentage", 0)
        findings.append(f"• Face absence: Candidate left the camera "
                        f"{count} times ({pct}% of session).")

    if screen_data:
        sw = screen_data.get("tab_switch_count", 0)
        cp = screen_data.get("copy_paste_count", 0)
        sa = screen_data.get("suspicious_apps_found", [])
        findings.append(f"• Screen activity: {sw} tab switch(es), "
                        f"{cp} copy-paste event(s). "
                        f"Suspicious apps: {sa if sa else 'None'}.")

        # ── Show each screen event individually ──
        screen_events = screen_data.get("events", [])
        if screen_events:
            findings.append("  Screen events detected:")
            for e in screen_events:
                ts     = e.get("timestamp", "??:??")
                etype  = e.get("event_type", "")
                detail = e.get("details", "")
                findings.append(f"    [{ts}]  {etype} — {detail}")

    if speech_data:
        total = speech_data.get("total_responses", 0)
        sus   = speech_data.get("suspicious_responses", 0)
        delay = speech_data.get("average_response_delay", 0)
        findings.append(f"• Speech: {sus}/{total} responses flagged as suspicious. "
                        f"Average response delay: {delay:.1f}s.")

    if not findings:
        findings.append("• No module data available.")

    for f in findings:
        story.append(Paragraph(f, body_style))
        story.append(Spacer(1, 0.15 * cm))

    # ── FOOTER ──
    story.append(Spacer(1, 0.5 * cm))
    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#BDC3C7")))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        "This report was generated automatically by the AI Interview Behavior Analyzer. "
        "All findings are based on behavioral pattern analysis and should be reviewed "
        "by a qualified assessor before any decisions are made.",
        ParagraphStyle("Footer", parent=styles["Normal"],
                       fontSize=7.5, textColor=colors.HexColor("#7F8C8D"),
                       alignment=TA_CENTER)
    ))

    doc.build(story)
    print(f"  ✅ PDF saved to: {OUTPUT_PDF}")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
print("=" * 55)
print("  REPORT GENERATOR")
print("=" * 55)
print("\nLoading all log files...")

report_data  = load_json("final_report.json")
eye_data     = load_json("eye_tracking_log.json")
head_data    = load_json("head_pose_log.json")
face_data    = load_json("face_absence_log.json")
screen_data  = load_json("screen_monitor_log.json")
speech_data  = load_json("speech_log.json")

if not report_data:
    print("❌ final_report.json not found!")
    print("   Run fusion_engine.py first.")
    exit()

print("✅ All logs loaded\n")
print("Generating charts...")

create_bar_chart(report_data)
create_gauge_chart(report_data.get("final_risk_score", 0))
create_timeline_chart(report_data.get("event_timeline", []))

print("\nBuilding PDF...")
build_pdf(report_data, eye_data, head_data,
          face_data, screen_data, speech_data)

print("\n" + "=" * 55)
print(f"  ✅ Report complete: {OUTPUT_PDF}")
print("  Open this file to see your full report!")
print("=" * 55)
