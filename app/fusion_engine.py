import json
import os
from datetime import datetime

# ─────────────────────────────────────────
# MULTIMODAL FUSION ENGINE
# Part of: AI Interview Behavior Analyzer
# Combines all 5 module logs into one
# final risk score + event timeline
# ─────────────────────────────────────────

# ── Weights for each module (must add to 100) ──
WEIGHTS = {
    "eye_tracking"  : 25,
    "head_pose"     : 20,
    "face_absence"  : 20,
    "screen_monitor": 20,
    "speech"        : 15,
}

# ── Risk level labels ──
def get_risk_label(score):
    if score >= 75: return "VERY HIGH"
    if score >= 50: return "HIGH"
    if score >= 25: return "MEDIUM"
    return "LOW"


def load_json(filename):
    """Load a log file if it exists"""
    if os.path.exists(filename):
        with open(filename, "r") as f:
            return json.load(f)
    return None


def score_eye_tracking(data):
    """
    Score based on:
    - How often eyes were off screen (suspicion_percentage)
    - Number of look-away events
    """
    if not data:
        return 0, []

    base_score = min(data.get("suspicion_percentage", 0), 100)

    # Bonus penalty for frequent look-aways
    count = data.get("total_look_away_count", 0)
    if count > 10: base_score = min(base_score + 15, 100)
    elif count > 5: base_score = min(base_score + 8, 100)

    events = data.get("events", [])
    return round(base_score), events


def score_head_pose(data):
    """
    Score based on:
    - How often head was turned (suspicion_percentage)
    - Number of turns
    """
    if not data:
        return 0, []

    base_score = min(data.get("suspicion_percentage", 0), 100)

    count = data.get("total_head_turn_count", 0)
    if count > 8:  base_score = min(base_score + 15, 100)
    elif count > 4: base_score = min(base_score + 8, 100)

    events = data.get("events", [])
    return round(base_score), events


def score_face_absence(data):
    """
    Score based on:
    - Percentage of time face was absent
    - Number of absence events
    """
    if not data:
        return 0, []

    base_score = min(data.get("absence_percentage", 0) * 2, 100)

    count = data.get("total_absence_count", 0)
    if count > 5: base_score = min(base_score + 20, 100)
    elif count > 2: base_score = min(base_score + 10, 100)

    events = data.get("events", [])
    return round(base_score), events


def score_screen_monitor(data):
    """
    Score based on:
    - Tab switch count
    - Copy-paste count
    - Suspicious apps found
    """
    if not data:
        return 0, []

    score = 0

    # Tab switches
    switches = data.get("tab_switch_count", 0)
    if switches > 10: score += 40
    elif switches > 5: score += 25
    elif switches > 2: score += 15
    elif switches > 0: score += 8

    # Copy-paste
    copies = data.get("copy_paste_count", 0)
    if copies > 5: score += 40
    elif copies > 2: score += 25
    elif copies > 0: score += 15

    # Suspicious apps
    apps = data.get("suspicious_apps_found", [])
    if apps:
        score += min(len(apps) * 10, 30)

    score = min(score, 100)
    events = data.get("events", [])
    return round(score), events


def score_speech(data):
    """
    Score based on:
    - Number of suspicious responses
    - Average response delay
    """
    if not data:
        return 0, []

    total  = data.get("total_responses", 1) or 1
    sus    = data.get("suspicious_responses", 0)
    delay  = data.get("average_response_delay", 0)

    # Suspicious response ratio
    ratio_score = (sus / total) * 60

    # Delay penalty
    delay_score = 0
    if delay > 10: delay_score = 30
    elif delay > 5: delay_score = 15

    score  = min(ratio_score + delay_score, 100)
    events = data.get("events", [])
    return round(score), events


def merge_timeline(all_events):
    """
    Merge events from all modules into one sorted timeline.
    """
    merged = []
    for event in all_events:
        if event:
            merged.extend(event)

    # Sort by timestamp (MM:SS format)
    def time_to_seconds(ts):
        try:
            parts = ts.split(":")
            return int(parts[0]) * 60 + int(parts[1])
        except:
            return 0

    merged.sort(key=lambda e: time_to_seconds(e.get("timestamp", "00:00")))
    return merged


# ─────────────────────────────────────────
# MAIN FUSION LOGIC
# ─────────────────────────────────────────
print("=" * 55)
print("  MULTIMODAL FUSION ENGINE")
print("  AI Interview Behavior Analyzer")
print("=" * 55)
print("\nLoading module logs...\n")

# ── Load all log files ──
eye_data     = load_json("eye_tracking_log.json")
head_data    = load_json("head_pose_log.json")
face_data    = load_json("face_absence_log.json")
screen_data  = load_json("screen_monitor_log.json")
speech_data  = load_json("speech_log.json")

# ── Score each module ──
eye_score,    eye_events    = score_eye_tracking(eye_data)
head_score,   head_events   = score_head_pose(head_data)
face_score,   face_events   = score_face_absence(face_data)
screen_score, screen_events = score_screen_monitor(screen_data)
speech_score, speech_events = score_speech(speech_data)

# ── Print individual module scores ──
print("─" * 55)
print(f"  {'Module':<20} {'Raw Score':>10}  {'Weight':>6}  {'Contribution':>12}")
print("─" * 55)

modules = [
    ("Eye tracking",   eye_score,    WEIGHTS["eye_tracking"]),
    ("Head pose",      head_score,   WEIGHTS["head_pose"]),
    ("Face absence",   face_score,   WEIGHTS["face_absence"]),
    ("Screen monitor", screen_score, WEIGHTS["screen_monitor"]),
    ("Speech",         speech_score, WEIGHTS["speech"]),
]

weighted_total = 0
for name, raw, weight in modules:
    contribution = raw * weight / 100
    weighted_total += contribution
    bar = "█" * int(raw / 10) + "░" * (10 - int(raw / 10))
    available = "✅" if raw > 0 or True else "⚠️ (no data)"
    print(f"  {name:<20} {bar}  {raw:>3}%  ×{weight:>2}%  = {contribution:>5.1f}")

final_score = round(weighted_total)
risk_label  = get_risk_label(final_score)

print("─" * 55)
print(f"\n  FINAL RISK SCORE : {final_score} / 100")
print(f"  RISK LEVEL       : {risk_label}")
print("─" * 55)

# ── Merge timeline ──
all_events = merge_timeline([
    eye_events, head_events,
    face_events, screen_events, speech_events
])

# ── Print timeline ──
if all_events:
    print(f"\n  SUSPICIOUS EVENT TIMELINE ({len(all_events)} events)")
    print("─" * 55)
    for event in all_events:
        ts   = event.get("timestamp", "??:??")
        etype = event.get("event_type", "Unknown")
        detail = event.get("details", "")
        print(f"  [{ts}]  {etype}")
        if detail:
            print(f"         → {detail}")
else:
    print("\n  No suspicious events recorded.")

# ── Save final report ──
report = {
    "generated_at"     : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "final_risk_score" : final_score,
    "risk_level"       : risk_label,
    "module_scores"    : {
        "eye_tracking"   : eye_score,
        "head_pose"      : head_score,
        "face_absence"   : face_score,
        "screen_monitor" : screen_score,
        "speech"         : speech_score,
    },
    "event_timeline"   : all_events,
    "total_events"     : len(all_events),
}

with open("final_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 55)
print(f"  Final report saved to: final_report.json")
print("=" * 55)


