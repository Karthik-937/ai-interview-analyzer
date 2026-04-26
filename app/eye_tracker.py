import cv2
import mediapipe as mp
import time
import json
from datetime import datetime

# ─────────────────────────────────────────
# EYE MOVEMENT DETECTOR
# Part of: AI Interview Behavior Analyzer
# What it does: Detects when candidate
# looks away from screen and logs it
# ─────────────────────────────────────────

# MediaPipe setup
mp_mesh = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

# ── Iris landmark numbers in MediaPipe ──
# These are the center points of each iris
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# ── Eye corner landmarks ──
# Used to calculate eye boundaries
LEFT_EYE_CORNERS  = [33, 133]   # left corner, right corner of left eye
RIGHT_EYE_CORNERS = [362, 263]  # left corner, right corner of right eye

# ─────────────────────────────────────────
# SUSPICION LOG
# Every suspicious event gets saved here
# ─────────────────────────────────────────
suspicion_log = []
session_start = time.time()

# Counters
look_away_count   = 0
total_frames      = 0
look_away_frames  = 0
currently_away    = False
away_start_time   = None

# How far iris must move to count as "looking away"
# 0.35 means iris moved past 35% toward edge of eye
LOOK_AWAY_THRESHOLD = 0.35


def get_iris_position(landmarks, iris_points, eye_corners, w, h):
    """
    Calculate where the iris is within the eye.
    Returns a value between 0.0 and 1.0
    0.5 = looking straight ahead (center)
    0.0 = looking far left
    1.0 = looking far right
    """
    # Get iris center (average of 4 iris points)
    iris_x = sum(landmarks[p].x for p in iris_points) / 4
    iris_y = sum(landmarks[p].y for p in iris_points) / 4

    # Get eye corners
    left_corner_x  = landmarks[eye_corners[0]].x
    right_corner_x = landmarks[eye_corners[1]].x

    # Calculate how far iris is from center (0.0 to 1.0)
    eye_width = right_corner_x - left_corner_x
    if eye_width == 0:
        return 0.5

    iris_ratio = (iris_x - left_corner_x) / eye_width
    return iris_ratio


def log_event(event_type, details):
    """Save a suspicious event to the log"""
    elapsed = time.time() - session_start
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    timestamp = f"{minutes:02d}:{seconds:02d}"

    event = {
        "timestamp"  : timestamp,
        "event_type" : event_type,
        "details"    : details,
        "real_time"  : datetime.now().strftime("%H:%M:%S")
    }
    suspicion_log.append(event)
    print(f"  [{timestamp}] ⚠️  {event_type} — {details}")


def save_log():
    """Save the full log to a JSON file"""
    log_data = {
        "session_duration_seconds" : round(time.time() - session_start),
        "total_look_away_count"    : look_away_count,
        "look_away_frames"         : look_away_frames,
        "total_frames"             : total_frames,
        "suspicion_percentage"     : round((look_away_frames / total_frames * 100), 2) if total_frames > 0 else 0,
        "events"                   : suspicion_log
    }

    with open("eye_tracking_log.json", "w") as f:
        json.dump(log_data, f, indent=4)

    print("\n" + "="*50)
    print("SESSION SUMMARY")
    print("="*50)
    print(f"Total duration     : {log_data['session_duration_seconds']} seconds")
    print(f"Look away count    : {look_away_count} times")
    print(f"Suspicion level    : {log_data['suspicion_percentage']}%")
    print(f"Log saved to       : eye_tracking_log.json")
    print("="*50)


# ─────────────────────────────────────────
# MAIN PROGRAM
# ─────────────────────────────────────────
print("="*50)
print("EYE MOVEMENT DETECTOR STARTED")
print("="*50)
print("Monitoring candidate eye movements...")
print("Press Q to stop and see the report\n")

cap = cv2.VideoCapture(0)

with mp_mesh.FaceMesh(
    max_num_faces      = 1,
    refine_landmarks   = True,
    min_detection_confidence = 0.5,
    min_tracking_confidence  = 0.5
) as face_mesh:

    while True:
        success, frame = cap.read()
        if not success:
            break

        total_frames += 1
        h, w = frame.shape[:2]

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        # Default status
        status       = "Monitoring..."
        status_color = (0, 255, 0)   # green
        is_away      = False

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            # ── Calculate iris positions ──
            left_ratio  = get_iris_position(landmarks, LEFT_IRIS,  LEFT_EYE_CORNERS,  w, h)
            right_ratio = get_iris_position(landmarks, RIGHT_IRIS, RIGHT_EYE_CORNERS, w, h)
            avg_ratio   = (left_ratio + right_ratio) / 2

            # ── Draw iris dots ──
            for idx in LEFT_IRIS + RIGHT_IRIS:
                lm = landmarks[idx]
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 255), -1)

            # ── Detect looking away ──
            if avg_ratio < LOOK_AWAY_THRESHOLD:
                is_away = True
                status  = "LOOKING LEFT — possible screen reading!"
                status_color = (0, 0, 255)   # red

            elif avg_ratio > (1 - LOOK_AWAY_THRESHOLD):
                is_away = True
                status  = "LOOKING RIGHT — possible screen reading!"
                status_color = (0, 0, 255)   # red

            else:
                status       = "Looking at screen — normal"
                status_color = (0, 255, 0)   # green

            # ── Show iris ratio on screen ──
            cv2.putText(frame, f"Eye ratio: {avg_ratio:.2f}", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        else:
            # No face detected
            is_away      = True
            status       = "FACE NOT VISIBLE — candidate left screen!"
            status_color = (0, 0, 255)   # red

        # ── Track look-away events ──
        if is_away:
            look_away_frames += 1

            if not currently_away:
                # Just started looking away
                currently_away = True
                away_start_time = time.time()

        else:
            if currently_away:
                # Just came back — log the event
                currently_away = False
                duration = round(time.time() - away_start_time, 1)
                look_away_count += 1
                log_event("Eye off screen", f"Duration: {duration} seconds")

        # ── Show status on screen ──
        cv2.putText(frame, status, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # ── Show look away count ──
        cv2.putText(frame, f"Look-away count: {look_away_count}", (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ── Show elapsed time ──
        elapsed = int(time.time() - session_start)
        cv2.putText(frame, f"Time: {elapsed//60:02d}:{elapsed%60:02d}", (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ── Red border when suspicious ──
        if is_away:
            cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 4)

        cv2.imshow("Eye Movement Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()

# Log final ongoing event if still looking away
if currently_away:
    duration = round(time.time() - away_start_time, 1)
    look_away_count += 1
    log_event("Eye off screen", f"Duration: {duration} seconds")

# Save the log
save_log()