import cv2
import mediapipe as mp
import numpy as np
import time
import json
from datetime import datetime

# ─────────────────────────────────────────
# HEAD POSE DETECTOR
# Part of: AI Interview Behavior Analyzer
# Detects: Head turning left/right
# Calibrated for Karthik's camera
# ─────────────────────────────────────────

mp_mesh = mp.solutions.face_mesh

# ── Key facial landmarks for head pose ──
NOSE_TIP        = 1
CHIN            = 152
LEFT_EYE_LEFT   = 33
RIGHT_EYE_RIGHT = 263
LEFT_MOUTH      = 61
RIGHT_MOUTH     = 291

# ── Thresholds calibrated for your camera ──
YAW_CENTER    = -4.0   # your natural straight position
YAW_THRESHOLD = 25     # how far from center = suspicious
PITCH_ENABLED = False  # pitch is unreliable on your camera

# ── Session tracking ──
suspicion_log    = []
session_start    = time.time()
total_frames     = 0
suspicious_frames = 0
turn_count       = 0
currently_turned = False
turn_start_time  = None


def log_event(event_type, details):
    elapsed   = time.time() - session_start
    minutes   = int(elapsed // 60)
    seconds   = int(elapsed % 60)
    timestamp = f"{minutes:02d}:{seconds:02d}"
    event = {
        "timestamp"  : timestamp,
        "event_type" : event_type,
        "details"    : details,
        "real_time"  : datetime.now().strftime("%H:%M:%S")
    }
    suspicion_log.append(event)
    print(f"  [{timestamp}] ⚠️  {event_type} — {details}")


def get_head_pose(landmarks, w, h):
    """
    Calculate head rotation angles using 6 face points.
    Returns yaw (left/right) and pitch (up/down) in degrees.
    """
    image_points = np.array([
        [landmarks[NOSE_TIP].x        * w, landmarks[NOSE_TIP].y        * h],
        [landmarks[CHIN].x            * w, landmarks[CHIN].y            * h],
        [landmarks[LEFT_EYE_LEFT].x   * w, landmarks[LEFT_EYE_LEFT].y   * h],
        [landmarks[RIGHT_EYE_RIGHT].x * w, landmarks[RIGHT_EYE_RIGHT].y * h],
        [landmarks[LEFT_MOUTH].x      * w, landmarks[LEFT_MOUTH].y      * h],
        [landmarks[RIGHT_MOUTH].x     * w, landmarks[RIGHT_MOUTH].y     * h],
    ], dtype="double")

    model_points = np.array([
        [0.0,    0.0,    0.0   ],
        [0.0,   -330.0, -65.0 ],
        [-225.0, 170.0, -135.0],
        [225.0,  170.0, -135.0],
        [-150.0,-150.0, -125.0],
        [150.0, -150.0, -125.0],
    ])

    focal_length  = w
    center        = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0,            center[0]],
        [0,            focal_length, center[1]],
        [0,            0,            1        ]
    ], dtype="double")

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vec, translation_vec = cv2.solvePnP(
        model_points, image_points,
        camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)

    yaw   = angles[1]
    pitch = angles[0]
    return yaw, pitch


def save_log():
    log_data = {
        "session_duration_seconds" : round(time.time() - session_start),
        "total_head_turn_count"    : turn_count,
        "suspicious_frames"        : suspicious_frames,
        "total_frames"             : total_frames,
        "suspicion_percentage"     : round((suspicious_frames / total_frames * 100), 2) if total_frames > 0 else 0,
        "events"                   : suspicion_log
    }
    with open("head_pose_log.json", "w") as f:
        json.dump(log_data, f, indent=4)

    print("\n" + "="*50)
    print("SESSION SUMMARY")
    print("="*50)
    print(f"Duration           : {log_data['session_duration_seconds']} seconds")
    print(f"Head turn count    : {turn_count} times")
    print(f"Suspicion level    : {log_data['suspicion_percentage']}%")
    print(f"Log saved to       : head_pose_log.json")
    print("="*50)


# ─────────────────────────────────────────
# MAIN PROGRAM
# ─────────────────────────────────────────
print("="*50)
print("HEAD POSE DETECTOR STARTED")
print("="*50)
print("Monitoring head movements...")
print("Try turning your head left and right!")
print("Press Q to stop\n")

cap = cv2.VideoCapture(0)

with mp_mesh.FaceMesh(
    max_num_faces            = 1,
    refine_landmarks         = True,
    min_detection_confidence = 0.5,
    min_tracking_confidence  = 0.5
) as face_mesh:

    while True:
        success, frame = cap.read()
        if not success:
            break

        total_frames += 1
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        status        = "Head straight — normal"
        status_color  = (0, 255, 0)
        is_suspicious = False
        direction     = "Center"

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            yaw, pitch = get_head_pose(landmarks, w, h)

            # ── Use yaw relative to YOUR center position ──
            relative_yaw = yaw - YAW_CENTER

            if relative_yaw < -YAW_THRESHOLD:
                direction     = "Turned LEFT"
                is_suspicious = True
                status        = f"HEAD TURNED LEFT ({abs(relative_yaw):.0f} deg) — suspicious!"
                status_color  = (0, 0, 255)

            elif relative_yaw > YAW_THRESHOLD:
                direction     = "Turned RIGHT"
                is_suspicious = True
                status        = f"HEAD TURNED RIGHT ({relative_yaw:.0f} deg) — suspicious!"
                status_color  = (0, 0, 255)

            else:
                direction     = "Center"
                is_suspicious = False
                status        = "Head straight — normal"
                status_color  = (0, 255, 0)

            # ── Draw nose direction arrow ──
            nose_x  = int(landmarks[NOSE_TIP].x * w)
            nose_y  = int(landmarks[NOSE_TIP].y * h)
            arrow_x = int(nose_x + relative_yaw * 2)
            arrow_y = nose_y
            cv2.arrowedLine(frame,
                            (nose_x, nose_y),
                            (arrow_x, arrow_y),
                            (0, 255, 255), 2)

            # ── Show angles on screen ──
            cv2.putText(frame, f"Yaw (L/R)  : {yaw:.1f} deg",
                        (30, 80),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"Relative   : {relative_yaw:.1f} deg",
                        (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"Direction  : {direction}",
                        (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        else:
            is_suspicious = True
            status        = "FACE NOT VISIBLE!"
            status_color  = (0, 0, 255)

        # ── Track suspicious events ──
        if is_suspicious:
            suspicious_frames += 1
            if not currently_turned:
                currently_turned = True
                turn_start_time  = time.time()
        else:
            if currently_turned:
                currently_turned = False
                duration = round(time.time() - turn_start_time, 1)
                turn_count += 1
                log_event("Head turned", f"Duration: {duration}s | Direction: {direction}")

        # ── Show status ──
        cv2.putText(frame, status, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

        # ── Show turn count ──
        cv2.putText(frame, f"Turn count : {turn_count}",
                    (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ── Show elapsed time ──
        elapsed = int(time.time() - session_start)
        cv2.putText(frame, f"Time: {elapsed//60:02d}:{elapsed%60:02d}",
                    (30, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ── Red border when suspicious ──
        if is_suspicious:
            cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 4)

        cv2.imshow("Head Pose Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# Log final event if still turned at the end
if currently_turned:
    duration = round(time.time() - turn_start_time, 1)
    turn_count += 1
    log_event("Head turned", f"Duration: {duration}s | Direction: {direction}")

save_log()
