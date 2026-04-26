import cv2
import mediapipe as mp
import time
import json
from datetime import datetime

# ─────────────────────────────────────────
# FACE ABSENCE DETECTOR
# Part of: AI Interview Behavior Analyzer
# Detects: Candidate leaving camera frame
# ─────────────────────────────────────────

mp_face = mp.solutions.face_detection

# ── How many seconds away = suspicious ──
ABSENCE_ALERT_SECONDS = 3

# ── Session tracking ──
suspicion_log     = []
session_start     = time.time()
total_frames      = 0
absent_frames     = 0
absence_count     = 0
currently_absent  = False
absent_start_time = None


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


def save_log():
    log_data = {
        "session_duration_seconds" : round(time.time() - session_start),
        "total_absence_count"      : absence_count,
        "absent_frames"            : absent_frames,
        "total_frames"             : total_frames,
        "absence_percentage"       : round((absent_frames / total_frames * 100), 2) if total_frames > 0 else 0,
        "events"                   : suspicion_log
    }
    with open("face_absence_log.json", "w") as f:
        json.dump(log_data, f, indent=4)

    print("\n" + "="*50)
    print("SESSION SUMMARY")
    print("="*50)
    print(f"Duration           : {log_data['session_duration_seconds']} seconds")
    print(f"Absence count      : {absence_count} times")
    print(f"Absence percentage : {log_data['absence_percentage']}%")
    print(f"Log saved to       : face_absence_log.json")
    print("="*50)


# ─────────────────────────────────────────
# MAIN PROGRAM
# ─────────────────────────────────────────
print("="*50)
print("FACE ABSENCE DETECTOR STARTED")
print("="*50)
print("Monitoring candidate presence...")
print("Try moving out of frame to test it!")
print("Press Q to stop\n")

cap = cv2.VideoCapture(0)

with mp_face.FaceDetection(
    min_detection_confidence = 0.5
) as face_detector:

    while True:
        success, frame = cap.read()
        if not success:
            break

        total_frames += 1
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_detector.process(rgb)

        # ── Check if face is present ──
        face_present  = result.detections is not None and len(result.detections) > 0
        is_suspicious = False

        if face_present:
            # Draw green box around face
            for detection in result.detections:
                bboxC = detection.location_data.relative_bounding_box
                x1 = int(bboxC.xmin * w)
                y1 = int(bboxC.ymin * h)
                bw = int(bboxC.width * w)
                bh = int(bboxC.height * h)
                cv2.rectangle(frame,
                              (x1, y1),
                              (x1 + bw, y1 + bh),
                              (0, 255, 0), 2)

            # How long have they been present
            status       = "Face visible — normal"
            status_color = (0, 255, 0)

            # If they just came back — log the absence
            if currently_absent:
                currently_absent = False
                duration = round(time.time() - absent_start_time, 1)
                absence_count += 1
                log_event("Face absent", f"Duration: {duration}s")

        else:
            # Face not detected
            is_suspicious    = True
            absent_frames   += 1

            if not currently_absent:
                currently_absent  = True
                absent_start_time = time.time()

            # How long have they been absent
            absent_duration = time.time() - absent_start_time

            if absent_duration >= ABSENCE_ALERT_SECONDS:
                status       = f"FACE ABSENT — {absent_duration:.0f} seconds! 🚨"
                status_color = (0, 0, 255)
            else:
                status       = f"Face not visible — {absent_duration:.1f}s"
                status_color = (0, 165, 255)

        # ── Show status ──
        cv2.putText(frame, status, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

        # ── Show absence count ──
        cv2.putText(frame, f"Absence count : {absence_count}",
                    (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ── Show elapsed time ──
        elapsed = int(time.time() - session_start)
        cv2.putText(frame, f"Time : {elapsed//60:02d}:{elapsed%60:02d}",
                    (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ── Red border when face absent ──
        if is_suspicious:
            cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 4)

        cv2.imshow("Face Absence Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# Log final absence if still absent at end
if currently_absent:
    duration = round(time.time() - absent_start_time, 1)
    absence_count += 1
    log_event("Face absent at session end", f"Duration: {duration}s")

save_log()
