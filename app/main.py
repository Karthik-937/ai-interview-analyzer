import threading
import time
import os
import sys
import json
import cv2
import mediapipe as mp
import numpy as np
import win32gui
import win32process
import win32api
import psutil
import speech_recognition as sr
from datetime import datetime

# ─────────────────────────────────────────
# AI INTERVIEW BEHAVIOR ANALYZER
# Main Controller — All fixes applied
# ─────────────────────────────────────────

print("=" * 60)
print("   AI INTERVIEW BEHAVIOR ANALYZER")
print("   Final Year Project — Karthik S")
print("=" * 60)

# ── Check all module files exist ──
required_files = [
    "eye_tracker.py", "head_pose.py", "face_absence.py",
    "screen_monitor.py", "speech_analyzer.py",
    "fusion_engine.py", "report_generator.py",
]

print("\nChecking modules...")
all_found = True
for f in required_files:
    if os.path.exists(f):
        print(f"  ✅ {f}")
    else:
        print(f"  ❌ {f} — NOT FOUND")
        all_found = False

if not all_found:
    print("\n❌ Some modules are missing.")
    sys.exit(1)

print("\nAll modules found!\n")

# ── Candidate name input ──
candidate_name = input("  Enter candidate name (or press Enter to skip): ").strip()
if not candidate_name:
    candidate_name = "Interview Session #1"
print(f"  Candidate: {candidate_name}\n")

# ─────────────────────────────────────────
# SHARED SESSION STATE
# ─────────────────────────────────────────
session = {
    "start_time"             : time.time(),
    "running"                : True,
    "candidate_name"         : candidate_name,

    # Eye tracking
    "eye_look_away_count"    : 0,
    "eye_away_frames"        : 0,
    "eye_total_frames"       : 0,

    # Head pose
    "head_turn_count"        : 0,
    "head_suspicious_frames" : 0,
    "head_total_frames"      : 0,

    # Face absence
    "face_absence_count"     : 0,
    "face_absent_frames"     : 0,
    "face_total_frames"      : 0,

    # Screen monitor
    "tab_switch_count"       : 0,
    "copy_paste_count"       : 0,
    "suspicious_apps"        : [],
    "current_window"         : "",

    # Speech
    "total_responses"        : 0,
    "suspicious_responses"   : 0,
    "response_times"         : [],
    "transcripts"            : [],

    # Combined events
    "all_events"             : [],
}

lock = threading.Lock()


def log_event(event_type, details):
    with lock:
        elapsed   = time.time() - session["start_time"]
        minutes   = int(elapsed // 60)
        seconds   = int(elapsed % 60)
        timestamp = f"{minutes:02d}:{seconds:02d}"
        event = {
            "timestamp"  : timestamp,
            "event_type" : event_type,
            "details"    : details,
            "real_time"  : datetime.now().strftime("%H:%M:%S")
        }
        session["all_events"].append(event)
        print(f"  ⚠️  [{timestamp}] {event_type} — {details}")


# ─────────────────────────────────────────
# MODULE 1 + 2 + 3: VIDEO ANALYSIS THREAD
# ─────────────────────────────────────────
mp_mesh = mp.solutions.face_mesh

LEFT_IRIS         = [474, 475, 476, 477]
RIGHT_IRIS        = [469, 470, 471, 472]
LEFT_EYE_CORNERS  = [33, 133]
RIGHT_EYE_CORNERS = [362, 263]
NOSE_TIP          = 1
CHIN              = 152
LEFT_EYE_LEFT     = 33
RIGHT_EYE_RIGHT   = 263
LEFT_MOUTH        = 61
RIGHT_MOUTH       = 291

LOOK_AWAY_THRESHOLD = 0.35
YAW_CENTER          = -4.0
YAW_THRESHOLD       = 25
ABSENCE_SECONDS     = 3

eye_currently_away    = False
eye_away_start        = None
head_currently_turned = False
head_turn_start       = None
face_currently_absent = False
face_absent_start     = None


def get_iris_ratio(landmarks, iris_pts, eye_corners):
    iris_x = sum(landmarks[p].x for p in iris_pts) / 4
    lc_x   = landmarks[eye_corners[0]].x
    rc_x   = landmarks[eye_corners[1]].x
    width  = rc_x - lc_x
    if width == 0:
        return 0.5
    return (iris_x - lc_x) / width


def get_yaw(landmarks, w, h):
    image_pts = np.array([
        [landmarks[NOSE_TIP].x        * w, landmarks[NOSE_TIP].y        * h],
        [landmarks[CHIN].x            * w, landmarks[CHIN].y            * h],
        [landmarks[LEFT_EYE_LEFT].x   * w, landmarks[LEFT_EYE_LEFT].y   * h],
        [landmarks[RIGHT_EYE_RIGHT].x * w, landmarks[RIGHT_EYE_RIGHT].y * h],
        [landmarks[LEFT_MOUTH].x      * w, landmarks[LEFT_MOUTH].y      * h],
        [landmarks[RIGHT_MOUTH].x     * w, landmarks[RIGHT_MOUTH].y     * h],
    ], dtype="double")
    model_pts = np.array([
        [0.0,    0.0,    0.0   ],
        [0.0,   -330.0, -65.0 ],
        [-225.0, 170.0, -135.0],
        [225.0,  170.0, -135.0],
        [-150.0,-150.0, -125.0],
        [150.0, -150.0, -125.0],
    ])
    fl  = w
    cam = np.array([[fl,0,w/2],[0,fl,h/2],[0,0,1]], dtype="double")
    dc  = np.zeros((4,1))
    _, rvec, _ = cv2.solvePnP(model_pts, image_pts, cam, dc,
                               flags=cv2.SOLVEPNP_ITERATIVE)
    rmat, _    = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return angles[1]


def video_thread():
    global eye_currently_away, eye_away_start
    global head_currently_turned, head_turn_start
    global face_currently_absent, face_absent_start

    cap = cv2.VideoCapture(0)

    with mp_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while session["running"]:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res  = face_mesh.process(rgb)

            with lock:
                session["eye_total_frames"]  += 1
                session["head_total_frames"] += 1
                session["face_total_frames"] += 1

            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark

                # ── Face came back ──
                if face_currently_absent:
                    face_currently_absent = False
                    dur = round(time.time() - face_absent_start, 1)
                    if dur >= 1.0:
                        with lock:
                            session["face_absence_count"] += 1
                        log_event("Face absent",
                                  f"Candidate left camera for {dur}s")

                # ── EYE TRACKING ──
                left_r  = get_iris_ratio(lm, LEFT_IRIS,  LEFT_EYE_CORNERS)
                right_r = get_iris_ratio(lm, RIGHT_IRIS, RIGHT_EYE_CORNERS)
                avg_r   = (left_r + right_r) / 2
                eye_away = (avg_r < LOOK_AWAY_THRESHOLD or
                            avg_r > (1 - LOOK_AWAY_THRESHOLD))

                if eye_away:
                    with lock:
                        session["eye_away_frames"] += 1
                    if not eye_currently_away:
                        eye_currently_away = True
                        eye_away_start     = time.time()
                else:
                    if eye_currently_away:
                        eye_currently_away = False
                        dur = round(time.time() - eye_away_start, 1)
                        if dur >= 0.5:
                            with lock:
                                session["eye_look_away_count"] += 1
                            log_event("Eye off screen", f"Duration: {dur}s")

                # ── HEAD POSE ──
                yaw      = get_yaw(lm, w, h)
                rel_yaw  = yaw - YAW_CENTER
                head_sus = abs(rel_yaw) > YAW_THRESHOLD

                if head_sus:
                    with lock:
                        session["head_suspicious_frames"] += 1
                    if not head_currently_turned:
                        head_currently_turned = True
                        head_turn_start       = time.time()
                else:
                    if head_currently_turned:
                        head_currently_turned = False
                        dur = round(time.time() - head_turn_start, 1)
                        if dur >= 0.5:
                            with lock:
                                session["head_turn_count"] += 1
                            direction = "LEFT" if rel_yaw < 0 else "RIGHT"
                            log_event("Head turned",
                                      f"{direction} for {dur}s")

                # ── DISPLAY ──
                eye_color  = (0, 0, 255) if eye_away  else (0, 255, 0)
                head_color = (0, 0, 255) if head_sus  else (0, 255, 0)
                eye_text   = "Eyes: AWAY"    if eye_away  else "Eyes: OK"
                head_text  = f"Head: TURNED ({rel_yaw:.0f}d)" if head_sus else "Head: OK"

                cv2.putText(frame, eye_text,  (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, eye_color, 2)
                cv2.putText(frame, head_text, (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, head_color, 2)

                for idx in LEFT_IRIS + RIGHT_IRIS:
                    pt = lm[idx]
                    cv2.circle(frame,
                               (int(pt.x * w), int(pt.y * h)),
                               3, (0, 255, 255), -1)

            else:
                # ── FACE ABSENT ──
                with lock:
                    session["face_absent_frames"] += 1
                if not face_currently_absent:
                    face_currently_absent = True
                    face_absent_start     = time.time()
                else:
                    absent_dur = time.time() - face_absent_start
                    if absent_dur >= ABSENCE_SECONDS:
                        cv2.putText(frame,
                                    f"FACE ABSENT — {absent_dur:.0f}s!",
                                    (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, (0, 0, 255), 2)
                        cv2.rectangle(frame, (0,0), (w-1,h-1),
                                      (0,0,255), 4)

            # ── Stats overlay ──
            with lock:
                ec      = session["eye_look_away_count"]
                hc      = session["head_turn_count"]
                fc      = session["face_absence_count"]
                elapsed = int(time.time() - session["start_time"])

            cv2.putText(frame, f"Eye aways : {ec}",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255,255,255), 1)
            cv2.putText(frame, f"Head turns: {hc}",
                        (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255,255,255), 1)
            cv2.putText(frame, f"Absences  : {fc}",
                        (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255,255,255), 1)
            cv2.putText(frame,
                        f"Time: {elapsed//60:02d}:{elapsed%60:02d}",
                        (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (200,200,200), 1)
            cv2.putText(frame, f"Candidate : {candidate_name}",
                        (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200,200,200), 1)

            cv2.imshow("AI Interview Analyzer — Press Q to stop", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                session["running"] = False
                break

    cap.release()
    cv2.destroyAllWindows()
    print("  Video module stopped")


# ─────────────────────────────────────────
# MODULE 4: SCREEN MONITOR THREAD
# ─────────────────────────────────────────
SUSPICIOUS_APPS = [
    "chatgpt", "claude", "gemini", "copilot",
    "notepad", "winword", "docs", "pastebin",
    "stackoverflow", "leetcode", "chegg",
]
IGNORE_TITLES = [
    "task switching", "action center",
    "notification", "volume mixer",
    "cortana", "search", "start",
]
MIN_WINDOW_STAY  = 1.5
VK_CTRL          = 0x11
VK_C             = 0x43
VK_V             = 0x56
last_copy_time   = 0
last_paste_time  = 0
DEBOUNCE         = 1.5
screen_curr_win  = ""
screen_win_time  = time.time()


def get_active_window():
    try:
        hwnd   = win32gui.GetForegroundWindow()
        title  = win32gui.GetWindowText(hwnd).strip()
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        proc   = psutil.Process(pid).name().lower()
        return title, proc
    except:
        return "", ""


def should_ignore(title, proc):
    if not title or len(title) < 3:
        return True
    tl = title.lower()
    return any(ig in tl for ig in IGNORE_TITLES)


def screen_thread():
    global last_copy_time, last_paste_time
    global screen_curr_win, screen_win_time

    screen_curr_win, _ = get_active_window()
    screen_win_time    = time.time()

    while session["running"]:
        time.sleep(0.3)

        # ── Copy/Paste detection ──
        ctrl = win32api.GetAsyncKeyState(VK_CTRL) & 0x8000 != 0
        now  = time.time()

        if ctrl:
            if win32api.GetAsyncKeyState(VK_C) & 0x8000 != 0:
                if now - last_copy_time > DEBOUNCE:
                    last_copy_time = now
                    with lock:
                        session["copy_paste_count"] += 1
                    win, _ = get_active_window()
                    log_event("Copy detected",
                              f"Ctrl+C in '{win}'")

            if win32api.GetAsyncKeyState(VK_V) & 0x8000 != 0:
                if now - last_paste_time > DEBOUNCE:
                    last_paste_time = now
                    with lock:
                        session["copy_paste_count"] += 1
                    win, _ = get_active_window()
                    log_event("Paste detected",
                              f"Ctrl+V in '{win}'")

        # ── Window switch detection ──
        new_title, new_proc = get_active_window()

        if should_ignore(new_title, new_proc):
            continue

        if new_title != screen_curr_win:
            stayed = time.time() - screen_win_time
            if stayed >= MIN_WINDOW_STAY:
                prev            = screen_curr_win
                screen_curr_win = new_title
                screen_win_time = time.time()
                with lock:
                    session["tab_switch_count"] += 1
                    session["current_window"]    = new_title

                is_sus = any(
                    a in new_title.lower() or a in new_proc
                    for a in SUSPICIOUS_APPS
                )
                if is_sus:
                    log_event("SUSPICIOUS window",
                              f"'{prev}' -> '{new_title}'")
                else:
                    log_event("Window switched",
                              f"'{prev}' -> '{new_title}'")
            else:
                screen_curr_win = new_title
                screen_win_time = time.time()

    print("  Screen monitor stopped")


# ─────────────────────────────────────────
# MODULE 5: SPEECH ANALYSIS THREAD
# ─────────────────────────────────────────
AI_PHRASES = [
    "certainly", "absolutely", "of course",
    "great question", "in conclusion",
    "firstly", "secondly", "thirdly",
    "to summarize", "in summary",
    "leveraging", "utilize", "comprehensive",
    "multifaceted", "it is important to note",
]

recognizer                  = sr.Recognizer()
recognizer.pause_threshold  = 2.5
recognizer.energy_threshold = 300
mic                         = sr.Microphone()


def analyze_speech(text):
    flags  = []
    words  = text.split()
    textl  = text.lower()

    if len(words) > 80:
        flags.append(f"Very long response ({len(words)} words) - possibly reading")

    found = [p for p in AI_PHRASES if p in textl]
    if found:
        flags.append(f"AI-like phrases detected: {found}")

    structure = ["firstly", "secondly", "in conclusion",
                 "to summarize", "furthermore"]
    found_s   = [s for s in structure if s in textl]
    if len(found_s) >= 2:
        flags.append(f"Over-structured answer: {found_s}")

    return flags


def speech_thread():
    print("  Calibrating microphone...")
    try:
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=2)
        print("  Microphone ready — listening for speech...\n")
    except Exception as e:
        print(f"  Microphone error: {e}")
        return

    while session["running"]:
        try:
            with mic as source:
                audio = recognizer.listen(
                    source,
                    timeout           = 15,
                    phrase_time_limit = 60
                )

            print("  Transcribing speech...")
            text = recognizer.recognize_google(audio)

            if not text.strip():
                continue

            response_time = round(time.time() - session["start_time"], 1)

            with lock:
                session["total_responses"] += 1
                session["response_times"].append(response_time)
                session["transcripts"].append({
                    "response_number" : session["total_responses"],
                    "text"            : text,
                    "timestamp"       : datetime.now().strftime("%H:%M:%S"),
                    "session_time"    : response_time
                })

            print(f"  Speech captured: \"{text[:80]}\"")

            flags = analyze_speech(text)
            if flags:
                with lock:
                    session["suspicious_responses"] += 1
                for flag in flags:
                    log_event("Speech flagged", flag)
            else:
                elapsed  = int(response_time)
                minutes  = elapsed // 60
                seconds  = elapsed % 60
                with lock:
                    session["all_events"].append({
                        "timestamp"  : f"{minutes:02d}:{seconds:02d}",
                        "event_type" : "Speech recorded",
                        "details"    : f"\"{text[:60]}\"",
                        "real_time"  : datetime.now().strftime("%H:%M:%S")
                    })

        except sr.WaitTimeoutError:
            pass
        except sr.UnknownValueError:
            pass
        except sr.RequestError as e:
            print(f"  Speech API error: {e}")
        except Exception as e:
            pass

    print("  Speech module stopped")


# ─────────────────────────────────────────
# SAVE ALL LOGS
# ─────────────────────────────────────────
def save_all_logs():
    s = session

    # ── Eye tracking log ──
    et = s["eye_total_frames"] or 1
    with open("eye_tracking_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "session_duration_seconds" : round(time.time() - s["start_time"]),
            "total_look_away_count"    : s["eye_look_away_count"],
            "look_away_frames"         : s["eye_away_frames"],
            "total_frames"             : s["eye_total_frames"],
            "suspicion_percentage"     : round(
                s["eye_away_frames"] / et * 100, 2),
            "events" : [e for e in s["all_events"]
                        if "eye" in e["event_type"].lower()]
        }, f, indent=4)

    # ── Head pose log ──
    ht = s["head_total_frames"] or 1
    with open("head_pose_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "session_duration_seconds" : round(time.time() - s["start_time"]),
            "total_head_turn_count"    : s["head_turn_count"],
            "suspicious_frames"        : s["head_suspicious_frames"],
            "total_frames"             : s["head_total_frames"],
            "suspicion_percentage"     : round(
                s["head_suspicious_frames"] / ht * 100, 2),
            "events" : [e for e in s["all_events"]
                        if "head" in e["event_type"].lower()]
        }, f, indent=4)

    # ── Face absence log ──
    ft = s["face_total_frames"] or 1
    with open("face_absence_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "session_duration_seconds" : round(time.time() - s["start_time"]),
            "total_absence_count"      : s["face_absence_count"],
            "absent_frames"            : s["face_absent_frames"],
            "total_frames"             : s["face_total_frames"],
            "absence_percentage"       : round(
                s["face_absent_frames"] / ft * 100, 2),
            "events" : [e for e in s["all_events"]
                        if "face" in e["event_type"].lower()]
        }, f, indent=4)

    # ── Screen monitor log ──
    with open("screen_monitor_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "session_duration_seconds" : round(time.time() - s["start_time"]),
            "tab_switch_count"         : s["tab_switch_count"],
            "copy_paste_count"         : s["copy_paste_count"],
            "suspicious_apps_found"    : s["suspicious_apps"],
            "total_events"             : len(s["all_events"]),
            "events" : [e for e in s["all_events"]
                        if any(k in e["event_type"].lower()
                               for k in ["window", "switch", "copy",
                                         "paste", "app", "suspicious"])]
        }, f, indent=4)

    # ── Speech log ──
    times = s["response_times"]
    avg_delay = round(sum(times) / len(times), 2) if times else 0
    with open("speech_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "session_duration_seconds" : round(time.time() - s["start_time"]),
            "total_responses"          : s["total_responses"],
            "suspicious_responses"     : s["suspicious_responses"],
            "average_response_delay"   : avg_delay,
            "all_transcripts"          : s["transcripts"],
            "events" : [e for e in s["all_events"]
                        if any(k in e["event_type"].lower()
                               for k in ["speech", "transcript"])]
        }, f, indent=4)

    # ── Session metadata (candidate name etc.) ──
    with open("session_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "candidate_name"           : s["candidate_name"],
            "session_duration_seconds" : round(time.time() - s["start_time"]),
            "generated_at"             : datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S")
        }, f, indent=4)

    print("  All logs saved")


# ─────────────────────────────────────────
# MAIN — START EVERYTHING
# ─────────────────────────────────────────
print("─" * 60)
print("  INSTRUCTIONS:")
print("  * A webcam window will open")
print("  * Speak naturally — microphone is active")
print("  * Switch windows or copy-paste to test detection")
print("  * Press Q on the webcam window to stop")
print("─" * 60 + "\n")

time.sleep(1)

# Start background threads
t_screen = threading.Thread(target=screen_thread, daemon=True)
t_speech = threading.Thread(target=speech_thread, daemon=True)

t_screen.start()
t_speech.start()

print("  Screen monitor running")
print("  Speech analyzer running")
print("  Starting video...\n")

# Video runs on main thread (required by OpenCV on Windows)
video_thread()

# ── Session ended ──
session["running"] = False
print("\nSession ended. Saving logs...")
time.sleep(1)

save_all_logs()

# ── Run fusion engine ──
print("\nCalculating risk score...")
exec(open("fusion_engine.py", encoding="utf-8").read())

# ── Generate PDF report ──
print("\nGenerating PDF report...")
exec(open("report_generator.py", encoding="utf-8").read())

print("\n" + "=" * 60)
print(f"  SESSION COMPLETE")
print(f"  Candidate : {candidate_name}")
print(f"  Report    : interview_report.pdf")
print(f"  Open the PDF to see the full analysis")
print("=" * 60)