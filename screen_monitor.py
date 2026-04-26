import psutil
import time
import json
import win32gui
import win32process
import win32api
from datetime import datetime

# ─────────────────────────────────────────
# SCREEN ACTIVITY MONITOR (FINAL FIXED)
# Part of: AI Interview Behavior Analyzer
# ─────────────────────────────────────────

# ── Session tracking ──
suspicion_log      = []
session_start      = time.time()
tab_switch_count   = 0
copy_paste_count   = 0
current_window     = ""
current_process    = ""
previous_window    = ""
suspicious_apps    = []
window_enter_time  = time.time()
last_status_print  = time.time()
last_app_check     = time.time()

# ── Settings ──
MIN_WINDOW_STAY = 1.5
CHECK_INTERVAL  = 0.3
DEBOUNCE        = 1.5

# ── Keys ──
VK_CTRL = 0x11
VK_C    = 0x43
VK_V    = 0x56

last_copy_time  = 0
last_paste_time = 0

# ── Suspicious apps ──
SUSPICIOUS_APPS = [
    "chatgpt", "claude", "gemini", "copilot",
    "notepad", "winword", "docs", "pastebin",
    "stackoverflow", "leetcode", "chegg",
    "notion", "obsidian", "onenote"
]

# ── Ignore these window titles completely ──
# Based on YOUR debug output
IGNORE_TITLES = [
    "task switching",       # appears between every switch
    "action center",
    "notification",
    "volume mixer",
    "cortana",
    "search",
    "start",
]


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


def get_active_window():
    """Get title and process of current active window"""
    try:
        hwnd      = win32gui.GetForegroundWindow()
        title     = win32gui.GetWindowText(hwnd).strip()
        _, pid    = win32process.GetWindowThreadProcessId(hwnd)
        proc      = psutil.Process(pid)
        proc_name = proc.name().lower()
        return title, proc_name
    except:
        return "", ""


def should_ignore(title, proc_name):
    """Return True if this window should be skipped"""
    # Ignore empty or very short titles
    if not title or len(title) < 3:
        return True

    title_lower = title.lower()

    # Ignore known system windows
    for ig in IGNORE_TITLES:
        if ig in title_lower:
            return True

    # Ignore explorer with no real title
    if proc_name == "explorer.exe" and len(title) < 5:
        return True

    return False


def check_copy_paste():
    """Detect Ctrl+C and Ctrl+V using Windows API"""
    global copy_paste_count, last_copy_time, last_paste_time

    ctrl = win32api.GetAsyncKeyState(VK_CTRL) & 0x8000 != 0
    now  = time.time()

    if ctrl:
        c_pressed = win32api.GetAsyncKeyState(VK_C) & 0x8000 != 0
        v_pressed = win32api.GetAsyncKeyState(VK_V) & 0x8000 != 0

        if c_pressed and now - last_copy_time > DEBOUNCE:
            last_copy_time    = now
            copy_paste_count += 1
            win, _            = get_active_window()
            log_event("Copy detected", f"Ctrl+C in: '{win}'")

        if v_pressed and now - last_paste_time > DEBOUNCE:
            last_paste_time   = now
            copy_paste_count += 1
            win, _            = get_active_window()
            log_event("Paste detected", f"Ctrl+V in: '{win}'")


def check_suspicious_processes():
    """Check running processes for suspicious apps"""
    found = []
    for proc in psutil.process_iter(['name']):
        try:
            name = proc.info['name'].lower()
            for app in SUSPICIOUS_APPS:
                if app in name and proc.info['name'] not in found:
                    found.append(proc.info['name'])
        except:
            pass
    return found


def save_log():
    log_data = {
        "session_duration_seconds" : round(time.time() - session_start),
        "tab_switch_count"         : tab_switch_count,
        "copy_paste_count"         : copy_paste_count,
        "suspicious_apps_found"    : suspicious_apps,
        "total_events"             : len(suspicion_log),
        "events"                   : suspicion_log
    }
    with open("screen_monitor_log.json", "w") as f:
        json.dump(log_data, f, indent=4)

    print("\n" + "="*50)
    print("SESSION SUMMARY")
    print("="*50)
    print(f"Duration              : {log_data['session_duration_seconds']}s")
    print(f"Tab switches          : {tab_switch_count}")
    print(f"Copy-paste count      : {copy_paste_count}")
    print(f"Suspicious apps       : {suspicious_apps}")
    print(f"Total events logged   : {len(suspicion_log)}")
    print(f"Log saved to          : screen_monitor_log.json")
    print("="*50)


# ─────────────────────────────────────────
# MAIN PROGRAM
# ─────────────────────────────────────────
print("="*50)
print("SCREEN ACTIVITY MONITOR (FINAL)")
print("="*50)
print("To test:")
print("  1. Switch to Chrome        → tab switch logged")
print("  2. Switch to Notepad       → tab switch logged")
print("  3. Press Ctrl+C anywhere   → copy logged")
print("  4. Press Ctrl+V anywhere   → paste logged")
print("  5. Press Ctrl+Z here       → stop and save")
print("="*50 + "\n")

# Check suspicious apps at start
print("Checking for suspicious apps...")
suspicious_apps = check_suspicious_processes()
if suspicious_apps:
    log_event("Suspicious apps at start", str(suspicious_apps))
    print(f"  ⚠️  Found: {suspicious_apps}")
else:
    print("  ✅ No suspicious apps found")

# Get starting window
current_window, current_process = get_active_window()
window_enter_time = time.time()
print(f"\n  Starting window : '{current_window}'")
print(f"  Process         : '{current_process}'")
print("\nMonitoring... (Ctrl+Z to stop)\n")

try:
    while True:
        time.sleep(CHECK_INTERVAL)

        # ── Check copy paste ──
        check_copy_paste()

        # ── Get current active window ──
        new_title, new_proc = get_active_window()

        # ── Skip ignored windows ──
        if should_ignore(new_title, new_proc):
            continue

        # ── Detect real window switch ──
        if new_title != current_window:
            time_stayed = time.time() - window_enter_time

            if time_stayed >= MIN_WINDOW_STAY:
                # Real switch — count it
                previous_window   = current_window
                current_window    = new_title
                current_process   = new_proc
                window_enter_time = time.time()
                tab_switch_count += 1

                # Check if suspicious window
                is_sus = (
                    any(app in new_title.lower() for app in SUSPICIOUS_APPS) or
                    any(app in new_proc.lower()  for app in SUSPICIOUS_APPS)
                )

                if is_sus:
                    log_event(
                        "SUSPICIOUS window 🚨",
                        f"'{previous_window}' → '{new_title}'"
                    )
                else:
                    log_event(
                        "Window switched",
                        f"'{previous_window}' → '{new_title}'"
                    )

                print(f"  [{tab_switch_count}] Switched to: '{new_title}'")

            else:
                # Too fast — update silently without counting
                current_window    = new_title
                current_process   = new_proc
                window_enter_time = time.time()

        # ── Print status every 15 seconds ──
        if time.time() - last_status_print >= 15:
            last_status_print = time.time()
            elapsed = int(time.time() - session_start)
            print(f"\n  ── Status at {elapsed}s ──")
            print(f"  Tab switches  : {tab_switch_count}")
            print(f"  Copy-paste    : {copy_paste_count}")
            print(f"  Current window: '{current_window}'\n")

        # ── Check suspicious apps every 30 seconds ──
        if time.time() - last_app_check >= 30:
            last_app_check = time.time()
            found          = check_suspicious_processes()
            new_found      = [a for a in found if a not in suspicious_apps]
            if new_found:
                suspicious_apps.extend(new_found)
                log_event("New suspicious app opened", str(new_found))

except KeyboardInterrupt:
    print("\nStopped.")

finally:
    save_log()
