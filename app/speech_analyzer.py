import speech_recognition as sr
import time
import json
import threading
from datetime import datetime

# ─────────────────────────────────────────
# SPEECH & AUDIO ANALYZER
# Part of: AI Interview Behavior Analyzer
# Detects: Long pauses, reading tone,
#          response delay, AI-like answers
# ─────────────────────────────────────────

# ── Settings ──
PAUSE_THRESHOLD       = 3.0   # seconds of silence = suspicious pause
LONG_RESPONSE_WORDS   = 80    # more than this = possibly reading
SHORT_RESPONSE_WORDS  = 3     # fewer than this = no real answer

# ── AI-response pattern words ──
# These phrases appear frequently in AI-generated answers
AI_PHRASES = [
    "certainly", "absolutely", "of course",
    "great question", "in conclusion",
    "firstly", "secondly", "thirdly",
    "to summarize", "in summary",
    "it is important to note",
    "as an ai", "as a language model",
    "leveraging", "utilize", "utilize",
    "comprehensive", "multifaceted",
]

# ── Session tracking ──
suspicion_log     = []
session_start     = time.time()
total_responses   = 0
suspicious_count  = 0
all_transcripts   = []

# ── Response timing ──
question_end_time = None
response_times    = []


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


def analyze_text(text, response_delay):
    """
    Analyze the transcribed text for suspicious patterns.
    Returns a list of flags found.
    """
    flags = []
    words = text.split()
    word_count = len(words)
    text_lower = text.lower()

    # ── Check 1: Very long response (possibly reading) ──
    if word_count > LONG_RESPONSE_WORDS:
        flags.append(f"Very long response ({word_count} words) — possibly reading")

    # ── Check 2: Very short response ──
    if word_count < SHORT_RESPONSE_WORDS:
        flags.append(f"Very short response ({word_count} words)")

    # ── Check 3: AI phrase detection ──
    found_ai_phrases = []
    for phrase in AI_PHRASES:
        if phrase in text_lower:
            found_ai_phrases.append(phrase)

    if found_ai_phrases:
        flags.append(f"AI-like phrases detected: {found_ai_phrases}")

    # ── Check 4: Response delay ──
    if response_delay > 8:
        flags.append(f"Very long delay before responding ({response_delay:.1f}s)")
    elif response_delay > 4:
        flags.append(f"Noticeable delay before responding ({response_delay:.1f}s)")

    # ── Check 5: Too perfect structure ──
    structure_words = ["firstly", "secondly", "thirdly", "finally",
                       "in conclusion", "to summarize", "furthermore"]
    found_structure = [w for w in structure_words if w in text_lower]
    if len(found_structure) >= 2:
        flags.append(f"Over-structured response — found: {found_structure}")

    return flags


def save_log():
    log_data = {
        "session_duration_seconds" : round(time.time() - session_start),
        "total_responses"          : total_responses,
        "suspicious_responses"     : suspicious_count,
        "average_response_delay"   : round(sum(response_times) / len(response_times), 2) if response_times else 0,
        "all_transcripts"          : all_transcripts,
        "events"                   : suspicion_log
    }
    with open("speech_log.json", "w") as f:
        json.dump(log_data, f, indent=4)

    print("\n" + "="*50)
    print("SESSION SUMMARY")
    print("="*50)
    print(f"Duration              : {log_data['session_duration_seconds']}s")
    print(f"Total responses       : {total_responses}")
    print(f"Suspicious responses  : {suspicious_count}")
    print(f"Avg response delay    : {log_data['average_response_delay']}s")
    print(f"Log saved to          : speech_log.json")
    print("="*50)


# ─────────────────────────────────────────
# MAIN PROGRAM
# ─────────────────────────────────────────
print("="*50)
print("SPEECH & AUDIO ANALYZER STARTED")
print("="*50)
print("Instructions:")
print("  - Speak naturally into your microphone")
print("  - The system will transcribe and analyze")
print("  - Press Ctrl+Z to stop and see report")
print("")
print("For testing — try saying:")
print("  Normal  : 'I worked on Python projects at college'")
print("  AI-like : 'Certainly, to summarize, firstly I leveraged'")
print("="*50 + "\n")

# Set up the recognizer
recognizer = sr.Recognizer()
recognizer.pause_threshold = PAUSE_THRESHOLD   # wait this long after speech ends
recognizer.energy_threshold = 300              # microphone sensitivity

mic = sr.Microphone()

# Calibrate mic for ambient noise
print("Calibrating microphone for background noise...")
with mic as source:
    recognizer.adjust_for_ambient_noise(source, duration=2)
print("✅ Microphone ready!\n")

response_number = 0

try:
    while True:
        print(f"─── Listening for response #{response_number + 1} ───")
        print("  Speak now... (silence for 3s to end response)\n")

        listen_start = time.time()

        try:
            with mic as source:
                # Listen — waits up to 10s for speech to start,
                # then records until 3s of silence
                audio = recognizer.listen(
                    source,
                    timeout          = 10,   # wait up to 10s for speech to start
                    phrase_time_limit= 60    # max 60s per response
                )

            speech_detected_at = time.time()
            response_delay     = speech_detected_at - listen_start

            print("  Transcribing...")

            # Convert audio to text
            text = recognizer.recognize_google(audio)

            response_number  += 1
            total_responses  += 1
            response_times.append(response_delay)

            print(f"\n  ✅ Transcribed: \"{text}\"")
            print(f"  Response delay: {response_delay:.1f} seconds")

            # Save transcript
            all_transcripts.append({
                "response_number" : response_number,
                "text"            : text,
                "delay_seconds"   : round(response_delay, 2),
                "timestamp"       : datetime.now().strftime("%H:%M:%S")
            })

            # Analyze for suspicious patterns
            flags = analyze_text(text, response_delay)

            if flags:
                suspicious_count += 1
                for flag in flags:
                    log_event(f"Response #{response_number} flagged", flag)
                print(f"\n  ⚠️  {len(flags)} suspicious pattern(s) found!")
            else:
                print(f"  ✅ Response looks normal")

            print()

        except sr.WaitTimeoutError:
            print("  (No speech detected — waiting...)\n")

        except sr.UnknownValueError:
            print("  (Could not understand audio — too quiet?)\n")

        except sr.RequestError as e:
            print(f"  ❌ API error: {e}")
            print("  Check your internet connection\n")

except KeyboardInterrupt:
    print("\nStopped by user.")

finally:
    save_log()


