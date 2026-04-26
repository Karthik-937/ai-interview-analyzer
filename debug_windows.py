import win32gui
import win32process
import psutil
import time

print("="*50)
print("WINDOW DEBUG TOOL")
print("="*50)
print("Switch between windows for 30 seconds")
print("I will show you exactly what titles are detected")
print("="*50 + "\n")

previous = ""

for i in range(60):  # check for 30 seconds
    time.sleep(0.5)
    
    try:
        hwnd      = win32gui.GetForegroundWindow()
        title     = win32gui.GetWindowText(hwnd)
        _, pid    = win32process.GetWindowThreadProcessId(hwnd)
        proc      = psutil.Process(pid)
        proc_name = proc.name()
        
        if title != previous:
            previous = title
            print(f"Title    : '{title}'")
            print(f"Process  : '{proc_name}'")
            print(f"Length   : {len(title)} chars")
            print("-"*40)
    except Exception as e:
        print(f"Error: {e}")

print("\nDebug complete!")
print("Copy and send me ALL the titles you saw above")
