import cv2

# Open your webcam (0 = first webcam on your computer)
cap = cv2.VideoCapture(0)

print("Webcam is starting... Press Q on your keyboard to quit.")

while True:
    # Read one frame from the webcam
    success, frame = cap.read()

    if not success:
        print("Could not read from webcam. Check if it is connected.")
        break

    # Show the frame in a window
    cv2.imshow("Webcam Test", frame)

    # If you press Q, stop the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam and close window
cap.release()
cv2.destroyAllWindows()
print("Webcam test complete!")