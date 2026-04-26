import cv2
import mediapipe as mp

# Load MediaPipe face detection tool
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

print("Face detection starting... Press Q to quit.")
print("Look at the camera - you should see a box around your face!")

with mp_face.FaceDetection(min_detection_confidence=0.5) as face_detector:
    while True:
        success, frame = cap.read()

        if not success:
            break

        # Convert frame color (MediaPipe needs RGB, webcam gives BGR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        result = face_detector.process(rgb_frame)

        # If faces found, draw boxes around them
        if result.detections:
            for face in result.detections:
                mp_draw.draw_detection(frame, face)
            cv2.putText(frame, "Face Detected!", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No Face Detected", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Face Detection Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Face detection test complete!")