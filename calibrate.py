import cv2
import mediapipe as mp
import numpy as np

mp_mesh = mp.solutions.face_mesh

NOSE_TIP        = 1
CHIN            = 152
LEFT_EYE_LEFT   = 33
RIGHT_EYE_RIGHT = 263
LEFT_MOUTH      = 61
RIGHT_MOUTH     = 291

def get_head_pose(landmarks, w, h):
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
    return angles[1], angles[0]

print("="*50)
print("CALIBRATION TOOL")
print("="*50)
print("Look STRAIGHT at the camera")
print("Watch the Yaw and Pitch numbers")
print("Note down the min and max values")
print("when looking straight")
print("Press Q to quit")
print("="*50)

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

        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            yaw, pitch = get_head_pose(landmarks, w, h)

            # Show big clear numbers on screen
            cv2.putText(frame, f"YAW   (Left/Right) : {yaw:.1f}",
                        (30, 60),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"PITCH (Up/Down)    : {pitch:.1f}",
                        (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # Color feedback
            if -20 <= yaw <= 20 and -20 <= pitch <= 20:
                msg   = "WITHIN DEFAULT RANGE"
                color = (0, 255, 0)
            else:
                msg   = "OUTSIDE DEFAULT RANGE — need to adjust!"
                color = (0, 0, 255)

            cv2.putText(frame, msg, (30, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Print to terminal every 30 frames
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % 30 == 0:
                print(f"Yaw: {yaw:6.1f}  |  Pitch: {pitch:6.1f}")

        cv2.imshow("Calibration Tool", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("\nCalibration done!")
print("Note the Yaw and Pitch values you saw")
print("and tell me the numbers!")
