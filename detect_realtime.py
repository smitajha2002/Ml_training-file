import cv2
import joblib
import numpy as np
import mediapipe as mp

# Load model
model = joblib.load("gesture_model.pkl")
print("Model loaded")

# MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)
print("Camera started (CTRL + C to exit)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    label_text = "No Hand"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            features = []

            for lm in hand_landmarks.landmark:
                features.extend([lm.x, lm.y, lm.z])

            # Ensure EXACT feature count
            if len(features) == 63:
                features = np.array(features).reshape(1, -1)
                pred = model.predict(features)[0]
                label_text = "THREAT" if pred == 1 else "NORMAL"

            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

    color = (0, 0, 255) if label_text == "THREAT" else (0, 255, 0)
    cv2.putText(frame, label_text, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)

    cv2.imshow("Gesture Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):   # 27 = ESC
        print("Exiting...")
        break


    

cap.release()
cv2.destroyAllWindows()
