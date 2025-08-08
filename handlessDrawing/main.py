import cv2
import mediapipe as mp
import numpy as np

# Initialize Mediapipe hands
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Canvas for drawing
canvas = None

# Setup webcam
cap = cv2.VideoCapture(0)

# Hand detector
with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Flip image (mirror view)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        if canvas is None:
            canvas = np.zeros_like(frame)

        # Convert to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)

        index_finger_pos = None
        middle_finger_pos = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get index finger tip (landmark 8)
                x1 = int(hand_landmarks.landmark[8].x * w)
                y1 = int(hand_landmarks.landmark[8].y * h)
                index_finger_pos = (x1, y1)

                # Get middle finger tip (landmark 12)
                x2 = int(hand_landmarks.landmark[12].x * w)
                y2 = int(hand_landmarks.landmark[12].y * h)
                middle_finger_pos = (x2, y2)

                # Calculate distance between fingers
                distance = np.hypot(x2 - x1, y2 - y1)

                # If fingers are apart, draw
                if distance > 40:
                    cv2.circle(frame, index_finger_pos, 10, (0, 255, 0), -1)
                    cv2.circle(canvas, index_finger_pos, 8, (255, 0, 255), -1)

        # Merge canvas and camera frame
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
        inverse_mask = cv2.bitwise_not(mask)
        frame_bg = cv2.bitwise_and(frame, frame, mask=inverse_mask)
        canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        final = cv2.add(frame_bg, canvas_fg)

        # Show window
        cv2.imshow("Touchless Drawing", final)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC key to exit
            break

cap.release()
cv2.destroyAllWindows()
