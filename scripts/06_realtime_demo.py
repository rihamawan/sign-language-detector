"""
06_realtime_demo.py
-------------------
Live PSL recognition demo using your webcam.

Pipeline at inference time:
    1. Capture frame
    2. Run MediaPipe Holistic -> 258-dim landmark vector
    3. Append to rolling buffer; keep last 30 frames
    4. Once buffer is full, predict with the from-scratch LSTM
    5. Stability filter: only commit a word if it shows up consistently
       in the last K predictions AND confidence > threshold
    6. Render the committed sentence on screen (Urdu via Pillow + Nastaleeq)

Press Q to quit, C to clear the sentence.
"""

import os
import sys
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# Robust MediaPipe Holistic import (some builds don't expose mp.solutions).
try:
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic
except (ImportError, AttributeError):
    from mediapipe.python.solutions import holistic as mp_holistic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mylib import Sequential, LSTM, Dense, Dropout, ReLU

MODELS_DIR = os.path.join(ROOT, "models")
URDU_FONT_PATH = os.path.join(ROOT, "assets", "NotoNastaliqUrdu-Regular.ttf")
SEQ_LEN  = 30
THRESHOLD = 0.7
STABILITY = 5      # word must appear in last N predictions to commit


# --- Optional english-to-urdu word lookup. Add entries as your word list grows.
URDU_LOOKUP = {
    "qatal":    "قتل",
    "bamblast": "بم دھماکا",
    "larna":    "لڑنا",
    "khatra":   "خطرہ",
    "faisla":   "فیصلہ",
    # Add the remaining 45 words here for nicer display.
}


def build_model(num_classes):
    return Sequential([
        LSTM(258, 64,  return_sequences=True),
        Dropout(0.3),
        LSTM(64,  128, return_sequences=True),
        Dropout(0.3),
        LSTM(128, 64,  return_sequences=False),
        Dense(64, 32), ReLU(),
        Dropout(0.4),
        Dense(32, num_classes),
    ])


def extract_landmarks(frame_bgr, holistic):
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    r = holistic.process(image_rgb)

    pose = (np.array([[lm.x, lm.y, lm.z, lm.visibility]
                      for lm in r.pose_landmarks.landmark], dtype=np.float32).flatten()
            if r.pose_landmarks else np.zeros(132, dtype=np.float32))
    lh   = (np.array([[lm.x, lm.y, lm.z]
                      for lm in r.left_hand_landmarks.landmark], dtype=np.float32).flatten()
            if r.left_hand_landmarks else np.zeros(63, dtype=np.float32))
    rh   = (np.array([[lm.x, lm.y, lm.z]
                      for lm in r.right_hand_landmarks.landmark], dtype=np.float32).flatten()
            if r.right_hand_landmarks else np.zeros(63, dtype=np.float32))
    return np.concatenate([pose, lh, rh])


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def render_urdu_text(frame_bgr, text, font, position=(20, 400),
                     color=(0, 255, 0)):
    pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    label_map = json.load(open(os.path.join(MODELS_DIR, "label_map.json"),
                               encoding="utf-8"))
    idx_to_label = [label_map["index_to_label"][str(i)]
                    for i in range(len(label_map["index_to_label"]))]
    num_classes = len(idx_to_label)

    model = build_model(num_classes)
    model.load(os.path.join(MODELS_DIR, "weights.pkl"))

    font = None
    if os.path.isfile(URDU_FONT_PATH):
        font = ImageFont.truetype(URDU_FONT_PATH, 32)
    else:
        print(f"[note] Urdu font not found at {URDU_FONT_PATH} — falling back "
              f"to plain text. Drop a .ttf Nastaleeq font there for nicer output.")

    sequence = []
    recent   = []
    sentence = []

    cap = cv2.VideoCapture(0)
    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)

            v = extract_landmarks(frame, holistic)
            sequence.append(v)
            sequence = sequence[-SEQ_LEN:]

            label = ""
            conf  = 0.0
            if len(sequence) == SEQ_LEN:
                logits = model.forward(np.expand_dims(sequence, 0), training=False)[0]
                probs  = softmax(logits)
                top    = int(np.argmax(probs))
                conf   = float(probs[top])
                label  = idx_to_label[top]
                recent.append(top)
                recent = recent[-STABILITY:]

                if (len(recent) == STABILITY and len(set(recent)) == 1
                        and conf >= THRESHOLD):
                    if not sentence or sentence[-1] != label:
                        sentence.append(label)

            # On-screen overlays.
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(frame, f"{label}  ({conf:.2f})",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)
            cv2.rectangle(frame, (0, frame.shape[0] - 60),
                          (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)

            # Render committed sentence — Urdu if font + lookup available,
            # otherwise English label.
            display_words = [URDU_LOOKUP.get(w, w) for w in sentence[-6:]]
            display_text = " ".join(display_words)
            if font is not None:
                frame = render_urdu_text(frame, display_text, font,
                                         position=(20, frame.shape[0] - 50))
            else:
                cv2.putText(frame, display_text, (10, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("PSL Recognition (press Q to quit, C to clear)", frame)
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                sentence.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
