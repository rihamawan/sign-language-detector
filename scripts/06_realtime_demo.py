"""
06_realtime_demo.py
-------------------
Press-to-record PSL recognition demo.

WHY PRESS-TO-RECORD, not rolling-window:
    The model was trained on 30 frames UNIFORMLY SAMPLED from each
    1-4 second sign clip. A rolling 30-frame buffer at webcam FPS feeds
    the model the most recent ~1 second of footage — that's an
    incomplete fragment of whatever sign is happening and bears no
    resemblance to what the model saw in training. Predictions
    flicker because every frame slightly shifts the window.
    Recording a fixed-duration clip and uniformly sampling 30 frames
    matches the training distribution exactly.

WHY WE EXTRACT LANDMARKS BEFORE FLIPPING:
    The training videos were not horizontally flipped. We flip the
    DISPLAY (so the user sees themselves as in a mirror), but the
    landmarks fed to the model are extracted from the unflipped frame
    so left/right hand correspondence matches training.

Workflow:
    1. Webcam preview with "Press SPACE to record" overlay.
    2. SPACE -> 3-second countdown (3, 2, 1) so the user can prepare.
    3. 2.5-second recording window with a red progress bar.
    4. Uniformly sample 30 frames from the recorded buffer, run inference.
    5. Show TOP-3 predictions with confidence bars for 4 seconds.
    6. Pressing SPACE again restarts the loop.

Keys:
    SPACE — start recording / record next sign
    Q     — quit
    C     — clear the running sentence
"""

import os
import sys
import json
import time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# Robust MediaPipe Holistic import.
try:
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic
except (ImportError, AttributeError):
    from mediapipe.python.solutions import holistic as mp_holistic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mylib import Sequential, LSTM, Dense, Dropout, ReLU

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODELS_DIR        = os.path.join(ROOT, "models")
URDU_FONT_PATH    = os.path.join(ROOT, "assets", "NotoNastaliqUrdu-Regular.ttf")
NUM_FRAMES        = 30           # must match training
RECORD_SECONDS    = 2.5          # match the middle of the 1-4s training range
COUNTDOWN_SECONDS = 3
RESULT_SECONDS    = 4
CONF_THRESHOLD    = 0.30         # min top-1 confidence to commit to sentence

# Optional english-to-urdu lookup (only used for display). Extend as you like.
URDU_LOOKUP = {
    "qatal":     "قتل",
    "bamblast":  "بم دھماکا",
    "larna":     "لڑنا",
    "khatra":    "خطرہ",
    "faisla":    "فیصلہ",
    "mubarak":   "مبارک",
    "shukrya":   "شکریہ",
    "khushamdeed": "خوش آمدید",
    "girna":     "گرنا",
    "urna":      "اڑنا",
    "rona":      "رونا",
    "bolna":     "بولنا",
    "peena":     "پینا",
    "bethna":    "بیٹھنا",
    "dorna":     "دوڑنا",
    # add more as needed
}


# ---------------------------------------------------------------------------
# Model — must match 04_train_model.py
# ---------------------------------------------------------------------------
def build_model(num_classes):
    return Sequential([
        LSTM(258, 128, return_sequences=False),
        Dropout(0.3),
        Dense(128, 64), ReLU(),
        Dropout(0.4),
        Dense(64, num_classes),
    ])


# ---------------------------------------------------------------------------
# Landmark extraction (matches 02_extract_landmarks.py exactly)
# ---------------------------------------------------------------------------
def extract_landmarks(frame_bgr, holistic):
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    r = holistic.process(image_rgb)

    pose = (np.array([[lm.x, lm.y, lm.z, lm.visibility]
                      for lm in r.pose_landmarks.landmark],
                     dtype=np.float32).flatten()
            if r.pose_landmarks else np.zeros(132, dtype=np.float32))
    lh = (np.array([[lm.x, lm.y, lm.z]
                    for lm in r.left_hand_landmarks.landmark],
                   dtype=np.float32).flatten()
          if r.left_hand_landmarks else np.zeros(63, dtype=np.float32))
    rh = (np.array([[lm.x, lm.y, lm.z]
                    for lm in r.right_hand_landmarks.landmark],
                   dtype=np.float32).flatten()
          if r.right_hand_landmarks else np.zeros(63, dtype=np.float32))
    return np.concatenate([pose, lh, rh])


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def uniform_sample_30(buffer):
    """Pick 30 frames uniformly spread across the recorded buffer — exactly
    what scripts/01_extract_frames.py did for the training clips."""
    n = len(buffer)
    indices = np.linspace(0, n - 1, NUM_FRAMES).astype(int)
    return np.stack([buffer[i] for i in indices], axis=0)   # (30, 258)


# ---------------------------------------------------------------------------
# Optional Urdu text rendering helper
# ---------------------------------------------------------------------------
def render_urdu_text(frame_bgr, text, font, position, color=(0, 255, 0)):
    pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------
STATE_IDLE      = "IDLE"
STATE_COUNTDOWN = "COUNTDOWN"
STATE_RECORDING = "RECORDING"
STATE_RESULT    = "RESULT"


def main():
    label_map = json.load(open(os.path.join(MODELS_DIR, "label_map.json"),
                               encoding="utf-8"))
    idx_to_label = [label_map["index_to_label"][str(i)]
                    for i in range(len(label_map["index_to_label"]))]
    num_classes = len(idx_to_label)

    model = build_model(num_classes)
    model.load(os.path.join(MODELS_DIR, "weights.pkl"))
    print(f"Model loaded. {num_classes} classes.")

    font = None
    if os.path.isfile(URDU_FONT_PATH):
        font = ImageFont.truetype(URDU_FONT_PATH, 32)
    else:
        print(f"[note] Urdu font not found at {URDU_FONT_PATH} — "
              f"will display English labels instead.")

    state = STATE_IDLE
    state_start = time.time()
    record_buffer = []
    last_top3 = None   # list of (label, confidence) for top-3
    sentence = []

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            elapsed = now - state_start
            h, w = frame.shape[:2]

            # ---------- Landmark extraction (only during recording) -------
            # IMPORTANT: We extract from the UNFLIPPED frame to match
            # the training-time hand-orientation convention.
            if state == STATE_RECORDING:
                lm = extract_landmarks(frame, holistic)
                record_buffer.append(lm)

            # ---------- Build the display image (mirrored for user) -------
            disp = cv2.flip(frame, 1)

            # ---------- State transitions and overlays --------------------
            if state == STATE_IDLE:
                _overlay_idle(disp, last_top3, sentence, font)

            elif state == STATE_COUNTDOWN:
                remaining_int = int(np.ceil(COUNTDOWN_SECONDS - elapsed))
                if remaining_int <= 0:
                    state = STATE_RECORDING
                    state_start = now
                    record_buffer = []
                else:
                    _overlay_countdown(disp, remaining_int)

            elif state == STATE_RECORDING:
                if elapsed >= RECORD_SECONDS:
                    # Recording complete — run inference.
                    if len(record_buffer) >= NUM_FRAMES:
                        seq = uniform_sample_30(record_buffer)
                        seq = seq[np.newaxis, ...]                     # (1, 30, 258)
                        logits = model.forward(seq, training=False)[0]
                        probs  = softmax(logits)
                        top3   = np.argsort(probs)[-3:][::-1]
                        last_top3 = [(idx_to_label[int(i)],
                                      float(probs[int(i)])) for i in top3]
                        if last_top3[0][1] >= CONF_THRESHOLD:
                            tok = last_top3[0][0]
                            if not sentence or sentence[-1] != tok:
                                sentence.append(tok)
                    else:
                        last_top3 = [("(insufficient frames)", 0.0)]
                    state = STATE_RESULT
                    state_start = now
                else:
                    _overlay_recording(disp, elapsed, RECORD_SECONDS)

            elif state == STATE_RESULT:
                if elapsed >= RESULT_SECONDS:
                    state = STATE_IDLE
                    state_start = now
                else:
                    _overlay_result(disp, last_top3, font)

            # Always show the running sentence at the bottom (Urdu if font).
            _draw_sentence(disp, sentence, font)

            cv2.imshow("PSL Recognition  —  SPACE to record, C to clear, Q to quit", disp)
            key = cv2.waitKey(10) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                if state in (STATE_IDLE, STATE_RESULT):
                    state = STATE_COUNTDOWN
                    state_start = now
                    last_top3 = last_top3  # keep showing previous in countdown bg
            elif key == ord('c'):
                sentence.clear()
                last_top3 = None

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Overlay helpers — purely cosmetic, none of these touch the model.
# ---------------------------------------------------------------------------
def _overlay_idle(disp, last_top3, sentence, font):
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 50), (40, 40, 40), -1)
    cv2.putText(disp, "Press SPACE to record a sign", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    if last_top3:
        _draw_top3(disp, last_top3, y_start=80, big=False)


def _overlay_countdown(disp, remaining_int):
    h, w = disp.shape[:2]
    cv2.rectangle(disp, (0, 0), (w, 50), (40, 40, 40), -1)
    cv2.putText(disp, "Get ready...", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    # Big number in the center.
    text = str(remaining_int)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 6.0, 12)
    cv2.putText(disp, text, ((w - tw) // 2, (h + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 6.0, (0, 255, 255), 12)


def _overlay_recording(disp, elapsed, total):
    h, w = disp.shape[:2]
    cv2.rectangle(disp, (0, 0), (w, 50), (0, 0, 100), -1)
    cv2.putText(disp, "RECORDING — sign now", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.circle(disp, (w - 35, 25), 12, (0, 0, 255), -1)

    # Progress bar.
    progress = min(1.0, elapsed / total)
    bx1, bx2 = int(w * 0.1), int(w * 0.9)
    by      = h - 40
    cv2.rectangle(disp, (bx1, by), (bx2, by + 18), (60, 60, 60), -1)
    cv2.rectangle(disp, (bx1, by),
                  (bx1 + int((bx2 - bx1) * progress), by + 18),
                  (0, 0, 255), -1)


def _overlay_result(disp, last_top3, font):
    h, w = disp.shape[:2]
    # Dim the background so the result pops.
    overlay = disp.copy()
    cv2.rectangle(overlay, (0, 60), (w, 60 + 220), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, disp, 0.5, 0, disp)
    cv2.putText(disp, "Prediction", (15, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    _draw_top3(disp, last_top3, y_start=130, big=True)


def _draw_top3(disp, top3, y_start, big):
    for i, (lbl, conf) in enumerate(top3):
        urdu = URDU_LOOKUP.get(lbl)
        text = f"{i+1}. {lbl}"
        if urdu:
            text += f"  ({urdu})"
        text += f"   {conf*100:.1f}%"

        color = (0, 255, 0) if i == 0 else (200, 200, 200)
        size  = 0.9 if big else 0.65
        y     = y_start + i * (45 if big else 30)
        cv2.putText(disp, text, (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)


def _draw_sentence(disp, sentence, font):
    if not sentence:
        return
    h, w = disp.shape[:2]
    # Black strip at the very bottom for the sentence.
    cv2.rectangle(disp, (0, h - 70), (w, h - 50), (0, 0, 0), -1)
    text_en = " ".join(sentence[-7:])
    cv2.putText(disp, text_en, (15, h - 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)
    if font is not None:
        text_ur = " ".join(URDU_LOOKUP.get(w, w) for w in sentence[-7:])
        # Render Urdu on top, slightly above the english line.
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(disp_rgb)
        draw = ImageDraw.Draw(pil)
        draw.text((15, h - 100), text_ur, font=font, fill=(0, 255, 0))
        disp[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    main()
