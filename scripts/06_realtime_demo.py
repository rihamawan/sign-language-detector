"""
06_realtime_demo.py
-------------------
Press-to-record PSL recognition demo with live landmark visualization.

What you see on screen:
    * Pose skeleton (orange lines) drawn on your body — so you can verify
      MediaPipe is finding you.
    * Hand landmarks (red/green dots and connections) drawn on your hands
      whenever they are detected. NO DOTS = NO HAND DETECTION = the
      model has nothing to look at. Re-frame yourself.
    * Top-right: "L: ON / OFF" and "R: ON / OFF" indicators for whether
      MediaPipe currently sees a left or right hand.

Workflow:
    1. Live view with landmarks. Wait until you see hand dots on your hands.
    2. SPACE -> 3-2-1 countdown -> 4-second recording (red progress bar).
    3. After recording, terminal prints how many of the recorded frames
       had a valid hand landmark. If that number is low, the model has
       almost no signal — re-frame and try again.
    4. Top-3 prediction shown on screen for 4 seconds.
    5. SPACE again for next sign.

Keys:
    SPACE — record / next sign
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

# Robust MediaPipe imports (some builds don't expose the mp.solutions shim).
try:
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic
    mp_drawing  = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
except (ImportError, AttributeError):
    from mediapipe.python.solutions import holistic       as mp_holistic
    from mediapipe.python.solutions import drawing_utils  as mp_drawing
    from mediapipe.python.solutions import drawing_styles as mp_drawing_styles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mylib import Sequential, LSTM, Dense, Dropout, ReLU

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODELS_DIR        = os.path.join(ROOT, "models")
URDU_FONT_PATH    = os.path.join(ROOT, "assets", "NotoNastaliqUrdu-Regular.ttf")
NUM_FRAMES        = 30
MIN_FRAMES        = 10
RECORD_SECONDS    = 4.0        # complexity=1 is slower; give it more time
COUNTDOWN_SECONDS = 3
RESULT_SECONDS    = 4
CONF_THRESHOLD    = 0.30

URDU_LOOKUP = {
    "qatal":     "قتل",      "bamblast": "بم دھماکا", "larna":   "لڑنا",
    "khatra":    "خطرہ",     "faisla":   "فیصلہ",     "mubarak": "مبارک",
    "shukrya":   "شکریہ",    "khushamdeed": "خوش آمدید",
    "girna":     "گرنا",     "urna":     "اڑنا",       "rona":    "رونا",
    "bolna":     "بولنا",    "peena":    "پینا",       "bethna":  "بیٹھنا",
    "dorna":     "دوڑنا",    "baandhna": "باندھنا",    "charhna": "چڑھنا",
}


# ---------------------------------------------------------------------------
# Model architecture — must match training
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
# Landmarks
# ---------------------------------------------------------------------------
def landmarks_to_vector(r):
    """Convert a MediaPipe Holistic result into the 258-dim vector that
    matches scripts/02_extract_landmarks.py exactly."""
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


def draw_landmarks_on(frame, results):
    """Render pose + hand landmarks on `frame` in place."""
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style())
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style())


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def uniform_sample_30(buffer):
    n = len(buffer)
    indices = np.linspace(0, n - 1, NUM_FRAMES).astype(int)
    return np.stack([buffer[i] for i in indices], axis=0)


# ---------------------------------------------------------------------------
# Webcam / DroidCam discovery
# ---------------------------------------------------------------------------
def _frame_is_valid(frame):
    """A frame counts as 'real video' only if it isn't all-black and isn't
    the DroidCam green-screen placeholder."""
    if frame is None or frame.size == 0:
        return False
    mean = frame.mean(axis=(0, 1))   # (B, G, R)
    # Reject pitch black.
    if mean.sum() < 15:
        return False
    # Reject "green dominates everything" — the DroidCam idle placeholder
    # is a near-uniform bright green. Real video almost never has G > 3×R
    # and G > 3×B simultaneously.
    b, g, r = float(mean[0]), float(mean[1]), float(mean[2])
    if g > 3 * max(r, 1.0) and g > 3 * max(b, 1.0) and g > 80:
        return False
    return True


def _try_open(source, backend, name):
    """Open one (source, backend) pair. Returns the cap if it gives real
    video within ~3 seconds, else releases it and returns None."""
    print(f"Trying {name}...")
    try:
        if backend is None:
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source, backend)
    except Exception as e:
        print(f"  open exception: {e}")
        return None

    if not cap.isOpened():
        print(f"  [FAIL] not opened")
        cap.release()
        return None

    # Reasonable defaults for built-in / virtual webcams.
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

    # Warmup. Virtual cameras (DroidCam, OBS Virtual Cam) take a moment
    # to start delivering real frames; the first 2-5 frames are often the
    # idle placeholder. Read up to ~30 frames over ~3 seconds.
    for i in range(30):
        ret, frame = cap.read()
        if ret and _frame_is_valid(frame):
            h, w = frame.shape[:2]
            print(f"  [OK] live video {w}x{h} via {name}")
            return cap
        time.sleep(0.1)

    print(f"  [FAIL] {name} opened but gave only placeholder/garbage frames")
    cap.release()
    return None


def _open_capture():
    """Return an opened cv2.VideoCapture, or None if nothing works.

    Resolution order:
        1. --camera <ARG>     (URL, integer index, or path)
        2. $CAMERA env var    (same forms)
        3. Auto-discover: indices 0..5 × {DEFAULT, MSMF, DSHOW}
        4. Print clear DroidCam instructions and give up.
    """
    # 1+2: explicit source from CLI or env var.
    explicit = None
    args = sys.argv[1:]
    if "--camera" in args:
        i = args.index("--camera")
        if i + 1 < len(args):
            explicit = args[i + 1]
    if explicit is None:
        explicit = os.environ.get("CAMERA")
    if explicit:
        # Integer index or string source.
        if explicit.isdigit():
            src = int(explicit)
            for be, name in [(cv2.CAP_ANY, f"index {src} (DEFAULT)"),
                             (cv2.CAP_MSMF, f"index {src} (MSMF)"),
                             (cv2.CAP_DSHOW, f"index {src} (DSHOW)")]:
                cap = _try_open(src, be, name)
                if cap is not None:
                    return cap
        else:
            # URL or file path. Don't try backend variants — OpenCV picks
            # the right one based on the URL scheme.
            cap = _try_open(explicit, None, f"source '{explicit}'")
            if cap is not None:
                return cap
        print(f"\nExplicit source '{explicit}' did not work.")

    # 3: auto-discover.
    print("\nAuto-discovering local camera...")
    # Try MSMF first — it tends to behave better with virtual cameras on
    # modern Windows than DirectShow does.
    for be, be_name in [(cv2.CAP_MSMF, "MSMF"),
                        (cv2.CAP_DSHOW, "DSHOW"),
                        (cv2.CAP_ANY,   "DEFAULT")]:
        for idx in range(0, 6):
            cap = _try_open(idx, be, f"index {idx} ({be_name})")
            if cap is not None:
                return cap

    # 4: friendly failure message.
    print("\n" + "=" * 70)
    print("Could not open any webcam.")
    print("=" * 70)
    print(
        "\nIf you're using DroidCam, the most reliable path is the\n"
        "phone's HTTP video stream — it bypasses the virtual-camera\n"
        "driver entirely. On your phone:\n"
        "  1. Open the DroidCam app. Make sure your phone and PC are\n"
        "     on the SAME Wi-Fi network.\n"
        "  2. The app shows something like  IP: 192.168.1.42  Port: 4747\n"
        "  3. In your browser on the PC, visit\n"
        "         http://192.168.1.42:4747/video\n"
        "     You should see live video. If yes, the stream is reachable.\n"
        "  4. Re-run this script passing that URL:\n"
        "         python scripts\\06_realtime_demo.py --camera "
        "http://192.168.1.42:4747/video\n"
        "\nIf the browser test FAILS:\n"
        "  - Windows Defender Firewall may be blocking inbound from\n"
        "    your phone. Allow private-network access for Python.\n"
        "  - Phone and PC must be on the SAME router and SAME subnet.\n"
        "    Tethering or guest networks often block device-to-device.\n"
        "  - Windows Settings > Privacy > Camera: 'Let apps access\n"
        "    the camera' must be ON, including 'Let desktop apps...'.\n"
        "\nUSB mode also works: enable USB debugging on the phone, plug\n"
        "in, and use the DroidCam PC client's USB tab to start the stream\n"
        "BEFORE running this script.\n"
    )
    return None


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
        print(f"[note] Urdu font not found — showing English labels.")

    state = STATE_IDLE
    state_start = time.time()
    record_buffer = []
    record_hand_flags = []   # per-frame booleans: did this frame have any hand?
    last_top3 = None
    sentence = []

    # ------------------------------------------------------------------
    # Webcam setup (DroidCam / virtual webcam / HTTP IP stream)
    # ------------------------------------------------------------------
    cap = _open_capture()
    if cap is None:
        return

    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5,
                              model_complexity=1) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            elapsed = now - state_start
            h, w = frame.shape[:2]

            # --- Always run MediaPipe so we can show live landmarks ------
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)

            has_left  = results.left_hand_landmarks  is not None
            has_right = results.right_hand_landmarks is not None
            has_any_hand = has_left or has_right

            # Save to recording buffer if we're recording.
            if state == STATE_RECORDING:
                record_buffer.append(landmarks_to_vector(results))
                record_hand_flags.append(has_any_hand)

            # --- Build the display image --------------------------------
            # Draw landmarks on the unflipped frame first so they sit at
            # the right pixel positions, THEN flip horizontally for the
            # mirror effect.
            draw_landmarks_on(frame, results)
            disp = cv2.flip(frame, 1)

            # Hand indicators (note: webcam is mirrored, so what the user
            # SEES as their right hand is actually MediaPipe's "left_hand").
            _draw_hand_status(disp, has_left, has_right)

            # --- State machine ------------------------------------------
            if state == STATE_IDLE:
                _overlay_idle(disp, last_top3)

            elif state == STATE_COUNTDOWN:
                remaining_int = int(np.ceil(COUNTDOWN_SECONDS - elapsed))
                if remaining_int <= 0:
                    state = STATE_RECORDING
                    state_start = now
                    record_buffer.clear()
                    record_hand_flags.clear()
                else:
                    _overlay_countdown(disp, remaining_int)

            elif state == STATE_RECORDING:
                if elapsed >= RECORD_SECONDS:
                    # Recording finished — run inference.
                    n_frames = len(record_buffer)
                    n_with_hand = sum(record_hand_flags)
                    pct = (n_with_hand / max(1, n_frames)) * 100
                    print(f"[debug] frames={n_frames}  with hand detected={n_with_hand} ({pct:.0f}%)")

                    if n_frames >= MIN_FRAMES:
                        seq = uniform_sample_30(record_buffer)[np.newaxis, ...]
                        logits = model.forward(seq, training=False)[0]
                        probs  = softmax(logits)
                        top3   = np.argsort(probs)[-3:][::-1]
                        last_top3 = [(idx_to_label[int(i)], float(probs[int(i)]))
                                     for i in top3]
                        if last_top3[0][1] >= CONF_THRESHOLD and n_with_hand >= 5:
                            tok = last_top3[0][0]
                            if not sentence or sentence[-1] != tok:
                                sentence.append(tok)
                    else:
                        last_top3 = [(f"(only {n_frames} frames)", 0.0)]
                    state = STATE_RESULT
                    state_start = now
                else:
                    _overlay_recording(disp, elapsed, RECORD_SECONDS,
                                       sum(record_hand_flags),
                                       len(record_buffer))

            elif state == STATE_RESULT:
                if elapsed >= RESULT_SECONDS:
                    state = STATE_IDLE
                    state_start = now
                else:
                    _overlay_result(disp, last_top3)

            _draw_sentence(disp, sentence, font)

            cv2.imshow("PSL Recognition  —  SPACE record, C clear, Q quit", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                if state in (STATE_IDLE, STATE_RESULT):
                    state = STATE_COUNTDOWN
                    state_start = now
            elif key == ord('c'):
                sentence.clear()
                last_top3 = None

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Overlay helpers
# ---------------------------------------------------------------------------
def _draw_hand_status(disp, has_left, has_right):
    h, w = disp.shape[:2]
    # Because the display is mirrored: MediaPipe "left_hand" appears on
    # the user's RIGHT side of the screen, and vice-versa. Label from the
    # user's perspective.
    seen_right_user = has_left   # user's right hand = MP left_hand
    seen_left_user  = has_right
    def chip(x, text, ok):
        col = (0, 200, 0) if ok else (50, 50, 200)
        cv2.rectangle(disp, (x, 60), (x + 110, 90), col, -1)
        cv2.putText(disp, text, (x + 8, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    chip(w - 240, f"L hand: {'ON' if seen_left_user  else 'OFF'}", seen_left_user)
    chip(w - 120, f"R hand: {'ON' if seen_right_user else 'OFF'}", seen_right_user)


def _overlay_idle(disp, last_top3):
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 50), (40, 40, 40), -1)
    cv2.putText(disp, "Press SPACE to record a sign", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    if last_top3:
        _draw_top3(disp, last_top3, y_start=110, big=False)


def _overlay_countdown(disp, remaining_int):
    h, w = disp.shape[:2]
    cv2.rectangle(disp, (0, 0), (w, 50), (40, 40, 40), -1)
    cv2.putText(disp, "Get ready...", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    text = str(remaining_int)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 6.0, 12)
    cv2.putText(disp, text, ((w - tw) // 2, (h + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 6.0, (0, 255, 255), 12)


def _overlay_recording(disp, elapsed, total, n_with_hand, n_frames):
    h, w = disp.shape[:2]
    cv2.rectangle(disp, (0, 0), (w, 50), (0, 0, 100), -1)
    cv2.putText(disp, "RECORDING — sign now", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.circle(disp, (w - 35, 25), 12, (0, 0, 255), -1)

    progress = min(1.0, elapsed / total)
    bx1, bx2 = int(w * 0.1), int(w * 0.9)
    by      = h - 40
    cv2.rectangle(disp, (bx1, by), (bx2, by + 18), (60, 60, 60), -1)
    cv2.rectangle(disp, (bx1, by),
                  (bx1 + int((bx2 - bx1) * progress), by + 18),
                  (0, 0, 255), -1)
    cv2.putText(disp, f"hand-frames: {n_with_hand}/{n_frames}",
                (bx1, by - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1)


def _overlay_result(disp, last_top3):
    h, w = disp.shape[:2]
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
    cv2.rectangle(disp, (0, h - 70), (w, h - 50), (0, 0, 0), -1)
    text_en = " ".join(sentence[-7:])
    cv2.putText(disp, text_en, (15, h - 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)
    if font is not None:
        text_ur = " ".join(URDU_LOOKUP.get(w_, w_) for w_ in sentence[-7:])
        pil = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        draw.text((15, h - 100), text_ur, font=font, fill=(0, 255, 0))
        disp[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    main()
