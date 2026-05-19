"""
07_test_on_training_video.py
----------------------------
Sanity check: feed an existing training video through the full inference
pipeline and report the model's top-3 prediction.

Usage:
    python scripts/07_test_on_training_video.py "Dataset/word_05_faisla/Faisla_07.MOV"
    python scripts/07_test_on_training_video.py            (uses 5 random clips)

What this tells us:
    - If the model correctly identifies known training clips, the model
      itself is healthy and any live-webcam failures are domain gap
      (lighting, framing, signing speed) — not a code bug.
    - If even training clips get wrong predictions, there's a pipeline
      bug somewhere (label map order, model architecture mismatch, etc.).
"""

import os
import sys
import re
import json
import random
import numpy as np
import cv2

# Robust MediaPipe import.
try:
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic
except (ImportError, AttributeError):
    from mediapipe.python.solutions import holistic as mp_holistic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mylib import Sequential, LSTM, Dense, Dropout, ReLU

MODELS_DIR  = os.path.join(ROOT, "models")
DATASET_DIR = os.path.join(ROOT, "Dataset")
NUM_FRAMES  = 30


def build_model(num_classes):
    return Sequential([
        LSTM(258, 128, return_sequences=False),
        Dropout(0.3),
        Dense(128, 64), ReLU(),
        Dropout(0.4),
        Dense(64, num_classes),
    ])


def word_from_folder(folder_name):
    m = re.match(r"word_\d+_(.+)", folder_name, re.IGNORECASE)
    return m.group(1).lower() if m else folder_name.lower()


def extract_uniform_frames(video_path, num_frames=30):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return None
    indices = np.linspace(0, total - 1, num_frames).astype(int)
    target = set(indices.tolist())
    captured, idx = {}, 0
    while True:
        ret, f = cap.read()
        if not ret: break
        if idx in target:
            captured[idx] = f
        idx += 1
    cap.release()
    last, out = None, []
    for i in indices:
        if i in captured: last = captured[i]
        if last is None: return None
        out.append(last)
    return out


def landmarks_from_frame(frame_bgr, holistic):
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
    return np.concatenate([pose, lh, rh]), (r.left_hand_landmarks is not None,
                                            r.right_hand_landmarks is not None)


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def predict_on_video(video_path, model, idx_to_label, holistic):
    frames = extract_uniform_frames(video_path, NUM_FRAMES)
    if frames is None:
        return None
    seq = np.zeros((NUM_FRAMES, 258), dtype=np.float32)
    hand_flags = []
    for i, f in enumerate(frames):
        vec, (lh, rh) = landmarks_from_frame(f, holistic)
        seq[i] = vec
        hand_flags.append(lh or rh)

    logits = model.forward(seq[np.newaxis, ...], training=False)[0]
    probs  = softmax(logits)
    top3   = np.argsort(probs)[-3:][::-1]
    return ([(idx_to_label[int(i)], float(probs[int(i)])) for i in top3],
            sum(hand_flags), len(frames))


def main():
    label_map = json.load(open(os.path.join(MODELS_DIR, "label_map.json"),
                               encoding="utf-8"))
    idx_to_label = [label_map["index_to_label"][str(i)]
                    for i in range(len(label_map["index_to_label"]))]
    model = build_model(len(idx_to_label))
    model.load(os.path.join(MODELS_DIR, "weights.pkl"))

    # Decide what to test.
    if len(sys.argv) > 1:
        paths = [sys.argv[1]]
    else:
        # Pick 5 random training videos from random word folders.
        word_folders = [f for f in os.listdir(DATASET_DIR)
                        if os.path.isdir(os.path.join(DATASET_DIR, f))
                        and f.lower().startswith("word_")]
        random.shuffle(word_folders)
        paths = []
        for wf in word_folders[:5]:
            full = os.path.join(DATASET_DIR, wf)
            vids = [f for f in os.listdir(full)
                    if f.lower().endswith(".mp4") or f.lower().endswith(".mov")]
            if vids:
                paths.append(os.path.join(full, random.choice(vids)))

    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5,
                              model_complexity=1) as holistic:
        correct = 0
        total = 0
        for p in paths:
            wf = os.path.basename(os.path.dirname(p))
            true_word = word_from_folder(wf)
            print(f"\n--- {os.path.basename(p)}    (truth: {true_word})")
            out = predict_on_video(p, model, idx_to_label, holistic)
            if out is None:
                print("  could not read video")
                continue
            top3, n_with_hand, n_frames = out
            print(f"  hand-detected in {n_with_hand}/{n_frames} frames")
            for i, (lbl, c) in enumerate(top3):
                marker = "  <-- CORRECT" if lbl == true_word and i == 0 else ""
                print(f"  {i+1}. {lbl:<18s} {c*100:5.1f}%{marker}")
            total += 1
            if top3[0][0] == true_word:
                correct += 1

        if total:
            print(f"\nSummary: {correct}/{total} correct on training videos.")


if __name__ == "__main__":
    main()
