"""
02_extract_landmarks.py
-----------------------
For every clip in frames/{word}/clip_YY/, run MediaPipe Holistic on each
of the 30 frames and pack the landmarks into a (30, 258) numpy array.

258 = 33*4 (pose with visibility) + 21*3 (left hand) + 21*3 (right hand)

If a hand or pose isn't detected in a frame, that part of the vector is
zero-filled — this is the standard practice with MediaPipe sequence data
and the LSTM learns to tolerate it.

Output:
    processed/
        qatal/
            clip_01.npy   (shape: (30, 258))
            clip_02.npy
            ...
"""

import os
import sys
import numpy as np
import cv2
from tqdm import tqdm

# Robust MediaPipe Holistic import.
# Some recent MediaPipe builds (and certain pip distributions) do not
# expose the `mp.solutions` shortcut, so reach into the package directly.
try:
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic         # the usual path
except (ImportError, AttributeError):
    from mediapipe.python.solutions import holistic as mp_holistic

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES_DIR   = os.path.join(PROJECT_ROOT, "frames")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed")
NUM_FRAMES   = 30


def extract_landmarks(image_bgr, holistic):
    """
    Run MediaPipe Holistic on one BGR frame and return a flat 258-vec:
        [ pose (132) | left hand (63) | right hand (63) ]
    Any missing detection is zero-filled.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    res = holistic.process(image_rgb)

    if res.pose_landmarks:
        pose = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility]
             for lm in res.pose_landmarks.landmark],
            dtype=np.float32).flatten()         # 33 * 4 = 132
    else:
        pose = np.zeros(132, dtype=np.float32)

    if res.left_hand_landmarks:
        lh = np.array(
            [[lm.x, lm.y, lm.z]
             for lm in res.left_hand_landmarks.landmark],
            dtype=np.float32).flatten()         # 21 * 3 = 63
    else:
        lh = np.zeros(63, dtype=np.float32)

    if res.right_hand_landmarks:
        rh = np.array(
            [[lm.x, lm.y, lm.z]
             for lm in res.right_hand_landmarks.landmark],
            dtype=np.float32).flatten()         # 21 * 3 = 63
    else:
        rh = np.zeros(63, dtype=np.float32)

    return np.concatenate([pose, lh, rh])       # 258


def process_clip(clip_folder, holistic):
    """Returns (30, 258) numpy array. Frames must be named frame_NN.jpg."""
    seq = np.zeros((NUM_FRAMES, 258), dtype=np.float32)
    for i in range(NUM_FRAMES):
        fp = os.path.join(clip_folder, f"frame_{i:02d}.jpg")
        if not os.path.isfile(fp):
            # Repeat the last good frame (or zero).
            continue
        img = cv2.imread(fp)
        if img is None:
            continue
        seq[i] = extract_landmarks(img, holistic)
    return seq


def main():
    if not os.path.isdir(FRAMES_DIR):
        print(f"Frames folder not found: {FRAMES_DIR}")
        print("Run scripts/01_extract_frames.py first.")
        sys.exit(1)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    words = sorted(os.listdir(FRAMES_DIR))
    print(f"Words to process: {len(words)}")

    with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1) as holistic:

        for word in tqdm(words, desc="Words"):
            in_word  = os.path.join(FRAMES_DIR, word)
            out_word = os.path.join(PROCESSED_DIR, word)
            os.makedirs(out_word, exist_ok=True)

            clips = sorted(os.listdir(in_word))
            for clip in clips:
                out_path = os.path.join(out_word, f"{clip}.npy")
                if os.path.isfile(out_path):
                    continue  # Skip already-processed clips (idempotent).

                clip_folder = os.path.join(in_word, clip)
                seq = process_clip(clip_folder, holistic)
                np.save(out_path, seq)

    # Quality report: how many fully-blank or low-detection clips?
    print("\nQuality check:")
    bad = 0
    total = 0
    for word in words:
        wp = os.path.join(PROCESSED_DIR, word)
        for npy in os.listdir(wp):
            arr = np.load(os.path.join(wp, npy))
            total += 1
            # If both hand sections (indices 132:258) are >80% zeros, flag.
            hands = arr[:, 132:]
            zero_frac = float(np.mean(hands == 0))
            if zero_frac > 0.8:
                bad += 1
    print(f"  Clips with >80% zero hand-landmarks: {bad} / {total} "
          f"({100*bad/max(1,total):.1f}%)")
    print("  (High zero-fraction clips may need recording fixes.)")


if __name__ == "__main__":
    main()
