"""
01_extract_frames.py
--------------------
Walk Dataset/word_XX_xxxx/*.mp4|*.MOV, uniformly sample 30 frames per clip,
save them as JPGs into frames/{word}/clip_YY/frame_ZZ.jpg.

Why uniform sampling: clips are 1–4 seconds long which means roughly
30–120 frames at 30 FPS. A fixed 30-frame output normalizes sequence
length for the LSTM.

Output structure:
    frames/
        qatal/
            clip_01/ frame_00.jpg ... frame_29.jpg
            clip_02/
            ...
        bamblast/
        ...
"""

import os
import sys
import re
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR  = os.path.join(PROJECT_ROOT, "Dataset")
FRAMES_DIR   = os.path.join(PROJECT_ROOT, "frames")
NUM_FRAMES   = 30
FRAME_SIZE   = None   # None = keep original size; or pass (W, H) to resize
JPG_QUALITY  = 92


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def word_from_folder(folder_name):
    """word_01_qatal -> 'qatal'  (lowercased)"""
    m = re.match(r"word_\d+_(.+)", folder_name, re.IGNORECASE)
    return m.group(1).lower() if m else folder_name.lower()


def clip_number(filename):
    """Qatal_07.MOV -> '07'  (used for clip folder naming)"""
    m = re.search(r"_(\d+)\.[A-Za-z0-9]+$", filename)
    return m.group(1).zfill(2) if m else "00"


def extract_uniform_frames(video_path, num_frames=30):
    """
    Open the video, count total frames, pick num_frames indices spread
    evenly over the full clip, and return a list of BGR frames in order.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return None

    if total < num_frames:
        # Very short clip — repeat-sample so we still produce num_frames.
        indices = np.linspace(0, total - 1, num_frames).astype(int)
    else:
        indices = np.linspace(0, total - 1, num_frames).astype(int)

    target = set(indices.tolist())
    captured = {}
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in target:
            captured[idx] = frame
        idx += 1
    cap.release()

    # Build the output in the correct order (re-using last available frame
    # for any indices we somehow missed at the end).
    last = None
    out = []
    for i in indices:
        if i in captured:
            last = captured[i]
        if last is None:
            # Should not happen if total >= 1
            return None
        out.append(last)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if not os.path.isdir(DATASET_DIR):
        print(f"Dataset not found: {DATASET_DIR}")
        sys.exit(1)

    os.makedirs(FRAMES_DIR, exist_ok=True)
    word_folders = sorted(
        [f for f in os.listdir(DATASET_DIR)
         if os.path.isdir(os.path.join(DATASET_DIR, f))
         and f.lower().startswith("word_")])

    print(f"Found {len(word_folders)} word folders in {DATASET_DIR}")
    print(f"Output: {FRAMES_DIR}")
    print(f"Frames per clip: {NUM_FRAMES}\n")

    total_clips = 0
    total_failed = 0

    for wf in tqdm(word_folders, desc="Words"):
        word = word_from_folder(wf)
        word_in_path  = os.path.join(DATASET_DIR, wf)
        word_out_path = os.path.join(FRAMES_DIR, word)
        os.makedirs(word_out_path, exist_ok=True)

        # Collect all videos for this word.
        # NOTE: On Windows, glob is case-insensitive, so *.mp4 and *.MP4
        # return the same files. We use a set() to dedupe (otherwise each
        # clip would be counted twice in the totals).
        videos = set()
        for ext in ("*.mp4", "*.MP4", "*.mov", "*.MOV"):
            for p in glob(os.path.join(word_in_path, ext)):
                videos.add(os.path.normcase(os.path.abspath(p)))
        videos = sorted(videos)

        for v in videos:
            cnum    = clip_number(os.path.basename(v))
            out_dir = os.path.join(word_out_path, f"clip_{cnum}")
            os.makedirs(out_dir, exist_ok=True)

            # Skip if already done (idempotent).
            if len(os.listdir(out_dir)) >= NUM_FRAMES:
                total_clips += 1
                continue

            frames = extract_uniform_frames(v, NUM_FRAMES)
            if frames is None:
                print(f"  Failed to read: {v}")
                total_failed += 1
                continue

            for j, f in enumerate(frames):
                if FRAME_SIZE is not None:
                    f = cv2.resize(f, FRAME_SIZE)
                cv2.imwrite(
                    os.path.join(out_dir, f"frame_{j:02d}.jpg"),
                    f, [int(cv2.IMWRITE_JPEG_QUALITY), JPG_QUALITY])
            total_clips += 1

    print(f"\nDone. Extracted frames for {total_clips} clips. "
          f"Failures: {total_failed}.")


if __name__ == "__main__":
    main()
