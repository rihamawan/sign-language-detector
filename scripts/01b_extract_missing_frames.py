"""
01b_extract_missing_frames.py
-----------------------------
Recovery script for clips that 01_extract_frames.py skipped because of
weird filenames (extra underscores, stray characters in the extension,
trailing dots, etc.).

Strategy:
    1. For every word folder in Dataset/, list every regular file.
    2. Filter to candidates that LOOK like videos:
         - the basename matches the convention "<Word>_<NN>.<ext>" loosely
         - OR the filename contains a sequence number like _01 / _02 ...
    3. Try OpenCV's VideoCapture on each candidate. If it opens and has
       frames, treat it as a real video and process it.
    4. Skip any clip that already has 30 frames in frames/{word}/clip_NN/.
    5. Print what it processed and what it could not process.

Run after `01_extract_frames.py` to fill in any holes.

    python scripts/01b_extract_missing_frames.py
"""

import os
import re
import sys
import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR  = os.path.join(PROJECT_ROOT, "Dataset")
FRAMES_DIR   = os.path.join(PROJECT_ROOT, "frames")
NUM_FRAMES   = 30
JPG_QUALITY  = 92


def word_from_folder(folder_name):
    """word_01_qatal -> 'qatal'"""
    m = re.match(r"word_\d+_(.+)", folder_name, re.IGNORECASE)
    return m.group(1).lower() if m else folder_name.lower()


def find_clip_number(filename):
    """
    Pull the FIRST sequence number we can find from the filename, even if
    the filename has weird trailing characters.

        Qatal_07.MOV       -> '07'
        Manakarna_05.MOV_  -> '05'
        Foo_3_extra.mp4    -> '03'
        bar11.mov          -> '11'   (last-resort fallback)
    """
    base = os.path.basename(filename)
    # Strip everything after the first whitespace, if any.
    base = base.split()[0] if base.split() else base

    # Look for _<digits> after an underscore.
    m = re.search(r"_(\d{1,3})(?:\D|$)", base)
    if m:
        return m.group(1).zfill(2)

    # Fallback: last group of digits anywhere in the basename.
    digits = re.findall(r"(\d{1,3})", base)
    if digits:
        return digits[-1].zfill(2)
    return None


def is_videoish(filename):
    """
    Loose 'looks like a video' check. We don't trust the extension because
    that's exactly the bug we're working around.
    """
    name = filename.lower()
    # Common signals: mp4 / mov / mkv / avi anywhere in the name.
    for token in (".mp4", ".mov", ".mkv", ".avi"):
        if token in name:
            return True
    return False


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

    last = None
    out = []
    for i in indices:
        if i in captured:
            last = captured[i]
        if last is None:
            return None
        out.append(last)
    return out


def main():
    if not os.path.isdir(DATASET_DIR):
        print(f"Dataset not found: {DATASET_DIR}")
        sys.exit(1)

    word_folders = sorted(
        [f for f in os.listdir(DATASET_DIR)
         if os.path.isdir(os.path.join(DATASET_DIR, f))
         and f.lower().startswith("word_")])

    print(f"Scanning {len(word_folders)} word folders for missing clips...\n")

    recovered = 0
    unreadable = []           # files that look like videos but can't be opened
    no_clip_num = []          # files where we couldn't parse a clip number

    for wf in tqdm(word_folders, desc="Words"):
        word = word_from_folder(wf)
        in_dir  = os.path.join(DATASET_DIR, wf)
        out_dir_word = os.path.join(FRAMES_DIR, word)
        os.makedirs(out_dir_word, exist_ok=True)

        # Existing clip ids for this word.
        existing = set()
        if os.path.isdir(out_dir_word):
            for d in os.listdir(out_dir_word):
                cp = os.path.join(out_dir_word, d)
                if (os.path.isdir(cp)
                        and len([f for f in os.listdir(cp)
                                 if f.lower().endswith(".jpg")]) >= NUM_FRAMES):
                    existing.add(d.replace("clip_", ""))

        # All files in the source word folder, deduplicated.
        files = sorted(set(os.listdir(in_dir)))
        for fname in files:
            full = os.path.join(in_dir, fname)
            if not os.path.isfile(full):
                continue
            if not is_videoish(fname):
                continue

            cnum = find_clip_number(fname)
            if cnum is None:
                no_clip_num.append(full)
                continue
            if cnum in existing:
                continue   # already extracted

            frames = extract_uniform_frames(full, NUM_FRAMES)
            if frames is None:
                unreadable.append(full)
                continue

            clip_out = os.path.join(out_dir_word, f"clip_{cnum}")
            os.makedirs(clip_out, exist_ok=True)
            for j, f in enumerate(frames):
                cv2.imwrite(os.path.join(clip_out, f"frame_{j:02d}.jpg"),
                            f, [int(cv2.IMWRITE_JPEG_QUALITY), JPG_QUALITY])
            recovered += 1
            print(f"  + recovered  {word}/clip_{cnum}   <- {fname}")
            existing.add(cnum)

    print(f"\n=== Recovery summary ===")
    print(f"  Recovered clips:    {recovered}")
    print(f"  Unreadable files:   {len(unreadable)}")
    print(f"  No clip number:     {len(no_clip_num)}")
    if unreadable:
        print("\nUnreadable (cv2 could not open):")
        for f in unreadable: print(f"  {f}")
    if no_clip_num:
        print("\nNo parseable clip number:")
        for f in no_clip_num: print(f"  {f}")


if __name__ == "__main__":
    main()
