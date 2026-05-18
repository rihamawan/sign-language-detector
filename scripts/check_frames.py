"""
check_frames.py
---------------
Audit the frames/ folder produced by 01_extract_frames.py.

Reports:
    - Total word folders
    - Per-word clip counts (flagged if != 21)
    - Per-clip frame counts (flagged if != 30)
    - List of words missing one or more clips
    - List of clips with the wrong frame count

Run from project root:
    python scripts/check_frames.py
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES_DIR   = os.path.join(PROJECT_ROOT, "frames")
EXPECTED_CLIPS_PER_WORD = 21
EXPECTED_FRAMES_PER_CLIP = 30


def main():
    if not os.path.isdir(FRAMES_DIR):
        print(f"frames/ folder not found at {FRAMES_DIR}")
        return

    words = sorted(os.listdir(FRAMES_DIR))
    print(f"Found {len(words)} word folders in {FRAMES_DIR}\n")

    total_clips = 0
    bad_words = []          # words missing one or more clips
    bad_clips = []          # clips with wrong frame count

    print(f"{'WORD':<20s}  clips  status")
    print("-" * 50)
    for word in words:
        wp = os.path.join(FRAMES_DIR, word)
        if not os.path.isdir(wp):
            continue
        clips = sorted([d for d in os.listdir(wp)
                        if os.path.isdir(os.path.join(wp, d))])
        n = len(clips)
        total_clips += n

        status = "OK" if n == EXPECTED_CLIPS_PER_WORD else f"MISSING {EXPECTED_CLIPS_PER_WORD - n}"
        if n != EXPECTED_CLIPS_PER_WORD:
            bad_words.append((word, n, clips))
        print(f"  {word:<18s}  {n:>4d}   {status}")

        # Check frame counts inside each clip.
        for clip in clips:
            cp = os.path.join(wp, clip)
            n_frames = len([f for f in os.listdir(cp)
                            if f.lower().endswith(".jpg")])
            if n_frames != EXPECTED_FRAMES_PER_CLIP:
                bad_clips.append((word, clip, n_frames))

    print("-" * 50)
    print(f"  Total clip folders: {total_clips}")
    print(f"  Expected:           {len(words) * EXPECTED_CLIPS_PER_WORD}\n")

    if bad_words:
        print(f"=== Words missing clips ({len(bad_words)}) ===")
        for word, n, clips in bad_words:
            present_ids = sorted(c.replace("clip_", "") for c in clips)
            expected_ids = [f"{i:02d}" for i in range(1, EXPECTED_CLIPS_PER_WORD + 1)]
            missing_ids = [eid for eid in expected_ids if eid not in present_ids]
            print(f"  {word:<18s}  has {n}/{EXPECTED_CLIPS_PER_WORD}  "
                  f"missing clip ids: {missing_ids}")
    else:
        print("All words have the expected number of clips.")

    if bad_clips:
        print(f"\n=== Clips with wrong frame count ({len(bad_clips)}) ===")
        for word, clip, n in bad_clips:
            print(f"  {word}/{clip}: {n} frames (expected {EXPECTED_FRAMES_PER_CLIP})")
    else:
        print("\nAll clips have the expected number of frames.")


if __name__ == "__main__":
    main()
