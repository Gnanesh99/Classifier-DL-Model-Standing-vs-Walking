"""Build the ~100 images/class dataset from the GMDCSA24 videos.

git clone --depth 1 https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos gmdcsa24
python prepare_data.py --source gmdcsa24

Reads the "Standing[a to b]; Walking[c to d]" annotations, takes well-spaced frames from
those intervals, detects the person and saves two versions of every sample:
  data/<class>/S<subject>_<clip>_<ms>.jpg      motion image (used by the final model)
  data_rgb/<class>/S<subject>_<clip>_<ms>.jpg  plain photo crop (used by the baseline)
"""
import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import CLASSES, DETECTOR, OFFSETS, crop_person, motion_image

SEGMENT = re.compile(r"(Standing|Walking)\s*\[([^\]]*)")
SPAN = re.compile(r"([\d.]+)\s*to\s*([\d.]+)")
SKIP = "Exercising"  # stretching / push-ups are neither class


def candidates(source, trim, step):
    """Yield (class, subject, clip id, video path, time) at regular steps inside labelled intervals."""
    for subject in range(1, 5):
        for kind in ("ADL", "Fall"):
            folder = source / f"Subject {subject}"
            for line in (folder / f"{kind}.csv").read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
                name = line.split(",")[0].strip()
                if not name.endswith(".mp4") or SKIP in line:
                    continue
                for label, body in SEGMENT.findall(line):
                    for a, b in SPAN.findall(body):
                        t, end = float(a) + max(OFFSETS), float(b) - trim  # all 3 moments inside
                        while t <= end:
                            yield label.lower(), subject, f"{kind}{name[:-4]}", folder / kind / name, t
                            t += step


def pick(items, n, rng):
    """Round-robin over clips so that no single clip dominates."""
    by_clip = defaultdict(list)
    for it in items:
        by_clip[it[2]].append(it)
    for v in by_clip.values():
        rng.shuffle(v)
    order = []
    while any(by_clip.values()):
        for clip in sorted(by_clip):
            if by_clip[clip]:
                order.append(by_clip[clip].pop())
    return order


def read_frame(path, t):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--per-subject", type=int, default=28, help="max images per class per subject")
    ap.add_argument("--exclude", type=Path, default=Path("exclude.txt"), help="mislabelled crops found by eye")
    args = ap.parse_args()

    rng = random.Random(0)
    excluded = defaultdict(list)
    for line in args.exclude.read_text().splitlines() if args.exclude.exists() else []:
        if line.strip() and not line.startswith("#"):
            cls, prefix = line.split()
            excluded[cls].append(prefix)
    groups = defaultdict(list)
    for c in candidates(args.source, trim=0.2, step=0.2):
        groups[c[0], c[1]].append(c)

    detector = YOLO(DETECTOR)
    outs = {"motion": Path("data"), "rgb": Path("data_rgb")}
    for out in outs.values():
        if out.exists():
            shutil.rmtree(out)
        for label in CLASSES:
            (out / label).mkdir(parents=True)
    for (label, subject), items in sorted(groups.items()):
        saved, clips = 0, set()
        for _, _, clip, path, t in pick(items, args.per_subject, rng):
            if saved == args.per_subject:
                break
            name = f"S{subject}_{clip}_{int(t * 1000):05d}.jpg"
            if name.startswith(tuple(excluded[label])):
                continue
            frames = [read_frame(path, t - dt) for dt in OFFSETS]
            if any(f is None for f in frames):
                continue
            frame = frames[-1]
            boxes = detector.predict(frame, classes=[0], conf=0.5, verbose=False)[0].boxes
            if len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            big = xyxy[((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])).argmax()]
            for kind, crop in (("motion", motion_image(frames, big)), ("rgb", crop_person(frame, big))):
                cv2.imwrite(str(outs[kind] / label / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
            clips.add(clip)
        print(f"S{subject} {label:9s} {saved:3d} images from {len(clips):2d} clips ({len(items)} candidates)")


if __name__ == "__main__":
    main()
