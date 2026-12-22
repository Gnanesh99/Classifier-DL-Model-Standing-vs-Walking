"""Score the full video pipeline against the dataset's timestamps, on the person held out of training.

python evaluate_video.py --source gmdcsa24 --subject 3

Every labelled frame counts, including the bending / transition frames that were removed from the
training images, so this is a harder and more realistic number than image accuracy.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import classification_report

from common import CLASSES
from infer_video import ActivityRecognizer
from prepare_data import SEGMENT, SKIP, SPAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--subject", type=int, default=3)
    ap.add_argument("--fps", type=float, default=10)
    args = ap.parse_args()
    folder = args.source / f"Subject {args.subject}"
    truth, smooth, clips, missed = [], [], 0, 0
    for kind in ("ADL", "Fall"):
        for line in (folder / f"{kind}.csv").read_text(errors="ignore").splitlines()[1:]:
            name = line.split(",")[0].strip()
            spans = [(lab.lower(), float(a), float(b)) for lab, body in SEGMENT.findall(line)
                     for a, b in SPAN.findall(body) if float(b) > float(a)]
            if SKIP in line or not spans:
                continue
            clips += 1
            rec = ActivityRecognizer()
            cap = cv2.VideoCapture(str(folder / kind / name))
            fps = cap.get(cv2.CAP_PROP_FPS)
            stride, n, end = max(1, round(fps / args.fps)), 0, max(s[2] for s in spans)
            while True:
                ok, frame = cap.read()
                t = n / fps
                if not ok or t > end:
                    break
                n += 1
                if (n - 1) % stride:
                    continue
                people = rec.step(frame, t)
                label = next((lab for lab, a, b in spans if a + 0.4 <= t <= b), None)
                if label is None:
                    continue
                people = [p for p in people if p[3] is not None]
                if not people:
                    missed += 1
                    continue
                biggest = max(people, key=lambda p: (p[1][2] - p[1][0]) * (p[1][3] - p[1][1]))
                truth.append(CLASSES.index(label)); smooth.append(CLASSES.index(biggest[2]))
    truth, smooth = np.array(truth), np.array(smooth)
    text = (f"Person S{args.subject} (never seen in training): {clips} clips, {len(truth)} scored frames, "
            f"{missed} frames with no tracked person\n\n"
            + classification_report(truth, smooth, target_names=CLASSES, digits=3))
    print(text)
    Path("results/video_report.txt").write_text(text)


if __name__ == "__main__":
    main()
