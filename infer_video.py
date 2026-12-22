"""Standing / walking recognition on a video file, webcam or RTSP stream.

python infer_video.py --source demo/input.mp4 --output out.mp4
python infer_video.py --source 0 --show                 # webcam, press q to quit
python infer_video.py --source rtsp://user:pass@ip/stream --show
"""
import argparse
import csv
import math
import time
from collections import deque

import cv2
import torch
from ultralytics import YOLO

from common import CLASSES, DETECTOR, OFFSETS, load_checkpoint, motion_image, to_batch

COLORS = {"standing": (255, 140, 0), "walking": (0, 200, 0), "...": (160, 160, 160)}  # BGR
WALK = CLASSES.index("walking")


class ActivityRecognizer:
    """detect + track people -> motion image per person -> ResNet-18 -> smooth per track ID."""

    def __init__(self, weights="models/best.pt", device=None, smooth=0.4):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _ = load_checkpoint(weights, self.device)
        self.detector = YOLO(DETECTOR)
        self.smooth = smooth       # seconds; time constant of the moving average
        self.history = deque()     # (time, gray frame)
        self.tracks = {}           # id -> dict(p, label, t)

    def _frames_at_offsets(self, t):
        """The buffered frames closest to t-0.4s, t-0.2s and t, or None while the buffer fills up."""
        if t - self.history[0][0] < max(OFFSETS) * 0.85:
            return None
        return [min(self.history, key=lambda h: abs(h[0] - (t - dt)))[1] for dt in OFFSETS]

    @torch.no_grad()
    def step(self, frame, t):
        """Process one BGR frame taken at time t (seconds). Returns [(id, box, label, p_walking)]."""
        self.history.append((t, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        while t - self.history[0][0] > max(OFFSETS) + 0.3:
            self.history.popleft()

        boxes = self.detector.track(frame, persist=True, classes=[0], conf=0.4, tracker="bytetrack.yaml",
                                    verbose=False, device=self.device)[0].boxes
        if boxes.id is None:
            return []
        xyxy, ids = boxes.xyxy.cpu().numpy(), boxes.id.int().tolist()
        past = self._frames_at_offsets(t)
        if past is None:
            return [(i, b, "...", None) for i, b in zip(ids, xyxy)]

        crops = [motion_image(past, b) for b in xyxy]
        probs = self.model(to_batch(crops).to(self.device)).softmax(1)[:, WALK].tolist()
        out = []
        for i, box, p in zip(ids, xyxy, probs):
            tr = self.tracks.get(i)
            if tr is None:
                tr = self.tracks[i] = {"p": p, "label": "walking" if p > 0.5 else "standing", "t": t}
            else:
                alpha = 1 - math.exp(-(t - tr["t"]) / self.smooth)
                tr["p"] += alpha * (p - tr["p"])
                tr["t"] = t
                # Hysteresis: only switch on clear evidence, so the label does not flicker around 0.5
                if tr["p"] > 0.6:
                    tr["label"] = "walking"
                elif tr["p"] < 0.4:
                    tr["label"] = "standing"
            out.append((i, box, tr["label"], tr["p"]))
        self.tracks = {k: v for k, v in self.tracks.items() if t - v["t"] < 2.0}
        return out


def draw(frame, people, fps_text=""):
    s = max(0.5, frame.shape[0] / 900)
    for i, (x1, y1, x2, y2), label, p in people:
        c = COLORS[label]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        score = None if p is None else (p if label == "walking" else 1 - p)
        conf = f" {100 * score:.0f}%" if score and score >= 0.5 else ""  # below 50% = hysteresis is holding the label
        text = f"#{i} {label.upper()}{conf}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, max(2, int(3 * s)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
        ty = max(y1, th + 12)
        cv2.rectangle(frame, (x1, ty - th - 12), (x1 + tw + 10, ty), c, -1)
        cv2.putText(frame, text, (x1 + 5, ty - 7), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 2, cv2.LINE_AA)
    if fps_text:
        cv2.putText(frame, fps_text, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video path, camera index or stream URL")
    ap.add_argument("--output", help="write an annotated .mp4")
    ap.add_argument("--csv", help="write one row per person per frame")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--max-fps", type=float, default=15, help="process at most this many frames per second of video")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    live = args.source.isdigit() or "://" in args.source
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if 1 < src_fps < 240 else 30.0
    stride = 1 if live else max(1, round(src_fps / args.max_fps))

    rec = ActivityRecognizer(args.weights)
    writer = None
    log = open(args.csv, "w", newline="") if args.csv else None
    rows = csv.writer(log) if log else None
    if rows:
        rows.writerow(["time_s", "track_id", "x1", "y1", "x2", "y2", "label", "p_walking"])
    n = done = 0
    start = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % stride:
                continue
            t = time.time() - start if live else (n - 1) / src_fps
            t0 = time.time()
            people = rec.step(frame, t)
            done += 1
            draw(frame, people, f"{1 / max(time.time() - t0, 1e-6):.0f} FPS ({rec.device})")
            if rows:
                for i, b, label, p in people:
                    rows.writerow([f"{t:.2f}", i, *[int(v) for v in b], label, "" if p is None else f"{p:.3f}"])
            if args.output:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                             args.max_fps if live else src_fps / stride, (w, h))
                writer.write(frame)
            if args.show:
                cv2.imshow("Standing / Walking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if log:
            log.close()
        if args.show:
            cv2.destroyAllWindows()
    print(f"Processed {done} frames in {time.time() - start:.1f}s ({done / (time.time() - start):.1f} FPS end to end)")


if __name__ == "__main__":
    main()
