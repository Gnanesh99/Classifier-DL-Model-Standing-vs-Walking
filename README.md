# Standing vs Walking: activity recognition from ~100 images per class

**Author:** Gnanesh Gorle · AI/ML Intern assessment, EyeROV Technologies

A ResNet-18 classifier that labels every person in a video stream as **Standing (static)** or **Walking**.

| Leave-one-person-out test, 207 images | Mean accuracy |
|---|---|
| Baseline: one ordinary photo per sample | 64.5% |
| **Final: one motion image per sample** | **83.6%** (± 11.3 across people) |

Full video pipeline on a person never seen in training: **86.8%** of 584 labelled frames, macro F1 0.84
(always answering "standing" would score 76.5%).

## The idea

A single photo is ambiguous: someone frozen mid-step looks like someone standing. So each training image
stores a short piece of time. The same window is cropped at t−0.4 s, t−0.2 s and t, converted to grayscale,
and stacked as the R, G and B channels. A static person comes out grey; a walking person leaves coloured fringes.
It is still one ordinary 3-channel image, so an ImageNet-pretrained CNN can be fine-tuned on it.

![Top: photos. Bottom: the motion images the model sees](results/motion_encoding.jpg)

```
video -> YOLO11n person detection + ByteTrack IDs -> motion image per person
      -> ResNet-18 -> smoothing per track ID -> STANDING / WALKING
```

## Run it

```bash
pip install -r requirements.txt
python infer_video.py --source demo/unseen_person_1.mp4 --output out.mp4   # video file
python infer_video.py --source 0 --show                                    # webcam, q to quit
python infer_video.py --source rtsp://... --show                           # IP camera
```

The first run downloads the YOLO11n weights (5 MB). Finished results are in `demo/*_output.mp4`.

## Reproduce the training

The 207 images are included in `data/`, so the first step is optional.

```bash
git clone --depth 1 https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos gmdcsa24
python prepare_data.py --source gmdcsa24        # builds data/ and data_rgb/
python train.py --cv                            # leave-one-person-out, motion images
python train.py --cv --rgb --data data_rgb      # same test, photo baseline
python train.py --val-subject 3                 # trains models/best.pt (~90 s on a 2-core CPU)
python evaluate_video.py --source gmdcsa24 --subject 3
```

## Data

- Source: GMDCSA24 (Alam et al., 2024, MIT licence), indoor clips of 4 people with timestamped activity labels.
- 95 standing and 112 walking images, at most 28 per person per class, spread over many clips.
- Frames where the person was bending, crouching or mostly out of view were removed by eye before
  the reported experiments were run. The list and the rule are in `exclude.txt`.

## Training

- ImageNet-pretrained ResNet-18; `layer3`, `layer4` and a new 2-class head are trained, the rest is frozen.
- BatchNorm statistics stay fixed, because so few images cannot re-estimate them reliably.
- Class-weighted cross-entropy with label smoothing 0.1, AdamW, cosine schedule, 15 epochs.
- Augmentation: crop, flip, small rotation, brightness/contrast, random erasing, and time reversal (swap R and B).
  Hue and saturation jitter are off because colour carries the motion.

## Evaluation

Neighbouring video frames are nearly identical, so a random split would leak the same person and clip into
validation. Every score here is on a **person the model never saw**, with the number of epochs fixed in advance.

| Held-out person | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Photo baseline | 61.5% | 53.6% | 73.2% | 69.6% |
| Motion images | 89.7% | 66.1% | 82.1% | 96.4% |

The shipped model holds out S3 because that fold is closest to the average, not the best one.

The video score covers all labelled frames, including the bending frames removed from the training images:
standing precision 0.98 / recall 0.84, walking precision 0.65 / recall 0.96.
`demo/street_output.mp4` is a qualitative test on a different camera with several people (no labels, so no score).

## Limitations

- **Four people, indoors.** The spread between people (66% to 96%) shows more subjects are the main need.
- **Standing with large upper-body movement** (bending, taking off a shirt) is sometimes called walking.
- **Fixed camera assumed.** A moving camera colours the whole image; it would need stabilisation first.
- **About 0.4 s start-up**, plus a short delay after a change because of smoothing.
- **Speed:** about 9 FPS with one person and 4 FPS with many, on a 2-core CPU. Not measured on a GPU.

Next steps: more people and scenes, leg-focused crops or pose keypoints, camera-motion compensation, ONNX/TensorRT export.

## Files

`common.py` model, crops, transforms · `prepare_data.py` dataset · `train.py` training and cross-validation ·
`infer_video.py` video/webcam inference · `evaluate_video.py` pipeline score · `results/` reports and plots

Credits: GMDCSA24 (MIT); ResNet-18 weights from pytorch-image-models; YOLO11n by Ultralytics (AGPL-3.0, so a
commercial product needs their licence or another detector); street clip from OpenCV samples (`vtest.avi`).
