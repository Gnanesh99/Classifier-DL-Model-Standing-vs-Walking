"""Shared pieces: classes, person cropping, preprocessing and the model."""
import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms

CLASSES = ["standing", "walking"]
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DETECTOR = "yolo11n.pt"  # downloaded automatically by ultralytics
# ImageNet weights (ResNet-18, "ResNet strikes back" recipe). Same layer names as torchvision.
BACKBONE_URL = ("https://github.com/huggingface/pytorch-image-models/releases/"
                "download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")


OFFSETS = (0.4, 0.2, 0.0)  # seconds before "now" that become the R, G and B channels


def motion_image(past_frames, xyxy):
    """Encode motion in one image: the SAME window cropped from 3 moments, one per colour channel.

    past_frames: [frame(t-0.4s), frame(t-0.2s), frame(t)], colour or grayscale. xyxy: person box at t.
    A static person comes out grey; a moving one leaves coloured fringes.
    """
    grays = [f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in past_frames]
    b, g, r = grays[2], grays[1], grays[0]
    return crop_person(cv2.merge([b, g, r]), xyxy, margin=0.20)


def crop_person(frame, xyxy, margin=0.20):
    """Cut out a person box plus a margin and pad it to a square (keeps body proportions)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(float, xyxy)
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    top, left = (side - ch) // 2, (side - cw) // 2
    square = cv2.copyMakeBorder(crop, top, side - ch - top, left, side - cw - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return cv2.resize(square, (256, 256), interpolation=cv2.INTER_AREA)


eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])



def reverse_time(img):
    """Swap the R and B channels = play the motion backwards. The label does not change."""
    from PIL import Image
    return Image.merge("RGB", img.split()[::-1]) if torch.rand(1) < 0.5 else img


def make_train_tf(motion=True):
    # Hue/saturation/grayscale jitter would destroy the motion colours, so only the RGB baseline gets it.
    colour = ([transforms.Lambda(reverse_time), transforms.ColorJitter(0.4, 0.4)] if motion else
              [transforms.ColorJitter(0.4, 0.4, 0.3, 0.05), transforms.RandomGrayscale(0.2)])
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8, fill=114),
        *colour,
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])


def build_model(pretrained=True):
    """ResNet-18; only layer3, layer4 and the new 2-class head are trainable."""
    model = models.resnet18(weights=None)
    if pretrained:
        state = torch.hub.load_state_dict_from_url(BACKBONE_URL, map_location="cpu")
        model.load_state_dict(state)
    model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.fc.in_features, len(CLASSES)))
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(("layer3", "layer4", "fc"))
    return model


def set_train_mode(model):
    """Train mode, but keep BatchNorm on ImageNet statistics: 150 images is too few to re-estimate them."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def to_batch(crops_bgr):
    from PIL import Image
    return torch.stack([eval_tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops_bgr])
