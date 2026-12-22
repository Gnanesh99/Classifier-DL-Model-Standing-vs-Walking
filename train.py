"""Train and evaluate the standing/walking classifier.

python train.py --cv            # 4-fold leave-one-person-out: the honest accuracy estimate
python train.py --cv --rgb --data data_rgb   # same test for the plain-photo baseline
python train.py --val-subject 3 # train the shipped model (validated on one unseen person)
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset

from common import CLASSES, build_model, eval_tf, make_train_tf, set_train_mode


class Crops(Dataset):
    def __init__(self, files, tf):
        self.items = [(Image.open(f).convert("RGB"), CLASSES.index(f.parent.name)) for f in files]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, y = self.items[i]
        return self.tf(img), y


def subject_of(f):
    return int(f.name[1])


def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(model(x.to(device)).softmax(1).cpu())
            ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def run(files, val_subject, args, device):
    """Train on every subject except val_subject. The epoch count is fixed in advance,
    so the held-out person is never used to pick the best epoch."""
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    train_files = [f for f in files if subject_of(f) != val_subject]
    val_files = [f for f in files if subject_of(f) == val_subject]
    train_dl = DataLoader(Crops(train_files, make_train_tf(motion=not args.rgb)), batch_size=16, shuffle=True, drop_last=True)
    val_dl = DataLoader(Crops(val_files, eval_tf), batch_size=32)

    model = build_model(pretrained=not args.scratch).to(device)
    if args.scratch:
        for p in model.parameters():
            p.requires_grad = True
    counts = np.bincount([CLASSES.index(f.parent.name) for f in train_files], minlength=2)
    weight = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
    head = [p for n, p in model.named_parameters() if n.startswith("fc")]
    body = [p for n, p in model.named_parameters() if not n.startswith("fc") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": head, "lr": 1e-3}, {"params": body, "lr": 1e-3 if args.scratch else 1e-4}],
                            weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(train_dl))

    history = []
    for epoch in range(args.epochs):
        model.train() if args.scratch else set_train_mode(model)
        loss_sum = correct = n = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        p, y = predict(model, val_dl, device)
        val_loss = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1)).mean())
        history.append(dict(train_loss=loss_sum / n, train_acc=correct / n,
                            val_loss=val_loss, val_acc=float((p.argmax(1) == y).mean())))
        print(f"  epoch {epoch + 1:2d}/{args.epochs}  train loss {loss_sum / n:.3f} acc {correct / n:.3f}"
              f"  |  val loss {val_loss:.3f} acc {history[-1]['val_acc']:.3f}", flush=True)
    return model, history, p, y, val_files


def plot_confusion(y, pred, path, title):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="Actual", title=title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, key in zip(axes, ("loss", "acc")):
        for split in ("train", "val"):
            ax.plot(range(1, len(history) + 1), [h[f"{split}_{key}"] for h in history], label=split)
        ax.set(xlabel="Epoch", title={"loss": "Loss", "acc": "Accuracy"}[key]); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--cv", action="store_true", help="leave-one-person-out cross-validation")
    ap.add_argument("--val-subject", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scratch", action="store_true", help="ablation: no ImageNet weights")
    ap.add_argument("--rgb", action="store_true", help="baseline: plain single photos (use with --data data_rgb)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(args.data.glob("*/*.jpg"))
    Path("results").mkdir(exist_ok=True); Path("models").mkdir(exist_ok=True)
    print(f"{len(files)} images on {device}")

    if args.cv:
        tag = "cv" + ("_rgb" if args.rgb else "") + ("_scratch" if args.scratch else "")
        ys, preds, folds = [], [], {}
        for s in sorted({subject_of(f) for f in files}):
            print(f"Held-out person: S{s}")
            _, _, p, y, _ = run(files, s, args, device)
            ys.append(y); preds.append(p.argmax(1)); folds[f"S{s}"] = float((p.argmax(1) == y).mean())
        y, pred = np.concatenate(ys), np.concatenate(preds)
        report = classification_report(y, pred, target_names=CLASSES, digits=3)
        accs = list(folds.values())
        text = (f"Per held-out person accuracy: {json.dumps({k: round(v, 3) for k, v in folds.items()})}\n"
                f"Mean {np.mean(accs):.3f} +/- {np.std(accs):.3f}\n\n{report}")
        print(text); Path(f"results/{tag}_report.txt").write_text(text)
        plot_confusion(y, pred, f"results/{tag}_confusion.png", "Leave-one-person-out")
    else:
        t0 = time.time()
        model, history, p, y, val_files = run(files, args.val_subject, args, device)
        report = classification_report(y, p.argmax(1), target_names=CLASSES, digits=3)
        wrong = [f"{f.name} actual={CLASSES[a]} predicted={CLASSES[b.argmax()]} p={b.max():.2f}"
                 for f, a, b in zip(val_files, y, p) if b.argmax() != a]
        text = f"Validation person: S{args.val_subject}\n{report}\nMistakes:\n" + "\n".join(wrong)
        print(text); Path("results/val_report.txt").write_text(text)
        plot_curves(history, "results/training_curves.png")
        plot_confusion(y, p.argmax(1), "results/val_confusion.png", f"Unseen person S{args.val_subject}")
        half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}  # 22 MB, not 45
        torch.save({"state_dict": half, "classes": CLASSES, "val_subject": args.val_subject},
                   "models/best.pt")
        print(f"Saved models/best.pt ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
