"""Train on ROE1 synthetic, select on ROE2 synthetic, test once on ROE2 lightbox.

Run from the project folder:  python scripts/clean_baseline.py
"""
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.preprocessing import eval_transform, train_transform
from src.datasets.shirt_dataset import SHIRTDataset
from src.losses.pose_loss import PoseLoss
from src.models.pose_resnet import PoseResNet18

DATA = ROOT.parent / "shirtv1"
OUT = ROOT / "experiments" / "clean_baseline"
CHECKPOINT = OUT / "best_model.pth"
EPOCHS, BATCH, LR, SEED = 30, 16, 1e-4, 42


def loader(trajectory, domain, transform, shuffle=False):
    data = SHIRTDataset(DATA, trajectory, domain, transform=transform)
    return DataLoader(data, batch_size=BATCH, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, data, device):
    """Return one (filename, translation error, rotation error in degrees) per image."""
    model.eval()
    rows = []
    for batch in data:
        out = model(batch["image"].to(device))
        t = out["translation"].cpu()
        q = out["quaternion"].cpu()
        t_err = torch.linalg.norm(t - batch["translation"], dim=1)
        dot = (q * batch["quaternion"]).sum(1).abs().clamp(max=1.0)
        r_err = 2 * torch.acos(dot) * 180 / math.pi
        rows += zip(batch["filename"], t_err.tolist(), r_err.tolist())
    return rows


def summary(rows):
    t = np.array([r[1] for r in rows])
    q = np.array([r[2] for r in rows])
    return (f"translation median {np.median(t):.3f} / mean {t.mean():.3f} | "
            f"rotation median {np.median(q):.2f} / mean {q.mean():.2f} deg")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    OUT.mkdir(parents=True, exist_ok=True)

    train = loader("roe1", "synthetic", train_transform(), shuffle=True)
    val = loader("roe2", "synthetic", eval_transform())

    model = PoseResNet18(pretrained=True).to(device)
    criterion = PoseLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    best = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch in train:
            out = model(batch["image"].to(device))
            loss = criterion(out["translation"], out["quaternion"],
                             batch["translation"].to(device),
                             batch["quaternion"].to(device))["total"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item()
        scheduler.step()

        rows = evaluate(model, val, device)
        score = np.mean([r[1] + math.radians(r[2]) for r in rows])
        print(f"epoch {epoch:2d} | train loss {total / len(train):.4f} | val {summary(rows)}")
        if score < best:
            best = score
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, CHECKPOINT)

    model.load_state_dict(torch.load(CHECKPOINT, map_location=device)["model_state_dict"])
    for trajectory, domain in [("roe2", "synthetic"), ("roe2", "lightbox")]:
        rows = evaluate(model, loader(trajectory, domain, eval_transform()), device)
        print(f"FINAL {trajectory} {domain}: {summary(rows)}")
        with open(OUT / f"errors_{trajectory}_{domain}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "translation_error", "rotation_error_deg"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
