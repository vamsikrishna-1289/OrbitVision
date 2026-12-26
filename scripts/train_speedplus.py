"""Train on SPEED+ synthetic, choose on SPEED+ validation, test on all of SHIRT.

Run from the project folder:
    python scripts/train_speedplus.py --speedplus /path/to/speedplusv2
Options: --train-images 0 uses every training image; --test-only reuses the saved model.
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clean_baseline import DATA, evaluate, summary
from src.datasets.preprocessing import eval_transform, train_transform
from src.datasets.shirt_dataset import LetterboxResize, SHIRTDataset
from src.losses.pose_loss import PoseLoss
from src.models.pose_resnet import PoseResNet18

OUT = ROOT / "experiments" / "speedplus_baseline"
CHECKPOINT = OUT / "best_model.pth"
CACHE = ROOT / "cache" / "speedplus_224"
BATCH, LR, SEED = 32, 1e-4, 42


class SpeedPlus(Dataset):
    """SPEED+ synthetic images, resized once and cached so later epochs load quickly."""

    def __init__(self, folder, labels, transform, limit):
        synthetic = Path(folder).expanduser() / "synthetic"
        if not (synthetic / labels).exists():
            raise SystemExit(f"Not found: {synthetic / labels}\nCheck the --speedplus path.")
        self.items = json.loads((synthetic / labels).read_text())
        if 0 < limit < len(self.items):
            self.items = random.Random(SEED).sample(self.items, limit)
        self.transform = transform
        CACHE.mkdir(parents=True, exist_ok=True)
        missing = [i["filename"] for i in self.items if not (CACHE / i["filename"]).exists()]
        print(f"{labels}: {len(self.items)} images, {len(missing)} to prepare", flush=True)
        resize = LetterboxResize(224)
        for n, name in enumerate(missing, 1):
            with Image.open(synthetic / "images" / name) as image:
                resize(image.convert("RGB")).save(CACHE / f"tmp_{name}", quality=95)
            (CACHE / f"tmp_{name}").rename(CACHE / name)
            if n % 1000 == 0:
                print(f"  prepared {n}/{len(missing)}", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        image = Image.open(CACHE / item["filename"]).convert("RGB")
        quaternion = torch.tensor(item["q_vbs2tango_true"], dtype=torch.float32)
        return {
            "image": self.transform(image),
            "translation": torch.tensor(item["r_Vo2To_vbs_true"], dtype=torch.float32),
            "quaternion": F.normalize(quaternion, dim=0),
            "filename": item["filename"],
        }


def save_errors(name, rows):
    print(f"{name}: {summary(rows)}", flush=True)
    with open(OUT / f"errors_{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "translation_error", "rotation_error_deg"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speedplus", required=True)
    parser.add_argument("--train-images", type=int, default=16000)
    parser.add_argument("--val-images", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    OUT.mkdir(parents=True, exist_ok=True)

    val = DataLoader(SpeedPlus(args.speedplus, "validation.json", eval_transform(), args.val_images),
                     batch_size=BATCH)
    model = PoseResNet18(pretrained=True).to(device)

    if not args.test_only:
        train = DataLoader(SpeedPlus(args.speedplus, "train.json", train_transform(), args.train_images),
                           batch_size=BATCH, shuffle=True, drop_last=True)
        criterion = PoseLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        best = float("inf")
        for epoch in range(1, args.epochs + 1):
            start = time.time()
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
            print(f"epoch {epoch:2d} | train loss {total / len(train):.4f} | val {summary(rows)} "
                  f"| {time.time() - start:.0f} s", flush=True)
            if score < best:
                best = score
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, CHECKPOINT)

    saved = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(saved["model_state_dict"])
    print(f"\nSaved model from epoch {saved['epoch']}")
    save_errors("speedplus_validation", evaluate(model, val, device))
    for trajectory in ["roe1", "roe2"]:
        for domain in ["synthetic", "lightbox"]:
            data = SHIRTDataset(DATA, trajectory, domain, transform=eval_transform())
            save_errors(f"{trajectory}_{domain}",
                        evaluate(model, DataLoader(data, batch_size=BATCH), device))


if __name__ == "__main__":
    main()
