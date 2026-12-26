"""Can the system tell when its pose estimate is wrong?

    python scripts/trust_signals.py --speedplus ~/Downloads/speedplusv2

Thresholds come from ROE1 synthetic. ROE2 lightbox is the main test.
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clean_baseline import DATA
from train_speedplus import CHECKPOINT, SpeedPlus
from src.datasets.preprocessing import eval_transform, train_transform
from src.datasets.shirt_dataset import LetterboxResize, SHIRTDataset
from src.models.pose_resnet import PoseResNet18

OUT = ROOT / "experiments" / "trust"
SETS = ["roe1_synthetic", "roe1_lightbox", "roe2_synthetic", "roe2_lightbox"]
CALIBRATION = "roe1_synthetic"
SIGNALS = ["copies", "dropout", "jump", "similar_image", "nearest_feature"]
SEED = 42


class WithCopies:
    """The clean image first, then altered copies (appearance changes only)."""

    def __init__(self, copies):
        self.copies = copies
        self.resize = LetterboxResize(224)
        self.clean = eval_transform()
        self.alter = train_transform()

    def __call__(self, image):
        small = self.resize(image)
        return torch.stack([self.clean(small)] + [self.alter(small) for _ in range(self.copies)])


def angle(a, b):
    """Angle in degrees between orientations; q and -q are the same orientation."""
    dot = (a * b).sum(-1).abs().clamp(max=1.0)
    return 2 * torch.acos(dot) * 180 / math.pi


def heads(model, features):
    return model.translation_head(features), F.normalize(model.rotation_head(features), dim=1)


@torch.no_grad()
def feature_bank(model, folder, device):
    data = SpeedPlus(folder, "train.json", eval_transform(), 16000)
    data.items = data.items[::4]
    features, quaternions = [], []
    for batch in DataLoader(data, batch_size=64):
        features.append(F.normalize(model.backbone(batch["image"].to(device)), dim=1).cpu())
        quaternions.append(batch["quaternion"])
    return torch.cat(features), torch.cat(quaternions)


@torch.no_grad()
def signals(model, name, bank, args, device):
    trajectory, domain = name.split("_")
    data = SHIRTDataset(DATA, trajectory, domain, transform=WithCopies(args.copies))
    bank_features, bank_quaternions = bank
    rows, previous = [], None
    for batch in DataLoader(data, batch_size=8):
        images = batch["image"]
        size, views = images.shape[:2]
        features = model.backbone(images.flatten(0, 1).to(device))
        t, q = heads(model, features)
        t, q = t.cpu().view(size, views, 3), q.cpu().view(size, views, 4)
        clean = features.view(size, views, -1)[:, 0]

        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.train()
        samples = torch.stack([heads(model, clean)[1].cpu() for _ in range(20)], dim=1)
        model.eval()

        unit = F.normalize(clean, dim=1).cpu()
        similarity = unit @ bank_features.T
        matched = (q[:, 0] @ bank_quaternions.T).abs().argmax(1)

        for i in range(size):
            predicted = q[i, 0]
            rows.append({
                "filename": batch["filename"][i],
                "rotation_error_deg": angle(predicted, batch["quaternion"][i]).item(),
                "translation_error_m": torch.linalg.norm(t[i, 0] - batch["translation"][i]).item(),
                "copies": angle(q[i, 1:], predicted).mean().item(),
                "dropout": angle(samples[i], predicted).mean().item(),
                "jump": 0.0 if previous is None else angle(predicted, previous).item(),
                "similar_image": 1 - similarity[i, matched[i]].item(),
                "nearest_feature": 1 - similarity[i].max().item(),
            })
            previous = predicted
        if len(rows) % 400 < size:
            print(f"  {name}: {len(rows)}/{len(data)}", flush=True)
    return rows


def column(rows, key):
    return np.array([r[key] for r in rows])


def auroc(score, failed):
    """1.0 = every failure scores above every success; 0.5 = no better than chance."""
    wrong, right = int(failed.sum()), int((~failed).sum())
    if wrong == 0 or right == 0:
        return float("nan")
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return (ranks[failed].sum() - wrong * (wrong + 1) / 2) / (wrong * right)


def milliseconds_per_image(model, args):
    """One image at a time on the CPU."""
    model = model.to("cpu").eval()
    one = torch.zeros(1, 3, 224, 224)
    many = torch.zeros(args.copies, 3, 224, 224)
    timings = {}
    with torch.no_grad():
        features = model.backbone(one)
        for name, work in [("pose only", lambda: heads(model, model.backbone(one))),
                           ("altered copies", lambda: heads(model, model.backbone(many))),
                           ("dropout", lambda: [heads(model, features) for _ in range(20)])]:
            work()
            start = time.perf_counter()
            for _ in range(20):
                work()
            timings[name] = (time.perf_counter() - start) / 20 * 1000
    return timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speedplus", required=True)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--copies", type=int, default=8)
    parser.add_argument("--failure-deg", type=float, default=30.0)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    OUT.mkdir(parents=True, exist_ok=True)

    model = PoseResNet18(pretrained=False)
    saved = torch.load(Path(args.checkpoint).expanduser(), map_location="cpu")
    model.load_state_dict(saved["model_state_dict"])
    model = model.to(device).eval()

    bank = feature_bank(model, args.speedplus, device)
    results = {name: signals(model, name, bank, args, device) for name in SETS}

    # Scales and thresholds use the calibration set only.
    calibration = results[CALIBRATION]
    good = column(calibration, "rotation_error_deg") <= args.failure_deg
    scale = {s: (column(calibration, s).mean(), column(calibration, s).std() + 1e-8)
             for s in SIGNALS}
    for rows in results.values():
        combined = np.mean([(column(rows, s) - scale[s][0]) / scale[s][1] for s in SIGNALS], axis=0)
        for row, value in zip(rows, combined):
            row["combined"] = float(value)
    names = SIGNALS + ["combined"]
    if not good.any():
        raise SystemExit("No good answers on the calibration set, so no threshold can be set.")
    threshold = {s: np.percentile(column(calibration, s)[good], 95) for s in names}

    table = [["set", "signal", "failure_rate", "auroc", "share_trusted",
              "failure_rate_when_trusted", "failures_caught"]]
    for name, rows in results.items():
        failed = column(rows, "rotation_error_deg") > args.failure_deg
        print(f"\n{name}: median rotation error {np.median(column(rows, 'rotation_error_deg')):.1f} deg, "
              f"{failed.mean():.0%} of frames fail")
        print(f"  {'signal':16s} {'AUROC':>6s} {'trusted':>8s} {'fail if trusted':>16s} {'caught':>7s}")
        for s in names:
            score = column(rows, s)
            trusted = score <= threshold[s]
            when_trusted = failed[trusted].mean() if trusted.any() else float("nan")
            caught = (~trusted)[failed].mean() if failed.any() else float("nan")
            area = auroc(score, failed)
            print(f"  {s:16s} {area:6.2f} {trusted.mean():8.0%} {when_trusted:16.0%} {caught:7.0%}")
            table.append([name, s, failed.mean(), area, trusted.mean(), when_trusted, caught])
        for row in rows:
            row["trusted"] = int(row["combined"] <= threshold["combined"])
        with open(OUT / f"signals_{name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    with open(OUT / "results.csv", "w", newline="") as f:
        csv.writer(f).writerows(table)

    test = results["roe2_lightbox"]
    failed = column(test, "rotation_error_deg") > args.failure_deg
    share = np.arange(1, len(test) + 1) / len(test)
    plt.figure(figsize=(8, 5))
    for s in names:
        order = np.argsort(column(test, s), kind="stable")
        plt.plot(share, np.cumsum(failed[order]) / np.arange(1, len(test) + 1), label=s)
    plt.axhline(failed.mean(), color="gray", linestyle=":", label="no warning")
    plt.xlabel("Share of frames kept (most trusted first)")
    plt.ylabel("Failure rate among kept frames")
    plt.title("ROE2 lightbox")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "risk_coverage_roe2_lightbox.png", dpi=150)

    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(column(test, "rotation_error_deg"), linewidth=0.8)
    axes[0].axhline(args.failure_deg, color="red", linestyle="--")
    axes[0].set_ylabel("Rotation error (deg)")
    axes[1].plot(column(test, "combined"), linewidth=0.8)
    axes[1].axhline(threshold["combined"], color="red", linestyle="--")
    axes[1].set_ylabel("Combined warning score")
    axes[1].set_xlabel("Frame")
    plt.tight_layout()
    plt.savefig(OUT / "timeline_roe2_lightbox.png", dpi=150)

    print("\nCPU time per image:", ", ".join(
        f"{k} {v:.0f} ms" for k, v in milliseconds_per_image(model, args).items()))
    print("Saved tables and plots in", OUT)


if __name__ == "__main__":
    main()
