"""Build one model that returns the pose AND the warning score, and export it for the website and ROS 2.

    python scripts/export_demo.py --speedplus ~/Downloads/speedplusv2

Writes web/model.onnx, web/config.json, web/frames/ and experiments/export/.
"""
import argparse
import csv
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clean_baseline import DATA
from train_speedplus import CHECKPOINT, SpeedPlus
from src.datasets.preprocessing import MEAN, STD
from src.datasets.shirt_dataset import SHIRTDataset
from src.models.pose_resnet import PoseResNet18

OUT = ROOT / "experiments" / "export"
WEB = ROOT / "web"
SETS = ["roe1_synthetic", "roe1_lightbox", "roe2_synthetic", "roe2_lightbox"]
CALIBRATION = "roe1_synthetic"
SIGNALS = ["copies", "dropout", "jump", "similar_image", "nearest_feature"]
COPIES, PASSES, BANK, CLIP, SEED = 8, 20, 4000, 60, 42


def angle(a, b):
    dot = (a * b).sum(-1).abs().clamp(max=1.0)
    return 2 * torch.acos(dot) * 180 / math.pi


class TrustNet(nn.Module):
    """image: [1,3,224,224] in 0..1. previous: last quaternion, or zeros if there is none.

    The altered copies and dropout masks are fixed, so every run gives the same answer.
    """

    def __init__(self, model=None, bank_size=BANK):
        super().__init__()
        model = model or PoseResNet18(pretrained=False)
        self.backbone = model.backbone
        self.translation_head = model.translation_head
        self.rotation_in = model.rotation_head[0]
        self.rotation_out = model.rotation_head[3]
        g = torch.Generator().manual_seed(SEED)

        def uniform(low, high):
            return low + (high - low) * torch.rand(COPIES, 1, 1, 1, generator=g)

        x = torch.arange(5.0) - 2
        line = torch.exp(-x ** 2 / 2)
        line = line / line.sum()
        noise = torch.randn(COPIES, 1, 224, 224, generator=g)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer("brightness", uniform(0.5, 1.5))
        self.register_buffer("contrast", uniform(0.5, 1.5))
        self.register_buffer("blur", (torch.arange(COPIES) % 3 == 0).float().view(-1, 1, 1, 1))
        self.register_buffer("kernel", (line[:, None] * line[None]).repeat(3, 1, 1, 1))
        self.register_buffer("noise", noise * uniform(0.0, 0.05))
        self.register_buffer("masks", (torch.rand(PASSES, 256, generator=g) > 0.2).float() / 0.8)
        self.register_buffer("bank_features", torch.zeros(bank_size, 512))
        self.register_buffer("bank_quaternions", torch.zeros(bank_size, 4))
        self.register_buffer("signal_mean", torch.zeros(len(SIGNALS)))
        self.register_buffer("signal_std", torch.ones(len(SIGNALS)))

    def altered(self, image):
        x = (image * self.brightness).clamp(0, 1)
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).mean((2, 3), keepdim=True)
        x = (self.contrast * x + (1 - self.contrast) * gray).clamp(0, 1)
        soft = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), self.kernel, groups=3)
        x = soft * self.blur + x * (1 - self.blur)
        return (x + self.noise).clamp(0, 1)

    def forward(self, image, previous):
        views = torch.cat([image, self.altered(image)])
        features = self.backbone((views - self.mean) / self.std)
        translation = self.translation_head(features[0:1])[0]
        q = F.normalize(self.rotation_out(F.relu(self.rotation_in(features))), dim=1)
        best = q[0]

        copies = angle(q[1:], best).mean()
        hidden = F.relu(self.rotation_in(features[0:1]))
        samples = F.normalize(self.rotation_out(hidden * self.masks), dim=1)
        dropout = angle(samples, best).mean()

        similarity = (F.normalize(features[0:1], dim=1) @ self.bank_features.t())[0]
        match = (self.bank_quaternions @ best).abs().argmax()
        similar = 1 - similarity.index_select(0, match.view(1))[0]
        nearest = 1 - similarity.max()

        jump = torch.where(previous.norm() > 0.5, angle(best, previous), self.signal_mean[2])
        signals = torch.stack([copies, dropout, jump, similar, nearest])
        score = ((signals - self.signal_mean) / self.signal_std).mean()
        return translation, best, signals, score


def load_trustnet(device):
    path = OUT / "trustnet.pt"
    if not path.exists():
        raise SystemExit("Run scripts/export_demo.py first.")
    state = torch.load(path, map_location="cpu")
    net = TrustNet(bank_size=len(state["bank_features"]))
    net.load_state_dict(state)
    calibration = json.loads((OUT / "calibration.json").read_text())
    return net.to(device).eval(), calibration


@torch.no_grad()
def build(speedplus, checkpoint, device):
    model = PoseResNet18(pretrained=False)
    saved = torch.load(Path(checkpoint).expanduser(), map_location="cpu")
    model.load_state_dict(saved["model_state_dict"])
    model.eval().to(device)
    data = SpeedPlus(speedplus, "train.json", transforms.ToTensor(), BANK * 4)
    data.items = data.items[::4]
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    features, quaternions = [], []
    for batch in DataLoader(data, batch_size=64):
        out = model.backbone((batch["image"].to(device) - mean) / std)
        features.append(F.normalize(out, dim=1).cpu())
        quaternions.append(batch["quaternion"])
    net = TrustNet(model.cpu(), bank_size=len(data))
    net.bank_features.copy_(torch.cat(features))
    net.bank_quaternions.copy_(torch.cat(quaternions))
    return net.to(device).eval()


@torch.no_grad()
def run_sequence(net, name, device):
    trajectory, domain = name.split("_")
    data = SHIRTDataset(DATA, trajectory, domain)
    previous = torch.zeros(4, device=device)
    rows = []
    for n, batch in enumerate(DataLoader(data, batch_size=1, num_workers=2), 1):
        t, q, signals, _ = net(batch["image"].to(device), previous)
        previous = q
        rows.append({"filename": batch["filename"][0], "t": t.cpu(), "q": q.cpu(),
                     "true_t": batch["translation"][0], "true_q": batch["quaternion"][0],
                     "signals": signals.cpu().numpy()})
        if n % 400 == 0:
            print(f"  {name}: {n}/{len(data)}", flush=True)
    return rows


def auroc(score, failed):
    wrong, right = int(failed.sum()), int((~failed).sum())
    if wrong == 0 or right == 0:
        return float("nan")
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return (ranks[failed].sum() - wrong * (wrong + 1) / 2) / (wrong * right)


def report(name, errors, score, threshold, failure_deg):
    failed = errors > failure_deg
    trusted = score <= threshold
    result = {
        "set": name,
        "median_error_deg": float(np.median(errors)),
        "failure_rate": float(failed.mean()),
        "auroc": float(auroc(score, failed)),
        "trusted": float(trusted.mean()),
        "fail_if_trusted": float(failed[trusted].mean()) if trusted.any() else None,
        "caught": float((~trusted)[failed].mean()) if failed.any() else None,
    }
    if math.isnan(result["auroc"]):
        result["auroc"] = None
    print(f"{name}: " + ", ".join(f"{k} {v:.2f}" for k, v in result.items()
                                  if k != "set" and v is not None))
    return result


def representative_window(failed, length):
    """The clip whose failure rate is closest to the whole set's, so it is not cherry-picked."""
    length = min(length, len(failed))
    starts = range(0, len(failed) - length + 1, max(1, length // 2))
    start = min(starts, key=lambda s: abs(failed[s:s + length].mean() - failed.mean()))
    return start, length


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speedplus", required=True)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--failure-deg", type=float, default=30.0)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    OUT.mkdir(parents=True, exist_ok=True)
    (WEB / "frames").mkdir(parents=True, exist_ok=True)

    net = build(args.speedplus, args.checkpoint, device)
    results = {name: run_sequence(net, name, device) for name in SETS}

    errors = {name: np.array([angle(r["q"], r["true_q"]).item() for r in rows])
              for name, rows in results.items()}
    signals = {name: np.stack([r["signals"] for r in rows]) for name, rows in results.items()}

    # Scales and threshold come from the calibration set only.
    cal = signals[CALIBRATION]
    mean, std = cal.mean(0), cal.std(0) + 1e-8
    mean[2], std[2] = cal[1:, 2].mean(), cal[1:, 2].std() + 1e-8
    for s in signals.values():
        s[0, 2] = mean[2]
    scores = {name: ((s - mean) / std).mean(1) for name, s in signals.items()}
    good = errors[CALIBRATION] <= args.failure_deg
    if not good.any():
        raise SystemExit("No good answers on the calibration set, so no threshold can be set.")
    threshold = float(np.percentile(scores[CALIBRATION][good], 95))
    net.signal_mean.copy_(torch.tensor(mean))
    net.signal_std.copy_(torch.tensor(std))

    print("\nResults for the exported model:")
    summaries = [report(n, errors[n], scores[n], threshold, args.failure_deg) for n in SETS]

    for name, rows in results.items():
        with open(OUT / f"predictions_{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "tx", "ty", "tz", "qw", "qx", "qy", "qz",
                             "true_tx", "true_ty", "true_tz", "true_qw", "true_qx", "true_qy",
                             "true_qz", "rotation_error_deg", "score", "trusted"])
            for r, e, s in zip(rows, errors[name], scores[name]):
                writer.writerow([r["filename"], *r["t"].tolist(), *r["q"].tolist(),
                                 *r["true_t"].tolist(), *r["true_q"].tolist(),
                                 e, s, int(s <= threshold)])
    calibration = {"threshold": threshold, "failure_deg": args.failure_deg,
                   "signal_mean": mean.tolist(), "signal_std": std.tolist()}
    (OUT / "calibration.json").write_text(json.dumps(calibration, indent=2))
    torch.save(net.cpu().state_dict(), OUT / "trustnet.pt")

    # Sample clip for the website and ROS 2.
    data = SHIRTDataset(DATA, "roe2", "lightbox")
    start, length = representative_window(errors["roe2_lightbox"] > args.failure_deg, CLIP)
    for old in (WEB / "frames").glob("*"):
        old.unlink()
    frames = []
    for n, i in enumerate(range(start, start + length)):
        sample = data[i]
        transforms.ToPILImage()(sample["image"]).save(WEB / "frames" / f"{n:03d}.png")
        with Image.open(data.image_dir / sample["filename"]) as photo:
            photo.convert("RGB").resize((640, 400)).save(WEB / "frames" / f"{n:03d}.jpg", quality=85)
        frames.append({"name": f"{n:03d}", "t": sample["translation"].tolist(),
                       "q": sample["quaternion"].tolist()})
    config = {"threshold": threshold, "failure_deg": args.failure_deg,
              "results": summaries, "frames": frames}
    (WEB / "config.json").write_text(json.dumps(config))

    example = data[start]["image"][None]
    previous = torch.zeros(4)
    net.eval()
    warnings.filterwarnings("ignore")
    torch.onnx.export(net, (example, previous), str(WEB / "model.onnx"),
                      input_names=["image", "previous"],
                      output_names=["translation", "quaternion", "signals", "score"],
                      opset_version=17, dynamo=False)

    import onnxruntime as ort
    session = ort.InferenceSession(str(WEB / "model.onnx"), providers=["CPUExecutionProvider"])
    out = session.run(None, {"image": example.numpy(), "previous": previous.numpy()})
    with torch.no_grad():
        expected = net(example, previous)
    gap = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(out, expected))
    print(f"\nONNX vs PyTorch, largest difference: {gap:.5f} (should be below 0.1)")
    print(f"Sample clip: frames {start} to {start + length - 1} of ROE2 lightbox")
    print(f"Model file: {(WEB / 'model.onnx').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
