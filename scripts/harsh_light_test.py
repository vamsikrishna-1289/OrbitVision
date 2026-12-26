"""Test on SPEED+ lightbox and sunlamp images (harsh lighting). Run export_demo.py first.

    python scripts/harsh_light_test.py --speedplus ~/Downloads/speedplusv2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from export_demo import OUT, angle, load_trustnet, report
from src.datasets.shirt_dataset import LetterboxResize


class HarshLight(Dataset):
    def __init__(self, folder, limit):
        self.folder = folder
        self.transform = transforms.Compose([LetterboxResize(224), transforms.ToTensor()])
        for path in sorted(folder.glob("*.json")):
            items = json.loads(path.read_text())
            if items and {"q_vbs2tango_true", "r_Vo2To_vbs_true"} <= set(items[0]):
                self.items = items[::max(1, len(items) // limit)][:limit] if limit else items
                return
        raise SystemExit(f"No file with pose labels in {folder}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        with Image.open(self.folder / "images" / item["filename"]) as image:
            tensor = self.transform(image.convert("RGB"))
        q = torch.tensor(item["q_vbs2tango_true"], dtype=torch.float32)
        t = torch.tensor(item["r_Vo2To_vbs_true"], dtype=torch.float32)
        return tensor, t, q / q.norm()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speedplus", required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 uses every image")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    net, calibration = load_trustnet(device)
    no_previous = torch.zeros(4, device=device)   # these images are not a sequence
    summaries = []
    for domain in ["lightbox", "sunlamp"]:
        data = HarshLight(Path(args.speedplus).expanduser() / domain, args.limit)
        errors, translation, scores = [], [], []
        with torch.no_grad():
            for n, (image, t, q) in enumerate(DataLoader(data, batch_size=1, num_workers=2), 1):
                pred_t, pred_q, _, score = net(image.to(device), no_previous)
                errors.append(angle(pred_q.cpu(), q[0]).item())
                translation.append(torch.linalg.norm(pred_t.cpu() - t[0]).item())
                scores.append(score.item())
                if n % 500 == 0:
                    print(f"  {domain}: {n}/{len(data)}", flush=True)
        result = report(f"speedplus_{domain}", np.array(errors), np.array(scores),
                        calibration["threshold"], calibration["failure_deg"])
        result["median_translation_error_m"] = float(np.median(translation))
        print(f"  median translation error {np.median(translation):.3f} m")
        summaries.append(result)
    (OUT / "harsh_light.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
