"""How close is each ROE2 orientation to the nearest orientation seen in training?

    python scripts/coverage_check.py                        compares with ROE1
    python scripts/coverage_check.py /path/to/speedplusv2   also compares with SPEED+
"""
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1].parent / "shirtv1"


def quaternions(path):
    q = np.array([item["q_vbs2tango_true"] for item in json.loads(Path(path).read_text())])
    return q / np.linalg.norm(q, axis=1, keepdims=True)


test = quaternions(DATA / "roe2" / "roe2.json")
sets = {"ROE1": DATA / "roe1" / "roe1.json"}
if len(sys.argv) > 1:
    sets["SPEED+ train"] = Path(sys.argv[1]).expanduser() / "synthetic" / "train.json"

for name, path in sets.items():
    train = quaternions(path)
    # einsum avoids the Mac maths library that printed false warnings with "@".
    best = np.concatenate([np.abs(np.einsum("ik,jk->ij", test[i:i + 200], train)).max(axis=1)
                           for i in range(0, len(test), 200)])
    angle = np.degrees(2 * np.arccos(np.clip(best, 0, 1)))
    print(f"{name:13s} median nearest angle {np.median(angle):6.1f} deg | "
          f"ROE2 frames more than 30 deg away: {np.mean(angle > 30):.0%}")
