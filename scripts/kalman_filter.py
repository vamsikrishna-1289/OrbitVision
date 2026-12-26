"""Smooth the estimates over time, leaning less on frames marked 'not trusted'. Run export_demo.py first.

    python scripts/kalman_filter.py

Position uses a constant-velocity Kalman filter. Rotation uses a simpler predict-and-correct
filter (not a full Kalman filter). The settings are fixed and were not tuned.
"""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "experiments" / "export"


def multiply(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])


def slerp(a, b, share):
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a + share * (b - a)
    else:
        theta = np.arccos(dot)
        out = (np.sin((1 - share) * theta) * a + np.sin(share * theta) * b) / np.sin(theta)
    return out / np.linalg.norm(out)


def smooth_position(measured, trusted):
    f = np.eye(6)
    f[:3, 3:] = np.eye(3)
    h = np.eye(3, 6)
    process = np.diag([1e-4] * 3 + [1e-6] * 3)
    state = np.r_[measured[0], np.zeros(3)]
    cov = np.eye(6)
    out = []
    for z, ok in zip(measured, trusted):
        state, cov = f @ state, f @ cov @ f.T + process
        noise = np.eye(3) * (0.1 if ok else 2.5)
        gain = cov @ h.T @ np.linalg.inv(h @ cov @ h.T + noise)
        state = state + gain @ (z - h @ state)
        cov = (np.eye(6) - gain @ h) @ cov
        out.append(state[:3].copy())
    return np.array(out)


def smooth_rotation(measured, trusted):
    estimate = measured[0]
    step = np.array([1.0, 0, 0, 0])
    out = []
    for z, ok in zip(measured, trusted):
        predicted = multiply(estimate, step)
        new = slerp(predicted, z, 0.3 if ok else 0.05)
        change = multiply(estimate * np.array([1, -1, -1, -1]), new)
        step = slerp(step, change, 0.1)
        estimate = new
        out.append(new)
    return np.array(out)


def degrees(a, b):
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(1)), 0, 1)))


def main():
    for name in ["roe1_lightbox", "roe2_synthetic", "roe2_lightbox"]:
        path = OUT / f"predictions_{name}.csv"
        if not path.exists():
            raise SystemExit("Run scripts/export_demo.py first.")
        rows = list(csv.DictReader(open(path)))

        def table(keys):
            return np.array([[float(r[k]) for k in keys] for r in rows])

        t, true_t = table(["tx", "ty", "tz"]), table(["true_tx", "true_ty", "true_tz"])
        q, true_q = table(["qw", "qx", "qy", "qz"]), table(["true_qw", "true_qx", "true_qy", "true_qz"])
        true_q /= np.linalg.norm(true_q, axis=1, keepdims=True)
        trusted = table(["trusted"])[:, 0] > 0.5
        print(f"\n{name}")
        for label, pos, rot in [("raw", t, q),
                                ("filtered", smooth_position(t, trusted), smooth_rotation(q, trusted))]:
            position = np.linalg.norm(pos - true_t, axis=1)
            rotation = degrees(rot, true_q)
            print(f"  {label:9s} position median {np.median(position):.3f} m | rotation median "
                  f"{np.median(rotation):6.2f} deg, mean {rotation.mean():6.2f} deg")


if __name__ == "__main__":
    main()
