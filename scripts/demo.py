#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.models.pose_resnet import PoseResNet18


# ============================================================
# PATHS
# ============================================================

CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "domain_combined_training"
    / "checkpoints"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "domain_combined_training"
    / "results"
    / "demo"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# FIND IMAGE
# ============================================================

def resolve_image(path):

    path = Path(path).expanduser()

    if path.exists():
        return path

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG",
    ]

    for ext in extensions:

        candidate = path.with_suffix(ext)

        if candidate.exists():
            return candidate

    # Search dataset recursively
    dataset_root = PROJECT_ROOT.parent / "shirtv1"

    if dataset_root.exists():

        matches = []

        for ext in extensions:

            matches.extend(
                dataset_root.rglob(
                    path.stem + ext
                )
            )

        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"\nCould not find image:\n{path}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(device):

    print("=" * 70)
    print("LOADING FINAL SPACEPOSE-AI MODEL")
    print("=" * 70)

    print()
    print("Checkpoint:")
    print(CHECKPOINT)

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"\nCheckpoint not found:\n{CHECKPOINT}"
        )

    model = PoseResNet18(
        pretrained=False
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
    )

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint[
            "state_dict"
        ]

    else:

        state_dict = checkpoint

    cleaned = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned[key] = value

    model.load_state_dict(
        cleaned,
        strict=True,
    )

    model = model.to(device)
    model.eval()

    print()
    print("✓ Final model loaded")

    if isinstance(checkpoint, dict):

        print(
            f"Checkpoint epoch: "
            f"{checkpoint.get('epoch', 'unknown')}"
        )

    return model


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(image):

    transform = transforms.Compose(
        [
            transforms.Resize(
                (224, 224)
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )

    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    return tensor


# ============================================================
# MODEL OUTPUT
# ============================================================

def parse_output(output):

    if isinstance(output, dict):

        translation = None
        quaternion = None

        for key in [
            "translation",
            "predicted_translation",
            "trans",
        ]:

            if key in output:
                translation = output[key]
                break

        for key in [
            "quaternion",
            "predicted_quaternion",
            "rotation",
            "rot",
        ]:

            if key in output:
                quaternion = output[key]
                break

        if (
            translation is not None
            and quaternion is not None
        ):

            return (
                translation,
                quaternion,
            )

    if isinstance(output, (tuple, list)):

        if len(output) >= 2:

            return (
                output[0],
                output[1],
            )

    if torch.is_tensor(output):

        if (
            output.ndim == 2
            and output.shape[1] == 7
        ):

            return (
                output[:, :3],
                output[:, 3:7],
            )

    raise RuntimeError(
        "Unable to interpret model output."
    )


# ============================================================
# QUATERNION NORMALIZATION
# ============================================================

def normalize_quaternion(q):

    return F.normalize(
        q,
        p=2,
        dim=-1,
    )


# ============================================================
# QUATERNION → EULER
# ============================================================

def quaternion_to_euler(q):

    q = normalize_quaternion(q)

    x = q[..., 0]
    y = q[..., 1]
    z = q[..., 2]
    w = q[..., 3]

    # Roll
    sinr = 2 * (
        w * x + y * z
    )

    cosr = 1 - 2 * (
        x * x + y * y
    )

    roll = torch.atan2(
        sinr,
        cosr,
    )

    # Pitch
    sinp = 2 * (
        w * y - z * x
    )

    sinp = torch.clamp(
        sinp,
        -1.0,
        1.0,
    )

    pitch = torch.asin(
        sinp
    )

    # Yaw
    siny = 2 * (
        w * z + x * y
    )

    cosy = 1 - 2 * (
        y * y + z * z
    )

    yaw = torch.atan2(
        siny,
        cosy,
    )

    return torch.stack(
        [
            roll,
            pitch,
            yaw,
        ],
        dim=-1,
    ) * (
        180.0 / np.pi
    )


# ============================================================
# INFERENCE
# ============================================================

def predict(
    model,
    image_tensor,
    device,
):

    image_tensor = image_tensor.to(
        device
    )

    with torch.no_grad():

        output = model(
            image_tensor
        )

    (
        translation,
        quaternion,
    ) = parse_output(output)

    translation = (
        translation
        .detach()
        .float()
        .cpu()
    )

    quaternion = (
        quaternion
        .detach()
        .float()
        .cpu()
    )

    quaternion = normalize_quaternion(
        quaternion
    )

    euler = quaternion_to_euler(
        quaternion
    )

    return (
        translation[0],
        quaternion[0],
        euler[0],
    )


# ============================================================
# VISUALIZATION
# ============================================================

def create_visualization(
    image,
    translation,
    quaternion,
    euler,
    output_path,
):

    # --------------------------------------------------------
    # Resize image for display
    # --------------------------------------------------------

    max_width = 1400
    max_height = 900

    display = image.copy()

    display.thumbnail(
        (
            max_width,
            max_height,
        )
    )

    width, height = display.size

    # --------------------------------------------------------
    # Canvas
    # --------------------------------------------------------

    panel_height = 300

    canvas = Image.new(
        "RGB",
        (
            width,
            height + panel_height,
        ),
        "black",
    )

    canvas.paste(
        display,
        (0, 0),
    )

    draw = ImageDraw.Draw(
        canvas
    )

    # --------------------------------------------------------
    # Text
    # --------------------------------------------------------

    x = 30
    y = height + 20

    lines = [

        "SPACEPOSE-AI — 6-DOF POSE",

        "",

        (
            "Translation: "
            f"X={translation[0]:.4f}  "
            f"Y={translation[1]:.4f}  "
            f"Z={translation[2]:.4f}"
        ),

        (
            "Quaternion: "
            f"qx={quaternion[0]:.4f}  "
            f"qy={quaternion[1]:.4f}  "
            f"qz={quaternion[2]:.4f}  "
            f"qw={quaternion[3]:.4f}"
        ),

        (
            "Euler: "
            f"Roll={euler[0]:.2f}°  "
            f"Pitch={euler[1]:.2f}°  "
            f"Yaw={euler[2]:.2f}°"
        ),

        "",

        (
            "Translation magnitude: "
            f"{torch.linalg.norm(translation):.4f}"
        ),
    ]

    for line in lines:

        draw.text(
            (
                x,
                y,
            ),
            line,
            fill="white",
        )

        y += 35

    canvas.save(
        output_path,
        quality=95,
    )


# ============================================================
# SAVE JSON
# ============================================================

def save_json(
    image_path,
    translation,
    quaternion,
    euler,
    json_path,
):

    data = {

        "model": "SpacePose-AI",

        "checkpoint": str(
            CHECKPOINT
        ),

        "input_image": str(
            image_path
        ),

        "pose": {

            "translation": {

                "x": float(
                    translation[0]
                ),

                "y": float(
                    translation[1]
                ),

                "z": float(
                    translation[2]
                ),
            },

            "quaternion": {

                "qx": float(
                    quaternion[0]
                ),

                "qy": float(
                    quaternion[1]
                ),

                "qz": float(
                    quaternion[2]
                ),

                "qw": float(
                    quaternion[3]
                ),
            },

            "euler_degrees": {

                "roll": float(
                    euler[0]
                ),

                "pitch": float(
                    euler[1]
                ),

                "yaw": float(
                    euler[2]
                ),
            },
        },
    }

    with open(
        json_path,
        "w",
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "SpacePose-AI final "
            "end-to-end inference demo"
        )
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Input image path",
    )

    args = parser.parse_args()

    print()
    print("=" * 70)
    print("SPACEPOSE-AI")
    print("FINAL END-TO-END 6-DOF POSE DEMO")
    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print()
    print(
        f"Device: {device}"
    )

    # --------------------------------------------------------
    # Image
    # --------------------------------------------------------

    image_path = resolve_image(
        args.image
    )

    print()
    print(
        "Input image:"
    )

    print(image_path)

    image = Image.open(
        image_path
    ).convert("RGB")

    print(
        f"Image size: "
        f"{image.width} × "
        f"{image.height}"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = load_model(
        device
    )

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    image_tensor = preprocess(
        image
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("RUNNING FINAL INFERENCE")
    print("=" * 70)

    (
        translation,
        quaternion,
        euler,
    ) = predict(
        model,
        image_tensor,
        device,
    )

    # --------------------------------------------------------
    # Values
    # --------------------------------------------------------

    distance = torch.linalg.norm(
        translation
    ).item()

    print()
    print("=" * 70)
    print("PREDICTED 6-DOF POSE")
    print("=" * 70)

    print()
    print("Translation")
    print("-" * 40)

    print(
        f"X = {translation[0].item():.6f}"
    )

    print(
        f"Y = {translation[1].item():.6f}"
    )

    print(
        f"Z = {translation[2].item():.6f}"
    )

    print(
        f"Magnitude = {distance:.6f}"
    )

    print()
    print("Quaternion")
    print("-" * 40)

    print(
        f"qx = {quaternion[0].item():.6f}"
    )

    print(
        f"qy = {quaternion[1].item():.6f}"
    )

    print(
        f"qz = {quaternion[2].item():.6f}"
    )

    print(
        f"qw = {quaternion[3].item():.6f}"
    )

    print()
    print("Euler Angles")
    print("-" * 40)

    print(
        f"Roll  = {euler[0].item():.4f}°"
    )

    print(
        f"Pitch = {euler[1].item():.4f}°"
    )

    print(
        f"Yaw   = {euler[2].item():.4f}°"
    )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    stem = image_path.stem

    json_path = (
        OUTPUT_DIR
        / f"{stem}_pose.json"
    )

    visualization_path = (
        OUTPUT_DIR
        / f"{stem}_pose.jpg"
    )

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    save_json(
        image_path,
        translation,
        quaternion,
        euler,
        json_path,
    )

    # --------------------------------------------------------
    # Save visualization
    # --------------------------------------------------------

    create_visualization(
        image,
        translation,
        quaternion,
        euler,
        visualization_path,
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("OUTPUTS")
    print("=" * 70)

    print()
    print(
        f"JSON:\n{json_path}"
    )

    print()
    print(
        f"Visualization:\n"
        f"{visualization_path}"
    )

    print()
    print("=" * 70)
    print("✓ FINAL END-TO-END DEMO COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()