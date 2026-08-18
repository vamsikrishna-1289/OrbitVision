#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT MODEL
# ============================================================

from src.models.pose_resnet import PoseResNet18


# ============================================================
# CONFIGURATION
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
    / "inference"
)


IMAGE_SIZE = 224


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
# IMAGE RESOLUTION
# ============================================================

def resolve_image_path(image_path):

    image_path = Path(image_path).expanduser()

    # --------------------------------------------------------
    # Exact path exists
    # --------------------------------------------------------

    if image_path.exists():
        return image_path

    # --------------------------------------------------------
    # Try alternative extensions
    # --------------------------------------------------------

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG",
    ]

    for ext in extensions:

        candidate = image_path.with_suffix(ext)

        if candidate.exists():
            return candidate

    # --------------------------------------------------------
    # Search by filename stem recursively
    # --------------------------------------------------------

    parent = image_path.parent
    stem = image_path.stem

    if parent.exists():

        matches = []

        for ext in extensions:

            matches.extend(parent.glob(stem + ext))

        if matches:
            return matches[0]

    # --------------------------------------------------------
    # Search entire dataset if possible
    # --------------------------------------------------------

    dataset_root = PROJECT_ROOT.parent / "shirtv1"

    if dataset_root.exists():

        matches = list(
            dataset_root.rglob(stem + ".*")
        )

        valid_matches = [
            p
            for p in matches
            if p.suffix.lower()
            in [".jpg", ".jpeg", ".png"]
        ]

        if valid_matches:
            return valid_matches[0]

    raise FileNotFoundError(
        f"\nImage could not be found.\n"
        f"Requested path:\n{image_path}\n\n"
        f"Tried extensions:\n"
        f"  .jpg\n"
        f"  .jpeg\n"
        f"  .png\n"
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(device):

    print("=" * 70)
    print("LOADING SPACEPOSE-AI MODEL")
    print("=" * 70)

    print()
    print("Checkpoint:")
    print(CHECKPOINT)

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"\nCheckpoint not found:\n{CHECKPOINT}"
        )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = PoseResNet18(
        pretrained=False
    )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
    )

    # --------------------------------------------------------
    # Support multiple checkpoint formats
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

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

    else:

        state_dict = checkpoint

    # --------------------------------------------------------
    # Remove possible "module." prefix
    # --------------------------------------------------------

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):

            key = key[len("module."):]

        cleaned_state_dict[key] = value

    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    model.load_state_dict(
        cleaned_state_dict,
        strict=True,
    )

    model = model.to(device)

    model.eval()

    print()
    print("✓ Model loaded")

    # --------------------------------------------------------
    # Epoch information
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        epoch = checkpoint.get(
            "epoch",
            "unknown",
        )

        print(
            f"Checkpoint epoch: {epoch}"
        )

    return model


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def create_transform():

    return transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE)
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


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path, device):

    print("=" * 70)
    print("LOADING IMAGE")
    print("=" * 70)

    print()
    print("Requested image:")
    print(image_path)

    # --------------------------------------------------------
    # Resolve actual file
    # --------------------------------------------------------

    actual_path = resolve_image_path(
        image_path
    )

    print()
    print("Resolved image:")
    print(actual_path)

    # --------------------------------------------------------
    # Open image
    # --------------------------------------------------------

    image = Image.open(
        actual_path
    ).convert("RGB")

    original_image = image.copy()

    # --------------------------------------------------------
    # Transform
    # --------------------------------------------------------

    transform = create_transform()

    image_tensor = transform(
        image
    )

    # --------------------------------------------------------
    # Add batch dimension
    # --------------------------------------------------------

    image_tensor = image_tensor.unsqueeze(
        0
    )

    image_tensor = image_tensor.to(
        device
    )

    print()
    print(
        f"Image size: "
        f"{original_image.size[0]} x "
        f"{original_image.size[1]}"
    )

    print(
        f"Tensor shape: "
        f"{tuple(image_tensor.shape)}"
    )

    return (
        original_image,
        image_tensor,
        actual_path,
    )


# ============================================================
# MODEL OUTPUT HANDLING
# ============================================================

def parse_model_output(output):

    # --------------------------------------------------------
    # Dictionary output
    # --------------------------------------------------------

    if isinstance(output, dict):

        translation = None
        quaternion = None

        # Common names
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

    # --------------------------------------------------------
    # Tuple/list output
    # --------------------------------------------------------

    if isinstance(output, (tuple, list)):

        if len(output) >= 2:

            return (
                output[0],
                output[1],
            )

    # --------------------------------------------------------
    # Tensor output
    # --------------------------------------------------------

    if torch.is_tensor(output):

        if output.ndim == 2:

            if output.shape[1] == 7:

                return (
                    output[:, :3],
                    output[:, 3:7],
                )

    raise RuntimeError(
        "\nUnable to interpret model output.\n"
        f"Output type: {type(output)}\n"
        f"Output: {output}"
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
# QUATERNION TO EULER
# ============================================================

def quaternion_to_euler(q):

    q = normalize_quaternion(q)

    x = q[..., 0]
    y = q[..., 1]
    z = q[..., 2]
    w = q[..., 3]

    # Roll
    sinr_cosp = (
        2.0 * (w * x + y * z)
    )

    cosr_cosp = (
        1.0
        - 2.0 * (x * x + y * y)
    )

    roll = torch.atan2(
        sinr_cosp,
        cosr_cosp,
    )

    # Pitch
    sinp = (
        2.0 * (w * y - z * x)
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
    siny_cosp = (
        2.0 * (w * z + x * y)
    )

    cosy_cosp = (
        1.0
        - 2.0 * (y * y + z * z)
    )

    yaw = torch.atan2(
        siny_cosp,
        cosy_cosp,
    )

    radians = torch.stack(
        [
            roll,
            pitch,
            yaw,
        ],
        dim=-1,
    )

    degrees = (
        radians
        * 180.0
        / np.pi
    )

    return degrees


# ============================================================
# INFERENCE
# ============================================================

def run_inference(
    model,
    image_tensor,
    device,
):

    print("=" * 70)
    print("RUNNING 6-DOF POSE INFERENCE")
    print("=" * 70)

    image_tensor = image_tensor.to(
        device
    )

    with torch.no_grad():

        output = model(
            image_tensor
        )

    (
        predicted_translation,
        predicted_quaternion,
    ) = parse_model_output(
        output
    )

    # --------------------------------------------------------
    # Ensure tensors
    # --------------------------------------------------------

    predicted_translation = (
        predicted_translation
        .detach()
        .float()
        .cpu()
    )

    predicted_quaternion = (
        predicted_quaternion
        .detach()
        .float()
        .cpu()
    )

    # --------------------------------------------------------
    # Normalize quaternion
    # --------------------------------------------------------

    predicted_quaternion = (
        normalize_quaternion(
            predicted_quaternion
        )
    )

    # --------------------------------------------------------
    # Euler angles
    # --------------------------------------------------------

    euler = quaternion_to_euler(
        predicted_quaternion
    )

    return (
        predicted_translation[0],
        predicted_quaternion[0],
        euler[0],
    )


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(
    translation,
    quaternion,
    euler,
):

    print()
    print("=" * 70)
    print("PREDICTED 6-DOF POSE")
    print("=" * 70)

    print()
    print("TRANSLATION")
    print("-" * 40)

    print(
        f"X: {translation[0].item():.6f}"
    )

    print(
        f"Y: {translation[1].item():.6f}"
    )

    print(
        f"Z: {translation[2].item():.6f}"
    )

    translation_distance = torch.linalg.norm(
        translation
    ).item()

    print(
        f"\nDistance: "
        f"{translation_distance:.6f}"
    )

    print()
    print("QUATERNION")
    print("-" * 40)

    print(
        f"qx: {quaternion[0].item():.6f}"
    )

    print(
        f"qy: {quaternion[1].item():.6f}"
    )

    print(
        f"qz: {quaternion[2].item():.6f}"
    )

    print(
        f"qw: {quaternion[3].item():.6f}"
    )

    print()
    print("EULER ANGLES")
    print("-" * 40)

    print(
        f"Roll : {euler[0].item():.4f}°"
    )

    print(
        f"Pitch: {euler[1].item():.4f}°"
    )

    print(
        f"Yaw  : {euler[2].item():.4f}°"
    )

    print()
    print("=" * 70)


# ============================================================
# SAVE JSON
# ============================================================

def save_results(
    image_path,
    translation,
    quaternion,
    euler,
):

    import json

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / "latest_inference.json"
    )

    results = {

        "image": str(
            image_path
        ),

        "translation": {
            "x": float(
                translation[0].item()
            ),
            "y": float(
                translation[1].item()
            ),
            "z": float(
                translation[2].item()
            ),
        },

        "quaternion": {
            "qx": float(
                quaternion[0].item()
            ),
            "qy": float(
                quaternion[1].item()
            ),
            "qz": float(
                quaternion[2].item()
            ),
            "qw": float(
                quaternion[3].item()
            ),
        },

        "euler_degrees": {
            "roll": float(
                euler[0].item()
            ),
            "pitch": float(
                euler[1].item()
            ),
            "yaw": float(
                euler[2].item()
            ),
        },
    }

    with open(
        output_file,
        "w",
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
        )

    print()
    print(
        f"Results saved to:\n"
        f"{output_file}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "SpacePose-AI "
            "single-image 6-DOF inference"
        )
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("SPACEPOSE-AI")
    print("SINGLE-IMAGE 6-DOF POSE INFERENCE")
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
    # Load model
    # --------------------------------------------------------

    model = load_model(
        device
    )

    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    (
        original_image,
        image_tensor,
        actual_path,
    ) = load_image(
        args.image,
        device,
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    (
        translation,
        quaternion,
        euler,
    ) = run_inference(
        model,
        image_tensor,
        device,
    )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print_results(
        translation,
        quaternion,
        euler,
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_results(
        actual_path,
        translation,
        quaternion,
        euler,
    )

    print()
    print("=" * 70)
    print("✓ SINGLE-IMAGE INFERENCE COMPLETED")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()