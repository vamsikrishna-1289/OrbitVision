import sys
from pathlib import Path

# ============================================================
# Add project root to Python path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import json
import math
import random

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.models.pose_resnet import PoseResNet18
from src.datasets.shirt_dataset import SHIRTDataset


# ============================================================
# Paths
# ============================================================

DATASET_ROOT = (
    PROJECT_ROOT.parent / "shirtv1"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "combined_training"
    / "checkpoints"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "combined_training"
    / "results"
    / "visualizations"
)


# ============================================================
# Configuration
# ============================================================

NUM_SAMPLES = 12

IMAGE_SIZE = 224

SEED = 42


# ============================================================
# Device
# ============================================================

def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# Quaternion angular error
# ============================================================

def quaternion_error_degrees(
    predicted,
    target,
):

    predicted = F.normalize(
        predicted,
        p=2,
        dim=1,
    )

    target = F.normalize(
        target,
        p=2,
        dim=1,
    )

    dot = torch.sum(
        predicted * target,
        dim=1,
    )

    dot = torch.abs(dot)

    dot = torch.clamp(
        dot,
        -1.0,
        1.0,
    )

    angle = (
        2.0
        * torch.acos(dot)
        * 180.0
        / math.pi
    )

    return angle


# ============================================================
# Load model
# ============================================================

def load_model(device):

    print("\nLoading PoseResNet18...")

    model = PoseResNet18(
        pretrained=False
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
    )

    if "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    elif "state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["state_dict"]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    model = model.to(device)

    model.eval()

    print("✓ Model loaded")

    if isinstance(checkpoint, dict):

        if "epoch" in checkpoint:

            print(
                f"Checkpoint epoch: "
                f"{checkpoint['epoch']}"
            )

        if "val_loss" in checkpoint:

            print(
                f"Checkpoint validation loss: "
                f"{checkpoint['val_loss']}"
            )

    return model


# ============================================================
# Load dataset
# ============================================================

def load_dataset(
    trajectory,
    domain,
):

    print(
        f"\nLoading "
        f"{trajectory.upper()} / "
        f"{domain.upper()}..."
    )

    dataset = SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory=trajectory,
        domain=domain,
        image_size=IMAGE_SIZE,
    )

    print(
        f"Samples: {len(dataset)}"
    )

    return dataset


# ============================================================
# Convert tensor image to display image
# ============================================================

def tensor_to_image(image):

    image = image.detach().cpu()

    image = image.permute(
        1,
        2,
        0,
    )

    image = image.numpy()

    image = image.clip(
        0.0,
        1.0,
    )

    return image


# ============================================================
# Format vector
# ============================================================

def format_vector(values):

    return (
        "["
        + ", ".join(
            f"{float(v):.3f}"
            for v in values
        )
        + "]"
    )


# ============================================================
# Visualize dataset
# ============================================================

def visualize_dataset(
    model,
    dataset,
    trajectory,
    domain,
    device,
):

    random.seed(SEED)

    indices = random.sample(
        range(len(dataset)),
        min(
            NUM_SAMPLES,
            len(dataset),
        ),
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"\nGenerating "
        f"{len(indices)} visualizations..."
    )

    for counter, index in enumerate(
        indices,
        start=1,
    ):

        sample = dataset[index]

        image = sample["image"]

        target_translation = (
            sample["translation"]
            .unsqueeze(0)
            .to(device)
        )

        target_quaternion = (
            sample["quaternion"]
            .unsqueeze(0)
            .to(device)
        )

        model_input = (
            image
            .unsqueeze(0)
            .to(device)
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        with torch.no_grad():

            prediction = model(
                model_input
            )

        # ----------------------------------------------------
        # Support dictionary / tuple outputs
        # ----------------------------------------------------

        if isinstance(
            prediction,
            dict,
        ):

            predicted_translation = (
                prediction["translation"]
            )

            predicted_quaternion = (
                prediction["quaternion"]
            )

        elif isinstance(
            prediction,
            tuple,
        ):

            predicted_translation = (
                prediction[0]
            )

            predicted_quaternion = (
                prediction[1]
            )

        else:

            raise TypeError(
                "Unexpected model output type: "
                f"{type(prediction)}"
            )

        predicted_quaternion = F.normalize(
            predicted_quaternion,
            p=2,
            dim=1,
        )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        translation_error = (
            predicted_translation
            - target_translation
        )

        translation_distance = torch.linalg.norm(
            translation_error,
            dim=1,
        ).item()

        rotation_error = (
            quaternion_error_degrees(
                predicted_quaternion,
                target_quaternion,
            )
            .item()
        )

        # ----------------------------------------------------
        # Convert values
        # ----------------------------------------------------

        predicted_translation_cpu = (
            predicted_translation[0]
            .detach()
            .cpu()
        )

        target_translation_cpu = (
            target_translation[0]
            .detach()
            .cpu()
        )

        predicted_quaternion_cpu = (
            predicted_quaternion[0]
            .detach()
            .cpu()
        )

        target_quaternion_cpu = (
            target_quaternion[0]
            .detach()
            .cpu()
        )

        # ----------------------------------------------------
        # Plot
        # ----------------------------------------------------

        display_image = tensor_to_image(
            image
        )

        fig, ax = plt.subplots(
            figsize=(10, 8)
        )

        ax.imshow(
            display_image
        )

        ax.axis("off")

        title = (
            f"{trajectory.upper()} / "
            f"{domain.upper()}\n"
            f"{sample['filename']}\n\n"
            f"Translation error: "
            f"{translation_distance:.4f}\n"
            f"Rotation error: "
            f"{rotation_error:.2f}°"
        )

        ax.set_title(
            title,
            fontsize=12,
        )

        # ----------------------------------------------------
        # Text information
        # ----------------------------------------------------

        text = (
            "GROUND TRUTH\n"
            f"Translation: "
            f"{format_vector(target_translation_cpu)}\n"
            f"Quaternion: "
            f"{format_vector(target_quaternion_cpu)}\n\n"
            "PREDICTION\n"
            f"Translation: "
            f"{format_vector(predicted_translation_cpu)}\n"
            f"Quaternion: "
            f"{format_vector(predicted_quaternion_cpu)}"
        )

        fig.text(
            0.02,
            0.02,
            text,
            fontsize=9,
            verticalalignment="bottom",
            family="monospace",
        )

        plt.tight_layout(
            rect=(
                0,
                0.20,
                1,
                1,
            )
        )

        output_file = (
            OUTPUT_DIR
            / (
                f"{trajectory}_"
                f"{domain}_"
                f"{counter:02d}_"
                f"{Path(sample['filename']).stem}.png"
            )
        )

        plt.savefig(
            output_file,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"[{counter}/{len(indices)}] "
            f"{output_file.name}"
        )

    print(
        "\n✓ Visualization completed."
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("SPACEPOSE-AI")
    print("QUALITATIVE PREDICTION VISUALIZATION")
    print("=" * 70)

    print(
        f"\nDataset root:\n"
        f"{DATASET_ROOT}"
    )

    print(
        f"\nCheckpoint:\n"
        f"{CHECKPOINT}"
    )

    print(
        f"\nOutput directory:\n"
        f"{OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # Check paths
    # --------------------------------------------------------

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset root not found:\n"
            f"{DATASET_ROOT}"
        )

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT}"
        )

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    random.seed(SEED)

    torch.manual_seed(SEED)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = load_model(
        device
    )

    # --------------------------------------------------------
    # Evaluate three important domains
    # --------------------------------------------------------

    evaluation_sets = [

        (
            "roe2",
            "synthetic",
        ),

        (
            "roe2",
            "lightbox",
        ),

        (
            "roe1",
            "lightbox",
        ),
    ]

    for trajectory, domain in evaluation_sets:

        dataset = load_dataset(
            trajectory,
            domain,
        )

        visualize_dataset(
            model=model,
            dataset=dataset,
            trajectory=trajectory,
            domain=domain,
            device=device,
        )

    # --------------------------------------------------------
    # Finished
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "VISUALIZATION COMPLETED"
    )

    print("=" * 70)

    print(
        f"\nResults saved to:\n"
        f"{OUTPUT_DIR}"
    )

    print(
        "\n✓ All prediction visualizations generated."
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()