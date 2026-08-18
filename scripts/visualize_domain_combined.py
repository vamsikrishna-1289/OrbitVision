import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

import random

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt

from src.datasets.shirt_dataset import SHIRTDataset
from src.models.pose_resnet import PoseResNet18


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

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
    / "visualizations"
)

IMAGE_SIZE = 224

NUM_VISUALIZATIONS = 12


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
# FORMAT POSE
# ============================================================

def format_pose(
    translation,
    quaternion,
):
    """
    Convert pose tensors to readable text.
    """

    translation = (
        translation
        .detach()
        .cpu()
    )

    quaternion = (
        quaternion
        .detach()
        .cpu()
    )

    t = translation.tolist()
    q = quaternion.tolist()

    translation_text = (
        f"X: {t[0]:.4f}\n"
        f"Y: {t[1]:.4f}\n"
        f"Z: {t[2]:.4f}"
    )

    quaternion_text = (
        f"qw: {q[0]:.4f}\n"
        f"qx: {q[1]:.4f}\n"
        f"qy: {q[2]:.4f}\n"
        f"qz: {q[3]:.4f}"
    )

    return (
        translation_text,
        quaternion_text,
    )


# ============================================================
# ROTATION ERROR
# ============================================================

def quaternion_rotation_error(
    predicted,
    target,
):
    """
    Calculate quaternion angular error in degrees.

    q and -q represent the same rotation.

    Both tensors are explicitly moved to CPU
    to prevent MPS/CPU device mismatch.
    """

    predicted = (
        predicted
        .detach()
        .cpu()
    )

    target = (
        target
        .detach()
        .cpu()
    )

    predicted = F.normalize(
        predicted,
        p=2,
        dim=-1,
    )

    target = F.normalize(
        target,
        p=2,
        dim=-1,
    )

    dot = torch.sum(
        predicted * target,
        dim=-1,
    )

    dot = torch.abs(dot)

    dot = torch.clamp(
        dot,
        min=-1.0,
        max=1.0,
    )

    angle = (
        2.0
        * torch.acos(dot)
        * 180.0
        / torch.pi
    )

    return angle


# ============================================================
# TRANSLATION ERROR
# ============================================================

def translation_error(
    predicted,
    target,
):
    """
    Calculate Euclidean translation error.

    Both tensors are explicitly moved to CPU
    to prevent MPS/CPU device mismatch.
    """

    predicted = (
        predicted
        .detach()
        .cpu()
    )

    target = (
        target
        .detach()
        .cpu()
    )

    return torch.linalg.vector_norm(
        predicted - target,
        dim=-1,
    )


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image_for_display(
    image,
):
    """
    Convert [C,H,W] tensor into [H,W,C]
    for matplotlib.
    """

    image = (
        image
        .detach()
        .cpu()
    )

    image = image.permute(
        1,
        2,
        0,
    )

    image = torch.clamp(
        image,
        0.0,
        1.0,
    )

    return image.numpy()


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(
    device,
):

    print()
    print("=" * 70)
    print("LOADING ALL-DOMAIN POSE RESNET-18")
    print("=" * 70)

    print()
    print("Checkpoint:")
    print(CHECKPOINT)

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            "\nCheckpoint not found:\n"
            f"{CHECKPOINT}"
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
        map_location=device,
    )

    # --------------------------------------------------------
    # Determine state dictionary
    # --------------------------------------------------------

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict"
        in checkpoint
    ):

        state_dict = (
            checkpoint[
                "model_state_dict"
            ]
        )

    elif (
        isinstance(checkpoint, dict)
        and "state_dict"
        in checkpoint
    ):

        state_dict = (
            checkpoint[
                "state_dict"
            ]
        )

    else:

        state_dict = checkpoint

    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    model.load_state_dict(
        state_dict
    )

    # --------------------------------------------------------
    # Move model
    # --------------------------------------------------------

    model = model.to(device)

    model.eval()

    # --------------------------------------------------------
    # Epoch
    # --------------------------------------------------------

    if isinstance(
        checkpoint,
        dict,
    ):

        epoch = checkpoint.get(
            "epoch",
            "unknown",
        )

    else:

        epoch = "unknown"

    print()
    print("✓ Model loaded")

    print(
        f"Checkpoint epoch: {epoch}"
    )

    return model


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(
    trajectory,
    domain,
):

    print()
    print(
        f"Loading "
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
# MODEL OUTPUT HANDLER
# ============================================================

def extract_predictions(
    output,
):
    """
    Extract translation and quaternion from
    different possible model output formats.
    """

    # --------------------------------------------------------
    # Dictionary output
    # --------------------------------------------------------

    if isinstance(
        output,
        dict,
    ):

        possible_translation_keys = [
            "translation",
            "predicted_translation",
            "position",
        ]

        possible_quaternion_keys = [
            "quaternion",
            "predicted_quaternion",
            "rotation",
        ]

        predicted_translation = None
        predicted_quaternion = None

        for key in possible_translation_keys:

            if key in output:

                predicted_translation = (
                    output[key]
                )

                break

        for key in possible_quaternion_keys:

            if key in output:

                predicted_quaternion = (
                    output[key]
                )

                break

        if (
            predicted_translation is None
            or predicted_quaternion is None
        ):

            raise KeyError(
                "Could not find translation "
                "and quaternion in model output."
            )

        return (
            predicted_translation,
            predicted_quaternion,
        )

    # --------------------------------------------------------
    # Tuple/list output
    # --------------------------------------------------------

    if isinstance(
        output,
        (
            tuple,
            list,
        ),
    ):

        if len(output) < 2:

            raise ValueError(
                "Model returned a tuple/list "
                "with fewer than 2 elements."
            )

        return (
            output[0],
            output[1],
        )

    # --------------------------------------------------------
    # Unsupported
    # --------------------------------------------------------

    raise TypeError(
        "Unexpected model output type: "
        f"{type(output)}"
    )


# ============================================================
# CREATE VISUALIZATION
# ============================================================

def create_visualization(
    image,
    filename,
    trajectory,
    domain,
    predicted_translation,
    predicted_quaternion,
    target_translation,
    target_quaternion,
    output_path,
):

    # --------------------------------------------------------
    # Prepare image
    # --------------------------------------------------------

    image_display = (
        prepare_image_for_display(
            image
        )
    )

    # --------------------------------------------------------
    # Calculate errors
    # --------------------------------------------------------

    trans_error = (
        translation_error(
            predicted_translation,
            target_translation,
        )
        .item()
    )

    rot_error = (
        quaternion_rotation_error(
            predicted_quaternion.unsqueeze(0),
            target_quaternion.unsqueeze(0),
        )
        .item()
    )

    # --------------------------------------------------------
    # Format poses
    # --------------------------------------------------------

    predicted_t, predicted_q = (
        format_pose(
            predicted_translation,
            predicted_quaternion,
        )
    )

    target_t, target_q = (
        format_pose(
            target_translation,
            target_quaternion,
        )
    )

    # --------------------------------------------------------
    # Create figure
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(16, 9)
    )

    ax = fig.add_subplot(
        111
    )

    ax.imshow(
        image_display
    )

    ax.axis("off")

    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------

    ax.set_title(
        (
            "SpacePose-AI | "
            f"{trajectory.upper()} | "
            f"{domain.upper()}\n"
            f"{filename}"
        ),
        fontsize=15,
        pad=15,
    )

    # --------------------------------------------------------
    # Prediction text
    # --------------------------------------------------------

    prediction_text = (
        "PREDICTED POSE\n\n"
        "Translation\n"
        f"{predicted_t}\n\n"
        "Quaternion\n"
        f"{predicted_q}"
    )

    # --------------------------------------------------------
    # Ground truth text
    # --------------------------------------------------------

    target_text = (
        "GROUND TRUTH\n\n"
        "Translation\n"
        f"{target_t}\n\n"
        "Quaternion\n"
        f"{target_q}"
    )

    # --------------------------------------------------------
    # Error text
    # --------------------------------------------------------

    error_text = (
        "POSE ERROR\n\n"
        f"Translation distance: "
        f"{trans_error:.6f}\n\n"
        f"Rotation error: "
        f"{rot_error:.4f}°"
    )

    # --------------------------------------------------------
    # Add prediction text
    # --------------------------------------------------------

    fig.text(
        0.02,
        0.50,
        prediction_text,
        fontsize=10,
        verticalalignment="center",
        family="monospace",
    )

    # --------------------------------------------------------
    # Add ground truth
    # --------------------------------------------------------

    fig.text(
        0.78,
        0.50,
        target_text,
        fontsize=10,
        verticalalignment="center",
        family="monospace",
    )

    # --------------------------------------------------------
    # Add error
    # --------------------------------------------------------

    fig.text(
        0.50,
        0.04,
        error_text,
        fontsize=11,
        verticalalignment="bottom",
        horizontalalignment="center",
        family="monospace",
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# VISUALIZE ONE DATASET
# ============================================================

def visualize_dataset(
    model,
    dataset,
    trajectory,
    domain,
    device,
    num_visualizations,
):

    dataset_size = len(
        dataset
    )

    num_visualizations = min(
        num_visualizations,
        dataset_size,
    )

    # --------------------------------------------------------
    # Deterministic selection
    # --------------------------------------------------------

    random.seed(42)

    indices = random.sample(
        range(dataset_size),
        num_visualizations,
    )

    print()
    print(
        f"Generating "
        f"{num_visualizations} visualizations..."
    )

    # --------------------------------------------------------
    # Dataset output directory
    # --------------------------------------------------------

    dataset_output_dir = (
        OUTPUT_DIR
        / f"{trajectory}_{domain}"
    )

    dataset_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    with torch.no_grad():

        for count, index in enumerate(
            indices,
            start=1,
        ):

            # ------------------------------------------------
            # Get sample
            # ------------------------------------------------

            sample = dataset[
                index
            ]

            image = sample[
                "image"
            ]

            target_translation = (
                sample[
                    "translation"
                ]
            )

            target_quaternion = (
                sample[
                    "quaternion"
                ]
            )

            filename = sample[
                "filename"
            ]

            # ------------------------------------------------
            # Move image to MPS
            # ------------------------------------------------

            input_image = (
                image
                .unsqueeze(0)
                .to(device)
            )

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            output = model(
                input_image
            )

            # ------------------------------------------------
            # Extract predictions
            # ------------------------------------------------

            (
                predicted_translation,
                predicted_quaternion,
            ) = extract_predictions(
                output
            )

            # ------------------------------------------------
            # Remove batch dimension
            # ------------------------------------------------

            if (
                predicted_translation.dim()
                == 2
            ):

                predicted_translation = (
                    predicted_translation[
                        0
                    ]
                )

            if (
                predicted_quaternion.dim()
                == 2
            ):

                predicted_quaternion = (
                    predicted_quaternion[
                        0
                    ]
                )

            # ------------------------------------------------
            # Normalize quaternion
            # ------------------------------------------------

            predicted_quaternion = (
                F.normalize(
                    predicted_quaternion,
                    p=2,
                    dim=0,
                )
            )

            # ------------------------------------------------
            # Make filename safe
            # ------------------------------------------------

            original_name = (
                Path(filename).name
            )

            output_filename = (
                f"{trajectory}_"
                f"{domain}_"
                f"{count:02d}_"
                f"{original_name}"
            )

            output_path = (
                dataset_output_dir
                / output_filename
            )

            # ------------------------------------------------
            # Create visualization
            # ------------------------------------------------

            create_visualization(
                image=image,
                filename=filename,
                trajectory=trajectory,
                domain=domain,
                predicted_translation=(
                    predicted_translation
                ),
                predicted_quaternion=(
                    predicted_quaternion
                ),
                target_translation=(
                    target_translation
                ),
                target_quaternion=(
                    target_quaternion
                ),
                output_path=output_path,
            )

            print(
                f"[{count}/{num_visualizations}] "
                f"{output_filename}"
            )

    print()
    print(
        "✓ Visualization completed."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SPACEPOSE-AI")
    print("FINAL ALL-DOMAIN QUALITATIVE VISUALIZATION")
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
    # Paths
    # --------------------------------------------------------

    print()
    print(
        "Dataset root:"
    )

    print(
        DATASET_ROOT
    )

    print()
    print(
        "Checkpoint:"
    )

    print(
        CHECKPOINT
    )

    print()
    print(
        "Output directory:"
    )

    print(
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # Validate dataset
    # --------------------------------------------------------

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            "\nDataset root not found:\n"
            f"{DATASET_ROOT}"
        )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model(
        device
    )

    # --------------------------------------------------------
    # All four evaluation conditions
    # --------------------------------------------------------

    datasets = [
        (
            "roe1",
            "synthetic",
        ),
        (
            "roe2",
            "synthetic",
        ),
        (
            "roe1",
            "lightbox",
        ),
        (
            "roe2",
            "lightbox",
        ),
    ]

    # --------------------------------------------------------
    # Generate visualizations
    # --------------------------------------------------------

    for (
        trajectory,
        domain,
    ) in datasets:

        dataset = load_dataset(
            trajectory=trajectory,
            domain=domain,
        )

        visualize_dataset(
            model=model,
            dataset=dataset,
            trajectory=trajectory,
            domain=domain,
            device=device,
            num_visualizations=(
                NUM_VISUALIZATIONS
            ),
        )

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL VISUALIZATION COMPLETED")
    print("=" * 70)

    print()
    print(
        "Results saved to:"
    )

    print(
        OUTPUT_DIR
    )

    print()
    print(
        "✓ ROE1 Synthetic: 12 visualizations"
    )

    print(
        "✓ ROE2 Synthetic: 12 visualizations"
    )

    print(
        "✓ ROE1 Lightbox: 12 visualizations"
    )

    print(
        "✓ ROE2 Lightbox: 12 visualizations"
    )

    print()
    print(
        "✓ Total: 48 visualizations"
    )

    print()
    print(
        "✓ Final all-domain visualization completed."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()