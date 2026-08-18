import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


# ============================================================
# Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Project imports
# ============================================================

from src.datasets.shirt_dataset import SHIRTDataset
from src.models.pose_resnet import PoseResNet18
from src.losses.pose_loss import PoseLoss


# ============================================================
# Configuration
# ============================================================

DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "best_model.pth"
)

BATCH_SIZE = 16

IMAGE_SIZE = 224

NUM_WORKERS = 0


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
# Load model
# ============================================================

def load_model(device):

    print("\nLoading PoseResNet18...")

    model = PoseResNet18(
        pretrained=False
    )

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"\nCheckpoint not found:\n"
            f"{CHECKPOINT_PATH}\n"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    # --------------------------------------------------------
    # Load model weights
    # --------------------------------------------------------

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    print(
        f"Loaded checkpoint from epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        f"Checkpoint validation loss: "
        f"{checkpoint.get('validation_loss', 'unknown')}"
    )

    return model


# ============================================================
# Create dataset
# ============================================================

def create_dataset(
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
# Calculate quaternion angular error
# ============================================================

def quaternion_angle_error(
    predicted,
    target,
):

    # --------------------------------------------------------
    # Normalize both quaternions
    # --------------------------------------------------------

    predicted = torch.nn.functional.normalize(
        predicted,
        dim=1,
    )

    target = torch.nn.functional.normalize(
        target,
        dim=1,
    )

    # --------------------------------------------------------
    # Quaternion dot product
    #
    # q and -q represent the same rotation.
    # Therefore use absolute value.
    # --------------------------------------------------------

    dot_product = torch.sum(
        predicted * target,
        dim=1,
    )

    dot_product = torch.abs(
        dot_product
    )

    dot_product = torch.clamp(
        dot_product,
        -1.0,
        1.0,
    )

    # --------------------------------------------------------
    # Angular distance
    #
    # angle = 2 * acos(|q1 dot q2|)
    # --------------------------------------------------------

    angle = (
        2.0
        * torch.acos(
            dot_product
        )
    )

    # --------------------------------------------------------
    # Convert radians → degrees
    # --------------------------------------------------------

    angle_degrees = (
        angle
        * 180.0
        / torch.pi
    )

    return angle_degrees


# ============================================================
# Evaluate one dataset
# ============================================================

def evaluate_dataset(
    model,
    dataset,
    device,
):

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    total_translation_absolute_error = 0.0

    total_translation_squared_error = 0.0

    total_rotation_error = 0.0

    total_samples = 0

    all_translation_errors = []

    all_rotation_errors = []

    # --------------------------------------------------------
    # Evaluation mode
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        for batch in dataloader:

            images = (
                batch["image"]
                .to(device)
            )

            target_translation = (
                batch["translation"]
                .float()
                .to(device)
            )

            target_quaternion = (
                batch["quaternion"]
                .float()
                .to(device)
            )

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            outputs = model(images)

            predicted_translation = (
                outputs["translation"]
            )

            predicted_quaternion = (
                outputs["quaternion"]
            )

            # ------------------------------------------------
            # Translation errors
            # ------------------------------------------------

            translation_difference = (
                predicted_translation
                - target_translation
            )

            absolute_error = torch.abs(
                translation_difference
            )

            squared_error = (
                translation_difference
                ** 2
            )

            # Per-sample translation MAE
            sample_translation_mae = (
                absolute_error
                .mean(dim=1)
            )

            # ------------------------------------------------
            # Translation Euclidean error
            # ------------------------------------------------

            sample_translation_distance = (
                torch.linalg.norm(
                    translation_difference,
                    dim=1,
                )
            )

            # ------------------------------------------------
            # Rotation error
            # ------------------------------------------------

            sample_rotation_error = (
                quaternion_angle_error(
                    predicted_quaternion,
                    target_quaternion,
                )
            )

            # ------------------------------------------------
            # Accumulate
            # ------------------------------------------------

            batch_size = images.shape[0]

            total_samples += batch_size

            total_translation_absolute_error += (
                absolute_error.sum().item()
            )

            total_translation_squared_error += (
                squared_error.sum().item()
            )

            total_rotation_error += (
                sample_rotation_error.sum().item()
            )

            all_translation_errors.extend(
                sample_translation_distance
                .cpu()
                .tolist()
            )

            all_rotation_errors.extend(
                sample_rotation_error
                .cpu()
                .tolist()
            )

    # ========================================================
    # Final metrics
    # ========================================================

    # Translation MAE across x, y, z
    translation_mae = (
        total_translation_absolute_error
        / (total_samples * 3)
    )

    # Translation RMSE across x, y, z
    translation_rmse = (
        total_translation_squared_error
        / (total_samples * 3)
    )

    translation_rmse = (
        translation_rmse
        ** 0.5
    )

    # Mean Euclidean translation error
    mean_translation_distance = (
        sum(all_translation_errors)
        / len(all_translation_errors)
    )

    # Mean rotation error
    mean_rotation_error = (
        total_rotation_error
        / total_samples
    )

    # --------------------------------------------------------
    # Median
    # --------------------------------------------------------

    sorted_translation = sorted(
        all_translation_errors
    )

    sorted_rotation = sorted(
        all_rotation_errors
    )

    middle = len(
        sorted_translation
    ) // 2

    if len(sorted_translation) % 2 == 0:

        median_translation = (
            sorted_translation[middle - 1]
            + sorted_translation[middle]
        ) / 2.0

    else:

        median_translation = (
            sorted_translation[middle]
        )

    middle = len(
        sorted_rotation
    ) // 2

    if len(sorted_rotation) % 2 == 0:

        median_rotation = (
            sorted_rotation[middle - 1]
            + sorted_rotation[middle]
        ) / 2.0

    else:

        median_rotation = (
            sorted_rotation[middle]
        )

    # --------------------------------------------------------
    # 90th percentile
    # --------------------------------------------------------

    translation_index = int(
        0.90
        * len(sorted_translation)
    )

    rotation_index = int(
        0.90
        * len(sorted_rotation)
    )

    translation_index = min(
        translation_index,
        len(sorted_translation) - 1,
    )

    rotation_index = min(
        rotation_index,
        len(sorted_rotation) - 1,
    )

    translation_p90 = (
        sorted_translation[
            translation_index
        ]
    )

    rotation_p90 = (
        sorted_rotation[
            rotation_index
        ]
    )

    return {
        "samples": total_samples,
        "translation_mae": translation_mae,
        "translation_rmse": translation_rmse,
        "mean_translation_distance":
            mean_translation_distance,
        "median_translation_distance":
            median_translation,
        "p90_translation_distance":
            translation_p90,
        "mean_rotation_error":
            mean_rotation_error,
        "median_rotation_error":
            median_rotation,
        "p90_rotation_error":
            rotation_p90,
    }


# ============================================================
# Print results
# ============================================================

def print_results(
    dataset_name,
    results,
):

    print(
        "\n" + "-" * 70
    )

    print(
        f"{dataset_name}"
    )

    print(
        "-" * 70
    )

    print(
        f"Samples: "
        f"{results['samples']}"
    )

    print(
        f"Translation MAE: "
        f"{results['translation_mae']:.6f}"
    )

    print(
        f"Translation RMSE: "
        f"{results['translation_rmse']:.6f}"
    )

    print(
        f"Mean translation distance: "
        f"{results['mean_translation_distance']:.6f}"
    )

    print(
        f"Median translation distance: "
        f"{results['median_translation_distance']:.6f}"
    )

    print(
        f"90th percentile translation: "
        f"{results['p90_translation_distance']:.6f}"
    )

    print(
        f"Mean rotation error: "
        f"{results['mean_rotation_error']:.4f}°"
    )

    print(
        f"Median rotation error: "
        f"{results['median_rotation_error']:.4f}°"
    )

    print(
        f"90th percentile rotation: "
        f"{results['p90_rotation_error']:.4f}°"
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)

    print(
        "SPACEPOSE-AI MODEL EVALUATION"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    # --------------------------------------------------------
    # Check dataset
    # --------------------------------------------------------

    print(
        f"\nDataset root:"
        f"\n{DATASET_ROOT}"
    )

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset root not found:\n"
            f"{DATASET_ROOT}"
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model(
        device
    )

    # ========================================================
    # Evaluation datasets
    # ========================================================

    evaluation_sets = [

        (
            "ROE2 Synthetic",
            "roe2",
            "synthetic",
        ),

        (
            "ROE2 Lightbox",
            "roe2",
            "lightbox",
        ),

        (
            "ROE1 Lightbox",
            "roe1",
            "lightbox",
        ),
    ]

    all_results = {}

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    for (
        dataset_name,
        trajectory,
        domain,
    ) in evaluation_sets:

        dataset = create_dataset(
            trajectory=trajectory,
            domain=domain,
        )

        results = evaluate_dataset(
            model=model,
            dataset=dataset,
            device=device,
        )

        all_results[
            dataset_name
        ] = results

        print_results(
            dataset_name,
            results,
        )

    # ========================================================
    # Final comparison
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL EVALUATION COMPARISON"
    )

    print(
        "=" * 70
    )

    print(
        f"\n{'Dataset':25s}"
        f"{'Trans MAE':>14s}"
        f"{'Trans RMSE':>14s}"
        f"{'Rotation':>14s}"
    )

    print(
        "-" * 70
    )

    for (
        dataset_name,
        results,
    ) in all_results.items():

        print(
            f"{dataset_name:25s}"
            f"{results['translation_mae']:14.6f}"
            f"{results['translation_rmse']:14.6f}"
            f"{results['mean_rotation_error']:13.4f}°"
        )

    print(
        "=" * 70
    )

    # ========================================================
    # Domain gap
    # ========================================================

    synthetic = all_results[
        "ROE2 Synthetic"
    ]

    lightbox_roe2 = all_results[
        "ROE2 Lightbox"
    ]

    lightbox_roe1 = all_results[
        "ROE1 Lightbox"
    ]

    print(
        "\nDOMAIN GAP ANALYSIS"
    )

    print(
        "-" * 70
    )

    roe2_translation_gap = (
        lightbox_roe2[
            "translation_mae"
        ]
        - synthetic[
            "translation_mae"
        ]
    )

    roe2_rotation_gap = (
        lightbox_roe2[
            "mean_rotation_error"
        ]
        - synthetic[
            "mean_rotation_error"
        ]
    )

    print(
        "\nROE2 Synthetic → ROE2 Lightbox"
    )

    print(
        f"Translation MAE gap: "
        f"{roe2_translation_gap:.6f}"
    )

    print(
        f"Rotation error gap: "
        f"{roe2_rotation_gap:.4f}°"
    )

    print(
        "\nROE1 Lightbox:"
    )

    print(
        f"Translation MAE: "
        f"{lightbox_roe1['translation_mae']:.6f}"
    )

    print(
        f"Rotation error: "
        f"{lightbox_roe1['mean_rotation_error']:.4f}°"
    )

    # ========================================================
    # Save results
    # ========================================================

    results_dir = (
        PROJECT_ROOT
        / "results"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_file = (
        results_dir
        / "evaluation_results.json"
    )

    import json

    with open(
        results_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            all_results,
            f,
            indent=2,
        )

    print(
        f"\nResults saved to:"
        f"\n{results_file}"
    )

    print(
        "\n✓ EVALUATION COMPLETED"
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()