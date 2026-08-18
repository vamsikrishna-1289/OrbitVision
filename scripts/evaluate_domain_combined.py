import sys
from pathlib import Path

# ==========================================================
# PROJECT ROOT
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import json
import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.shirt_dataset import SHIRTDataset
from src.models.pose_resnet import PoseResNet18


# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_ROOT = Path(
    "/Users/vamsikrishnagondu/Desktop/Project 2/shirtv1"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "domain_combined_training"
    / "checkpoints"
    / "best_model.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "domain_combined_training"
    / "results"
)

RESULTS_FILE = (
    RESULTS_DIR
    / "evaluation_results.json"
)

BATCH_SIZE = 16
NUM_WORKERS = 0


# ==========================================================
# DEVICE
# ==========================================================

def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ==========================================================
# QUATERNION ANGULAR ERROR
# ==========================================================

def quaternion_angular_error(
    predicted,
    target,
):
    """
    Calculate angular rotation error in degrees.

    q and -q represent the same rotation,
    therefore absolute dot product is used.
    """

    predicted = torch.nn.functional.normalize(
        predicted,
        p=2,
        dim=1,
        eps=1e-8,
    )

    target = torch.nn.functional.normalize(
        target,
        p=2,
        dim=1,
        eps=1e-8,
    )

    dot = torch.sum(
        predicted * target,
        dim=1,
    )

    dot = torch.abs(dot)

    dot = torch.clamp(
        dot,
        min=0.0,
        max=1.0,
    )

    angle = (
        2.0
        * torch.acos(dot)
        * 180.0
        / math.pi
    )

    angle = torch.nan_to_num(
        angle,
        nan=0.0,
        posinf=180.0,
        neginf=0.0,
    )

    return angle


# ==========================================================
# DATASET LOADER
# ==========================================================

def load_dataset(
    trajectory,
    domain,
):

    trajectory = trajectory.lower()
    domain = domain.lower()

    print(
        f"Loading {trajectory.upper()} / "
        f"{domain.upper()}..."
    )

    dataset = SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory=trajectory,
        domain=domain,
    )

    print(
        f"Samples: {len(dataset)}"
    )

    return dataset


# ==========================================================
# EVALUATE ONE DATASET
# ==========================================================

def evaluate_dataset(
    model,
    dataset,
    device,
    dataset_name,
):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    translation_errors = []
    translation_distances = []
    rotation_errors = []

    model.eval()

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(
                device
            )

            target_translation = batch[
                "translation"
            ].to(device)

            target_quaternion = batch[
                "quaternion"
            ].to(device)

            # --------------------------------------------------
            # Forward pass
            # --------------------------------------------------

            predictions = model(images)

            # --------------------------------------------------
            # Support both dictionary and tuple outputs
            # --------------------------------------------------

            if isinstance(
                predictions,
                dict,
            ):

                predicted_translation = predictions[
                    "translation"
                ]

                predicted_quaternion = predictions[
                    "quaternion"
                ]

            elif isinstance(
                predictions,
                (tuple, list),
            ):

                predicted_translation = predictions[0]
                predicted_quaternion = predictions[1]

            else:

                raise TypeError(
                    "Model output must be a dictionary, "
                    "tuple, or list."
                )

            # --------------------------------------------------
            # Translation metrics
            # --------------------------------------------------

            translation_difference = (
                predicted_translation
                - target_translation
            )

            translation_abs_error = (
                torch.abs(
                    translation_difference
                )
            )

            translation_distance = torch.linalg.norm(
                translation_difference,
                dim=1,
            )

            translation_errors.extend(
                translation_abs_error
                .detach()
                .cpu()
                .numpy()
                .reshape(-1, 3)
                .tolist()
            )

            translation_distances.extend(
                translation_distance
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            # --------------------------------------------------
            # Rotation metrics
            # --------------------------------------------------

            batch_rotation_error = (
                quaternion_angular_error(
                    predicted_quaternion,
                    target_quaternion,
                )
            )

            rotation_errors.extend(
                batch_rotation_error
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

    # ======================================================
    # Convert arrays
    # ======================================================

    translation_errors = np.asarray(
        translation_errors,
        dtype=np.float64,
    )

    translation_distances = np.asarray(
        translation_distances,
        dtype=np.float64,
    )

    rotation_errors = np.asarray(
        rotation_errors,
        dtype=np.float64,
    )

    # ======================================================
    # Safety checks
    # ======================================================

    if not np.isfinite(
        translation_errors
    ).all():

        raise RuntimeError(
            "Non-finite translation errors detected."
        )

    if not np.isfinite(
        translation_distances
    ).all():

        raise RuntimeError(
            "Non-finite translation distances detected."
        )

    if not np.isfinite(
        rotation_errors
    ).all():

        raise RuntimeError(
            "Non-finite rotation errors detected."
        )

    # ======================================================
    # Translation metrics
    # ======================================================

    translation_mae = float(
        np.mean(
            np.abs(
                translation_errors
            )
        )
    )

    translation_rmse = float(
        np.sqrt(
            np.mean(
                translation_errors ** 2
            )
        )
    )

    mean_translation_distance = float(
        np.mean(
            translation_distances
        )
    )

    median_translation_distance = float(
        np.median(
            translation_distances
        )
    )

    p90_translation_distance = float(
        np.percentile(
            translation_distances,
            90,
        )
    )

    # ======================================================
    # Rotation metrics
    # ======================================================

    mean_rotation_error = float(
        np.mean(
            rotation_errors
        )
    )

    median_rotation_error = float(
        np.median(
            rotation_errors
        )
    )

    p90_rotation_error = float(
        np.percentile(
            rotation_errors,
            90,
        )
    )

    # ======================================================
    # Print results
    # ======================================================

    print()
    print("-" * 70)
    print(dataset_name)
    print("-" * 70)

    print(
        f"Samples: "
        f"{len(translation_distances)}"
    )

    print(
        f"Translation MAE: "
        f"{translation_mae:.6f}"
    )

    print(
        f"Translation RMSE: "
        f"{translation_rmse:.6f}"
    )

    print(
        f"Mean translation distance: "
        f"{mean_translation_distance:.6f}"
    )

    print(
        f"Median translation distance: "
        f"{median_translation_distance:.6f}"
    )

    print(
        f"90th percentile translation: "
        f"{p90_translation_distance:.6f}"
    )

    print(
        f"Mean rotation error: "
        f"{mean_rotation_error:.4f}°"
    )

    print(
        f"Median rotation error: "
        f"{median_rotation_error:.4f}°"
    )

    print(
        f"90th percentile rotation: "
        f"{p90_rotation_error:.4f}°"
    )

    # ======================================================
    # Return metrics
    # ======================================================

    return {
        "samples": int(
            len(translation_distances)
        ),
        "translation_mae": translation_mae,
        "translation_rmse": translation_rmse,
        "mean_translation_distance":
            mean_translation_distance,
        "median_translation_distance":
            median_translation_distance,
        "p90_translation_distance":
            p90_translation_distance,
        "mean_rotation_error_deg":
            mean_rotation_error,
        "median_rotation_error_deg":
            median_rotation_error,
        "p90_rotation_error_deg":
            p90_rotation_error,
    }


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print("SPACEPOSE-AI")
    print("ALL-DOMAIN MODEL EVALUATION")
    print("=" * 70)

    # ------------------------------------------------------
    # Device
    # ------------------------------------------------------

    device = get_device()

    print()
    print(
        f"Device: {device}"
    )

    # ------------------------------------------------------
    # Paths
    # ------------------------------------------------------

    print()
    print(
        f"Dataset root:\n{DATASET_ROOT}"
    )

    print()
    print(
        f"Checkpoint:\n{CHECKPOINT}"
    )

    print()
    print(
        "=" * 70
    )

    # ------------------------------------------------------
    # Validate checkpoint
    # ------------------------------------------------------

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT}"
        )

    # ------------------------------------------------------
    # Create model
    # ------------------------------------------------------

    print(
        "LOADING ALL-DOMAIN POSE RESNET-18"
    )

    model = PoseResNet18(
        pretrained=False
    )

    model = model.to(device)

    # ------------------------------------------------------
    # Load checkpoint
    # ------------------------------------------------------

    print()
    print(
        "Loading checkpoint..."
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    # ------------------------------------------------------
    # Extract model state
    # ------------------------------------------------------

    if isinstance(
        checkpoint,
        dict,
    ):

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

    # ------------------------------------------------------
    # Load model
    # ------------------------------------------------------

    model.load_state_dict(
        state_dict
    )

    model.eval()

    print(
        "✓ Model checkpoint loaded"
    )

    if isinstance(
        checkpoint,
        dict,
    ):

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

        elif "validation_loss" in checkpoint:

            print(
                f"Checkpoint validation loss: "
                f"{checkpoint['validation_loss']}"
            )

    # ======================================================
    # Dataset configurations
    # ======================================================

    evaluations = [
        (
            "roe1",
            "synthetic",
            "ROE1 Synthetic",
        ),
        (
            "roe2",
            "synthetic",
            "ROE2 Synthetic",
        ),
        (
            "roe1",
            "lightbox",
            "ROE1 Lightbox",
        ),
        (
            "roe2",
            "lightbox",
            "ROE2 Lightbox",
        ),
    ]

    all_results = {}

    # ======================================================
    # Evaluate all datasets
    # ======================================================

    for trajectory, domain, name in evaluations:

        print()
        print(
            f"Loading {trajectory.upper()} / "
            f"{domain.upper()}..."
        )

        dataset = load_dataset(
            trajectory=trajectory,
            domain=domain,
        )

        metrics = evaluate_dataset(
            model=model,
            dataset=dataset,
            device=device,
            dataset_name=name,
        )

        key = (
            f"{trajectory}_"
            f"{domain}"
        )

        all_results[key] = metrics

    # ======================================================
    # FINAL COMPARISON
    # ======================================================

    print()
    print("=" * 70)
    print("FINAL ALL-DOMAIN EVALUATION")
    print("=" * 70)

    print()
    print(
        f"{'Dataset':<25}"
        f"{'Trans MAE':>14}"
        f"{'Trans RMSE':>14}"
        f"{'Rotation':>14}"
    )

    print("-" * 70)

    for key, metrics in all_results.items():

        print(
            f"{key:<25}"
            f"{metrics['translation_mae']:>14.6f}"
            f"{metrics['translation_rmse']:>14.6f}"
            f"{metrics['mean_rotation_error_deg']:>13.4f}°"
        )

    # ======================================================
    # DOMAIN GAP ANALYSIS
    # ======================================================

    print()
    print("=" * 70)
    print("DOMAIN GAP ANALYSIS")
    print("=" * 70)

    roe1_synthetic = all_results[
        "roe1_synthetic"
    ]

    roe1_lightbox = all_results[
        "roe1_lightbox"
    ]

    roe2_synthetic = all_results[
        "roe2_synthetic"
    ]

    roe2_lightbox = all_results[
        "roe2_lightbox"
    ]

    # ------------------------------------------------------
    # ROE1 domain gap
    # ------------------------------------------------------

    roe1_translation_gap = (
        roe1_lightbox[
            "translation_mae"
        ]
        -
        roe1_synthetic[
            "translation_mae"
        ]
    )

    roe1_rotation_gap = (
        roe1_lightbox[
            "mean_rotation_error_deg"
        ]
        -
        roe1_synthetic[
            "mean_rotation_error_deg"
        ]
    )

    print()
    print(
        "ROE1 Synthetic → ROE1 Lightbox"
    )

    print(
        f"Translation MAE gap: "
        f"{roe1_translation_gap:.6f}"
    )

    print(
        f"Rotation error gap: "
        f"{roe1_rotation_gap:.4f}°"
    )

    # ------------------------------------------------------
    # ROE2 domain gap
    # ------------------------------------------------------

    roe2_translation_gap = (
        roe2_lightbox[
            "translation_mae"
        ]
        -
        roe2_synthetic[
            "translation_mae"
        ]
    )

    roe2_rotation_gap = (
        roe2_lightbox[
            "mean_rotation_error_deg"
        ]
        -
        roe2_synthetic[
            "mean_rotation_error_deg"
        ]
    )

    print()
    print(
        "ROE2 Synthetic → ROE2 Lightbox"
    )

    print(
        f"Translation MAE gap: "
        f"{roe2_translation_gap:.6f}"
    )

    print(
        f"Rotation error gap: "
        f"{roe2_rotation_gap:.4f}°"
    )

    # ======================================================
    # Trajectory comparison
    # ======================================================

    print()
    print(
        "=" * 70
    )
    print(
        "TRAJECTORY GENERALIZATION"
    )
    print(
        "=" * 70
    )

    print()
    print(
        "ROE1 Synthetic:"
    )

    print(
        f"  Translation MAE: "
        f"{roe1_synthetic['translation_mae']:.6f}"
    )

    print(
        f"  Rotation error: "
        f"{roe1_synthetic['mean_rotation_error_deg']:.4f}°"
    )

    print()
    print(
        "ROE2 Synthetic:"
    )

    print(
        f"  Translation MAE: "
        f"{roe2_synthetic['translation_mae']:.6f}"
    )

    print(
        f"  Rotation error: "
        f"{roe2_synthetic['mean_rotation_error_deg']:.4f}°"
    )

    # ======================================================
    # Save results
    # ======================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "checkpoint": str(
            CHECKPOINT
        ),
        "dataset_root": str(
            DATASET_ROOT
        ),
        "device": str(
            device
        ),
        "results": all_results,
        "domain_gap": {
            "roe1": {
                "translation_mae_gap":
                    float(
                        roe1_translation_gap
                    ),
                "rotation_error_gap_deg":
                    float(
                        roe1_rotation_gap
                    ),
            },
            "roe2": {
                "translation_mae_gap":
                    float(
                        roe2_translation_gap
                    ),
                "rotation_error_gap_deg":
                    float(
                        roe2_rotation_gap
                    ),
            },
        },
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
        )

    # ======================================================
    # Complete
    # ======================================================

    print()
    print(
        "=" * 70
    )

    print(
        "RESULTS SAVED TO:"
    )

    print(
        RESULTS_FILE
    )

    print()
    print(
        "✓ ALL-DOMAIN EVALUATION COMPLETED"
    )


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    main()