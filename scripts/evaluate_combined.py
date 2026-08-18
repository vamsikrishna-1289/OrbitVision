import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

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


# ============================================================
# PATHS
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

RESULTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "combined_training"
    / "results"
)

RESULTS_DIR.mkdir(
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
# QUATERNION NORMALIZATION
# ============================================================

def normalize_quaternion(q):

    return q / torch.clamp(
        torch.linalg.norm(
            q,
            dim=1,
            keepdim=True,
        ),
        min=1e-8,
    )


# ============================================================
# QUATERNION ROTATION ERROR
# ============================================================

def quaternion_angle_error(
    predicted,
    target,
):
    """
    Calculate angular rotation error
    between predicted and target quaternions.

    q and -q represent the same rotation,
    therefore absolute dot product is used.

    Returns:
        Angular error in degrees.
    """

    predicted = normalize_quaternion(
        predicted
    )

    target = normalize_quaternion(
        target
    )

    dot = torch.sum(
        predicted * target,
        dim=1,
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
        / math.pi
    )

    return angle


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(
    trajectory,
    domain,
):
    """
    SHIRTDataset expects:

        trajectory:
            roe1 / roe2

        domain:
            synthetic / lightbox

    Convert everything to lowercase.
    """

    trajectory = trajectory.lower()
    domain = domain.lower()

    return SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory=trajectory,
        domain=domain,
    )


# ============================================================
# EVALUATE DATASET
# ============================================================

def evaluate_dataset(
    model,
    dataset,
    device,
    batch_size=16,
):

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    translation_errors = []
    translation_squared_errors = []
    translation_distances = []
    rotation_errors = []

    model.eval()

    with torch.no_grad():

        for batch in loader:

            # ------------------------------------------------
            # Input image
            # ------------------------------------------------

            images = batch["image"].to(
                device
            )

            # ------------------------------------------------
            # Ground truth translation
            # ------------------------------------------------

            target_translation = (
                batch["translation"]
                .to(device)
            )

            # ------------------------------------------------
            # Ground truth quaternion
            # ------------------------------------------------

            target_quaternion = (
                batch["quaternion"]
                .to(device)
            )

            # =================================================
            # MODEL FORWARD PASS
            # =================================================

            outputs = model(images)

            # ------------------------------------------------
            # PoseResNet18 returns dictionary
            #
            # {
            #     "translation": ...,
            #     "quaternion": ...
            # }
            # ------------------------------------------------

            predicted_translation = (
                outputs["translation"]
            )

            predicted_quaternion = (
                outputs["quaternion"]
            )

            # =================================================
            # TRANSLATION ERROR
            # =================================================

            difference = (
                predicted_translation
                - target_translation
            )

            absolute_error = torch.abs(
                difference
            )

            squared_error = (
                difference ** 2
            )

            distance = torch.linalg.norm(
                difference,
                dim=1,
            )

            translation_errors.extend(
                absolute_error
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
                .tolist()
            )

            translation_squared_errors.extend(
                squared_error
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
                .tolist()
            )

            translation_distances.extend(
                distance
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            # =================================================
            # ROTATION ERROR
            # =================================================

            angles = quaternion_angle_error(
                predicted_quaternion,
                target_quaternion,
            )

            rotation_errors.extend(
                angles
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

    # ========================================================
    # CONVERT TO NUMPY
    # ========================================================

    translation_errors = np.asarray(
        translation_errors,
        dtype=np.float64,
    )

    translation_squared_errors = np.asarray(
        translation_squared_errors,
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

    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    metrics = {

        "samples": len(dataset),

        "translation_mae": float(
            np.mean(
                translation_errors
            )
        ),

        "translation_rmse": float(
            np.sqrt(
                np.mean(
                    translation_squared_errors
                )
            )
        ),

        "mean_translation_distance": float(
            np.mean(
                translation_distances
            )
        ),

        "median_translation_distance": float(
            np.median(
                translation_distances
            )
        ),

        "translation_90th_percentile": float(
            np.percentile(
                translation_distances,
                90,
            )
        ),

        "mean_rotation_error_deg": float(
            np.mean(
                rotation_errors
            )
        ),

        "median_rotation_error_deg": float(
            np.median(
                rotation_errors
            )
        ),

        "rotation_90th_percentile_deg": float(
            np.percentile(
                rotation_errors,
                90,
            )
        ),
    }

    return metrics


# ============================================================
# PRINT METRICS
# ============================================================

def print_metrics(
    name,
    metrics,
):

    print(
        "\n"
        + "-" * 70
    )

    print(name)

    print(
        "-" * 70
    )

    print(
        f"Samples: "
        f"{metrics['samples']}"
    )

    print(
        f"Translation MAE: "
        f"{metrics['translation_mae']:.6f}"
    )

    print(
        f"Translation RMSE: "
        f"{metrics['translation_rmse']:.6f}"
    )

    print(
        f"Mean translation distance: "
        f"{metrics['mean_translation_distance']:.6f}"
    )

    print(
        f"Median translation distance: "
        f"{metrics['median_translation_distance']:.6f}"
    )

    print(
        f"90th percentile translation: "
        f"{metrics['translation_90th_percentile']:.6f}"
    )

    print(
        f"Mean rotation error: "
        f"{metrics['mean_rotation_error_deg']:.4f}°"
    )

    print(
        f"Median rotation error: "
        f"{metrics['median_rotation_error_deg']:.4f}°"
    )

    print(
        f"90th percentile rotation: "
        f"{metrics['rotation_90th_percentile_deg']:.4f}°"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SPACEPOSE-AI")
    print("COMBINED MODEL EVALUATION")
    print("=" * 70)

    # ========================================================
    # DEVICE
    # ========================================================

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    print(
        f"\nDataset root:\n"
        f"{DATASET_ROOT}"
    )

    print(
        f"\nCheckpoint:\n"
        f"{CHECKPOINT}"
    )

    # ========================================================
    # VALIDATE PATHS
    # ========================================================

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

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING COMBINED POSE RESNET-18")
    print("=" * 70)

    model = PoseResNet18(
        pretrained=False
    )

    print(
        "\nLoading checkpoint..."
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
    )

    # ========================================================
    # LOAD CHECKPOINT
    # ========================================================

    if isinstance(
        checkpoint,
        dict,
    ) and "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        checkpoint_epoch = checkpoint.get(
            "epoch",
            "unknown",
        )

    elif isinstance(
        checkpoint,
        dict,
    ) and "state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint[
                "state_dict"
            ]
        )

        checkpoint_epoch = checkpoint.get(
            "epoch",
            "unknown",
        )

    else:

        model.load_state_dict(
            checkpoint
        )

        checkpoint_epoch = "unknown"

    model = model.to(device)

    model.eval()

    print(
        "✓ Model checkpoint loaded"
    )

    print(
        f"Checkpoint epoch: "
        f"{checkpoint_epoch}"
    )

    # ========================================================
    # DATASETS TO EVALUATE
    # ========================================================

    evaluation_sets = [

        (
            "roe2",
            "synthetic",
            "ROE2 Synthetic",
        ),

        (
            "roe2",
            "lightbox",
            "ROE2 Lightbox",
        ),

        (
            "roe1",
            "lightbox",
            "ROE1 Lightbox",
        ),

    ]

    all_results = {}

    # ========================================================
    # EVALUATION
    # ========================================================

    for (
        trajectory,
        domain,
        display_name,
    ) in evaluation_sets:

        print(
            f"\nLoading "
            f"{trajectory.upper()} / "
            f"{domain.upper()}..."
        )

        dataset = load_dataset(
            trajectory=trajectory,
            domain=domain,
        )

        print(
            f"Samples: "
            f"{len(dataset)}"
        )

        metrics = evaluate_dataset(
            model=model,
            dataset=dataset,
            device=device,
            batch_size=16,
        )

        print_metrics(
            display_name,
            metrics,
        )

        result_key = (
            f"{trajectory}_{domain}"
        )

        all_results[
            result_key
        ] = metrics

    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL EVALUATION COMPARISON")
    print("=" * 70)

    print(
        f"\n{'Dataset':28s}"
        f"{'Trans MAE':>14s}"
        f"{'Trans RMSE':>14s}"
        f"{'Rotation':>14s}"
    )

    print(
        "-" * 70
    )

    for (
        key,
        metrics,
    ) in all_results.items():

        print(
            f"{key:28s}"
            f"{metrics['translation_mae']:14.6f}"
            f"{metrics['translation_rmse']:14.6f}"
            f"{metrics['mean_rotation_error_deg']:14.4f}°"
        )

    # ========================================================
    # DOMAIN GAP
    # ========================================================

    print("\n" + "=" * 70)
    print("DOMAIN GAP ANALYSIS")
    print("=" * 70)

    roe2_synthetic = (
        all_results[
            "roe2_synthetic"
        ]
    )

    roe2_lightbox = (
        all_results[
            "roe2_lightbox"
        ]
    )

    translation_gap = (
        roe2_lightbox[
            "translation_mae"
        ]
        -
        roe2_synthetic[
            "translation_mae"
        ]
    )

    rotation_gap = (
        roe2_lightbox[
            "mean_rotation_error_deg"
        ]
        -
        roe2_synthetic[
            "mean_rotation_error_deg"
        ]
    )

    print(
        "\nROE2 Synthetic → "
        "ROE2 Lightbox"
    )

    print(
        f"Translation MAE gap: "
        f"{translation_gap:.6f}"
    )

    print(
        f"Rotation error gap: "
        f"{rotation_gap:.4f}°"
    )

    # ========================================================
    # ROE1 LIGHTBOX
    # ========================================================

    roe1_lightbox = (
        all_results[
            "roe1_lightbox"
        ]
    )

    print(
        "\nROE1 Lightbox:"
    )

    print(
        f"Translation MAE: "
        f"{roe1_lightbox['translation_mae']:.6f}"
    )

    print(
        f"Rotation error: "
        f"{roe1_lightbox['mean_rotation_error_deg']:.4f}°"
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output_file = (
        RESULTS_DIR
        / "evaluation_results.json"
    )

    output = {

        "checkpoint": str(
            CHECKPOINT
        ),

        "checkpoint_epoch": (
            checkpoint_epoch
        ),

        "device": str(
            device
        ),

        "results": (
            all_results
        ),

        "domain_gap": {

            "roe2_translation_mae_gap": (
                translation_gap
            ),

            "roe2_rotation_error_gap_deg": (
                rotation_gap
            ),
        },
    }

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
        )

    print(
        "\nResults saved to:"
    )

    print(
        output_file
    )

    print(
        "\n✓ COMBINED MODEL "
        "EVALUATION COMPLETED"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()