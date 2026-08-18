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

DATASET_ROOT = (
    PROJECT_ROOT.parent / "shirtv1"
)

BATCH_SIZE = 8
NUM_WORKERS = 0
IMAGE_SIZE = 224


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
# Main
# ============================================================

def main():

    print("=" * 70)
    print("END-TO-END TRAINING PIPELINE TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    # --------------------------------------------------------
    # Dataset paths
    # --------------------------------------------------------

    print(
        f"\nDataset root:"
        f"\n{DATASET_ROOT}"
    )

    # --------------------------------------------------------
    # Create dataset
    #
    # This matches the actual SHIRTDataset constructor.
    # --------------------------------------------------------

    dataset = SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory="roe1",
        domain="synthetic",
        image_size=IMAGE_SIZE,
    )

    print(
        f"\nTrajectory: ROE1"
    )

    print(
        f"Domain: SYNTHETIC"
    )

    print(
        f"Dataset size: {len(dataset)}"
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    # --------------------------------------------------------
    # Get one batch
    # --------------------------------------------------------

    batch = next(
        iter(dataloader)
    )

    # --------------------------------------------------------
    # Check batch structure
    # --------------------------------------------------------

    print(
        "\nBatch keys:"
    )

    print(
        list(batch.keys())
    )

    images = batch["image"]

    target_translation = batch[
        "translation"
    ]

    target_quaternion = batch[
        "quaternion"
    ]

    # --------------------------------------------------------
    # Print batch shapes
    # --------------------------------------------------------

    print(
        f"\nImage batch shape:"
        f" {tuple(images.shape)}"
    )

    print(
        f"Translation target shape:"
        f" {tuple(target_translation.shape)}"
    )

    print(
        f"Quaternion target shape:"
        f" {tuple(target_quaternion.shape)}"
    )

    # --------------------------------------------------------
    # Move data to device
    # --------------------------------------------------------

    images = images.to(device)

    target_translation = (
        target_translation
        .float()
        .to(device)
    )

    target_quaternion = (
        target_quaternion
        .float()
        .to(device)
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "\nCreating ResNet-18 model..."
    )

    model = PoseResNet18(
        pretrained=False
    ).to(device)

    model.train()

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = PoseLoss(
        translation_weight=1.0,
        rotation_weight=1.0,
    ).to(device)

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    print(
        "\nRunning forward pass..."
    )

    outputs = model(images)

    predicted_translation = outputs[
        "translation"
    ]

    predicted_quaternion = outputs[
        "quaternion"
    ]

    # --------------------------------------------------------
    # Prediction shapes
    # --------------------------------------------------------

    print(
        f"Predicted translation shape:"
        f" {tuple(predicted_translation.shape)}"
    )

    print(
        f"Predicted quaternion shape:"
        f" {tuple(predicted_quaternion.shape)}"
    )

    # --------------------------------------------------------
    # Calculate loss
    # --------------------------------------------------------

    losses = criterion(
        predicted_translation,
        predicted_quaternion,
        target_translation,
        target_quaternion,
    )

    print(
        f"\nTranslation loss:"
        f" {losses['translation'].item():.6f}"
    )

    print(
        f"Rotation loss:"
        f" {losses['rotation'].item():.6f}"
    )

    print(
        f"Total loss:"
        f" {losses['total'].item():.6f}"
    )

    # --------------------------------------------------------
    # Backward pass
    # --------------------------------------------------------

    print(
        "\nRunning backward pass..."
    )

    optimizer.zero_grad()

    losses["total"].backward()

    # --------------------------------------------------------
    # Check gradients
    # --------------------------------------------------------

    gradient_count = 0

    for parameter in model.parameters():

        if parameter.grad is not None:

            gradient_count += 1

    print(
        f"Parameters with gradients:"
        f" {gradient_count}"
    )

    # --------------------------------------------------------
    # Optimizer step
    # --------------------------------------------------------

    print(
        "\nRunning optimizer step..."
    )

    optimizer.step()

    # --------------------------------------------------------
    # Success
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "✓ Dataset loading: PASSED"
    )

    print(
        "✓ DataLoader: PASSED"
    )

    print(
        "✓ Batch structure: PASSED"
    )

    print(
        "✓ Model forward pass: PASSED"
    )

    print(
        "✓ Pose loss: PASSED"
    )

    print(
        "✓ Backward pass: PASSED"
    )

    print(
        "✓ Optimizer step: PASSED"
    )

    print(
        "=" * 70
    )

    print(
        "\n✓ END-TO-END TRAINING PIPELINE TEST PASSED"
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()