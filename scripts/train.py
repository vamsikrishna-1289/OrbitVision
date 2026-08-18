import sys
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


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

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

BATCH_SIZE = 16

NUM_WORKERS = 0

IMAGE_SIZE = 224

EPOCHS = 30

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

TRANSLATION_WEIGHT = 1.0

ROTATION_WEIGHT = 1.0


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
# Dataset creation
# ============================================================

def create_datasets():

    print("\nCreating training dataset...")

    train_dataset = SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory="roe1",
        domain="synthetic",
        image_size=IMAGE_SIZE,
    )

    print(
        f"Training samples: "
        f"{len(train_dataset)}"
    )

    print("\nCreating validation dataset...")

    validation_dataset = SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory="roe2",
        domain="synthetic",
        image_size=IMAGE_SIZE,
    )

    print(
        f"Validation samples: "
        f"{len(validation_dataset)}"
    )

    return (
        train_dataset,
        validation_dataset,
    )


# ============================================================
# DataLoaders
# ============================================================

def create_dataloaders(
    train_dataset,
    validation_dataset,
):

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    return (
        train_loader,
        validation_loader,
    )


# ============================================================
# Training epoch
# ============================================================

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
):

    model.train()

    total_loss = 0.0
    total_translation_loss = 0.0
    total_rotation_loss = 0.0

    num_batches = len(dataloader)

    for batch_index, batch in enumerate(
        dataloader,
        start=1,
    ):

        # ----------------------------------------------------
        # Move data to device
        # ----------------------------------------------------

        images = batch["image"].to(device)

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

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        outputs = model(images)

        predicted_translation = (
            outputs["translation"]
        )

        predicted_quaternion = (
            outputs["quaternion"]
        )

        # ----------------------------------------------------
        # Calculate loss
        # ----------------------------------------------------

        losses = criterion(
            predicted_translation,
            predicted_quaternion,
            target_translation,
            target_quaternion,
        )

        loss = losses["total"]

        # ----------------------------------------------------
        # Backward pass
        # ----------------------------------------------------

        optimizer.zero_grad()

        loss.backward()

        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        # ----------------------------------------------------
        # Optimizer update
        # ----------------------------------------------------

        optimizer.step()

        # ----------------------------------------------------
        # Accumulate losses
        # ----------------------------------------------------

        total_loss += loss.item()

        total_translation_loss += (
            losses["translation"].item()
        )

        total_rotation_loss += (
            losses["rotation"].item()
        )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            batch_index == 1
            or batch_index % 20 == 0
            or batch_index == num_batches
        ):

            print(
                f"    Batch "
                f"{batch_index:3d}/{num_batches} | "
                f"Loss: {loss.item():.4f}"
            )

    # --------------------------------------------------------
    # Average
    # --------------------------------------------------------

    average_loss = (
        total_loss / num_batches
    )

    average_translation_loss = (
        total_translation_loss
        / num_batches
    )

    average_rotation_loss = (
        total_rotation_loss
        / num_batches
    )

    return {
        "total": average_loss,
        "translation": average_translation_loss,
        "rotation": average_rotation_loss,
    }


# ============================================================
# Validation epoch
# ============================================================

def validate(
    model,
    dataloader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0
    total_translation_loss = 0.0
    total_rotation_loss = 0.0

    num_batches = len(dataloader)

    with torch.no_grad():

        for batch in dataloader:

            # ------------------------------------------------
            # Move data
            # ------------------------------------------------

            images = batch["image"].to(device)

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
            # Forward
            # ------------------------------------------------

            outputs = model(images)

            predicted_translation = (
                outputs["translation"]
            )

            predicted_quaternion = (
                outputs["quaternion"]
            )

            # ------------------------------------------------
            # Loss
            # ------------------------------------------------

            losses = criterion(
                predicted_translation,
                predicted_quaternion,
                target_translation,
                target_quaternion,
            )

            total_loss += (
                losses["total"].item()
            )

            total_translation_loss += (
                losses["translation"].item()
            )

            total_rotation_loss += (
                losses["rotation"].item()
            )

    # --------------------------------------------------------
    # Average
    # --------------------------------------------------------

    average_loss = (
        total_loss / num_batches
    )

    average_translation_loss = (
        total_translation_loss
        / num_batches
    )

    average_rotation_loss = (
        total_rotation_loss
        / num_batches
    )

    return {
        "total": average_loss,
        "translation": average_translation_loss,
        "rotation": average_rotation_loss,
    }


# ============================================================
# Save checkpoint
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    train_loss,
    validation_loss,
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
    }

    torch.save(
        checkpoint,
        path,
    )


# ============================================================
# Plot training curves
# ============================================================

def plot_training_curves(history):

    epochs = range(
        1,
        len(history["train_total"]) + 1,
    )

    # --------------------------------------------------------
    # Total loss
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_total"],
        label="Train Loss",
    )

    plt.plot(
        epochs,
        history["validation_total"],
        label="Validation Loss",
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title(
        "Training and Validation Loss"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "training_loss.png",
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------------
    # Translation loss
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_translation"],
        label="Train Translation",
    )

    plt.plot(
        epochs,
        history["validation_translation"],
        label="Validation Translation",
    )

    plt.xlabel("Epoch")

    plt.ylabel("Translation Loss")

    plt.title(
        "Translation Loss"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "translation_loss.png",
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------------
    # Rotation loss
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_rotation"],
        label="Train Rotation",
    )

    plt.plot(
        epochs,
        history["validation_rotation"],
        label="Validation Rotation",
    )

    plt.xlabel("Epoch")

    plt.ylabel("Rotation Loss")

    plt.title(
        "Rotation Loss"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "rotation_loss.png",
        dpi=150,
    )

    plt.close()


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("SPACEPOSE-AI TRAINING")
    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset, validation_dataset = (
        create_datasets()
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader, validation_loader = (
        create_dataloaders(
            train_dataset,
            validation_dataset,
        )
    )

    print(
        f"\nTraining batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches: "
        f"{len(validation_loader)}"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "\nCreating PoseResNet18..."
    )

    model = PoseResNet18(
        pretrained=False
    ).to(device)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = PoseLoss(
        translation_weight=TRANSLATION_WEIGHT,
        rotation_weight=ROTATION_WEIGHT,
    ).to(device)

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"\nTrainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    print(
        f"Epochs: {EPOCHS}"
    )

    print(
        f"Learning rate: {LEARNING_RATE}"
    )

    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    history = {
        "train_total": [],
        "validation_total": [],
        "train_translation": [],
        "validation_translation": [],
        "train_rotation": [],
        "validation_rotation": [],
        "learning_rate": [],
    }

    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    best_validation_loss = float(
        "inf"
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "STARTING TRAINING"
    )

    print(
        "=" * 70
    )

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        print(
            f"\n{'=' * 70}"
        )

        print(
            f"Epoch {epoch}/{EPOCHS}"
        )

        print(
            f"{'=' * 70}"
        )

        # ----------------------------------------------------
        # Current learning rate
        # ----------------------------------------------------

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print(
            f"Learning rate: "
            f"{current_lr:.8f}"
        )

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        print(
            "\nTraining..."
        )

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        print(
            "\nValidation..."
        )

        validation_metrics = validate(
            model=model,
            dataloader=validation_loader,
            criterion=criterion,
            device=device,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            validation_metrics["total"]
        )

        # ----------------------------------------------------
        # Save history
        # ----------------------------------------------------

        history["train_total"].append(
            train_metrics["total"]
        )

        history["validation_total"].append(
            validation_metrics["total"]
        )

        history["train_translation"].append(
            train_metrics["translation"]
        )

        history["validation_translation"].append(
            validation_metrics["translation"]
        )

        history["train_rotation"].append(
            train_metrics["rotation"]
        )

        history["validation_rotation"].append(
            validation_metrics["rotation"]
        )

        history["learning_rate"].append(
            current_lr
        )

        # ----------------------------------------------------
        # Print epoch summary
        # ----------------------------------------------------

        print(
            "\nEpoch summary:"
        )

        print(
            f"  Train total: "
            f"{train_metrics['total']:.6f}"
        )

        print(
            f"  Validation total: "
            f"{validation_metrics['total']:.6f}"
        )

        print(
            f"  Train translation: "
            f"{train_metrics['translation']:.6f}"
        )

        print(
            f"  Validation translation: "
            f"{validation_metrics['translation']:.6f}"
        )

        print(
            f"  Train rotation: "
            f"{train_metrics['rotation']:.6f}"
        )

        print(
            f"  Validation rotation: "
            f"{validation_metrics['rotation']:.6f}"
        )

        # ----------------------------------------------------
        # Save latest checkpoint
        # ----------------------------------------------------

        save_checkpoint(
            path=(
                CHECKPOINT_DIR
                / "last_model.pth"
            ),
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            train_loss=train_metrics["total"],
            validation_loss=validation_metrics[
                "total"
            ],
        )

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if (
            validation_metrics["total"]
            < best_validation_loss
        ):

            best_validation_loss = (
                validation_metrics["total"]
            )

            save_checkpoint(
                path=(
                    CHECKPOINT_DIR
                    / "best_model.pth"
                ),
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=train_metrics[
                    "total"
                ],
                validation_loss=validation_metrics[
                    "total"
                ],
            )

            print(
                "\n✓ New best model saved."
            )

        # ----------------------------------------------------
        # Save history
        # ----------------------------------------------------

        with open(
            RESULTS_DIR
            / "training_history.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                history,
                f,
                indent=2,
            )

        # ----------------------------------------------------
        # Update plots
        # ----------------------------------------------------

        plot_training_curves(
            history
        )

    # ========================================================
    # Training completed
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "TRAINING COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"\nBest validation loss:"
        f" {best_validation_loss:.6f}"
    )

    print(
        f"\nBest model:"
        f"\n{CHECKPOINT_DIR / 'best_model.pth'}"
    )

    print(
        f"\nLast model:"
        f"\n{CHECKPOINT_DIR / 'last_model.pth'}"
    )

    print(
        f"\nTraining history:"
        f"\n{RESULTS_DIR / 'training_history.json'}"
    )

    print(
        f"\nTraining curves:"
        f"\n{RESULTS_DIR}"
    )

    print(
        "\n✓ Training finished successfully."
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()