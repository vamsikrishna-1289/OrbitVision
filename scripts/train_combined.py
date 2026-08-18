import sys
from pathlib import Path

# ============================================================
# Make project root importable
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Imports
# ============================================================

import json
import time
import copy

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from src.models.pose_resnet import PoseResNet18
from src.losses.pose_loss import PoseLoss


# ============================================================
# Paths
# ============================================================

DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

TRAIN_SPLIT = (
    PROJECT_ROOT
    / "splits"
    / "train_combined.json"
)

VALIDATION_SPLIT = (
    PROJECT_ROOT
    / "splits"
    / "validation.json"
)

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "combined_training"
)

CHECKPOINT_DIR = (
    EXPERIMENT_DIR
    / "checkpoints"
)

RESULTS_DIR = (
    EXPERIMENT_DIR
    / "results"
)


# ============================================================
# Training configuration
# ============================================================

IMAGE_SIZE = 224

BATCH_SIZE = 16

NUM_WORKERS = 0

EPOCHS = 20

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

TRANSLATION_WEIGHT = 1.0

ROTATION_WEIGHT = 1.0

PRINT_EVERY = 20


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
# Letterbox resize
# ============================================================

class LetterboxResize:

    def __init__(self, size=224):

        self.size = size

    def __call__(self, image):

        width, height = image.size

        scale = min(
            self.size / width,
            self.size / height,
        )

        new_width = round(width * scale)

        new_height = round(height * scale)

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR,
        )

        canvas = Image.new(
            "RGB",
            (self.size, self.size),
            (0, 0, 0),
        )

        left = (
            self.size - new_width
        ) // 2

        top = (
            self.size - new_height
        ) // 2

        canvas.paste(
            image,
            (left, top),
        )

        return canvas


# ============================================================
# Combined SHIRT Dataset
# ============================================================

class CombinedSHIRTDataset(Dataset):

    """
    Dataset that reads samples directly from
    train_combined.json / validation.json.

    Expected sample format:

    {
        "filename": "...",
        "trajectory": "roe1",
        "domain": "synthetic",
        "translation": [x, y, z],
        "quaternion": [qw, qx, qy, qz]
    }
    """

    def __init__(
        self,
        split_file,
        dataset_root,
        image_size=224,
    ):

        self.split_file = Path(split_file)

        self.dataset_root = Path(dataset_root)

        self.image_size = image_size

        if not self.split_file.exists():

            raise FileNotFoundError(
                f"Split file not found:\n"
                f"{self.split_file}"
            )

        if not self.dataset_root.exists():

            raise FileNotFoundError(
                f"Dataset root not found:\n"
                f"{self.dataset_root}"
            )

        # ----------------------------------------------------
        # Load split
        # ----------------------------------------------------

        with open(
            self.split_file,
            "r",
            encoding="utf-8",
        ) as f:

            self.samples = json.load(f)

        if not isinstance(
            self.samples,
            list,
        ):

            raise ValueError(
                "Split file must contain a list."
            )

        # ----------------------------------------------------
        # Transform
        # ----------------------------------------------------

        self.transform = transforms.Compose(
            [
                LetterboxResize(
                    size=image_size
                ),
                transforms.ToTensor(),
            ]
        )

        # ----------------------------------------------------
        # Validate samples
        # ----------------------------------------------------

        self._validate_samples()

    # ========================================================
    # Validate
    # ========================================================

    def _validate_samples(self):

        required_fields = {
            "filename",
            "trajectory",
            "domain",
            "translation",
            "quaternion",
        }

        for index, sample in enumerate(
            self.samples
        ):

            missing = (
                required_fields
                - sample.keys()
            )

            if missing:

                raise ValueError(
                    f"Sample {index} missing fields: "
                    f"{missing}"
                )

            if len(
                sample["translation"]
            ) != 3:

                raise ValueError(
                    f"Invalid translation "
                    f"at sample {index}"
                )

            if len(
                sample["quaternion"]
            ) != 4:

                raise ValueError(
                    f"Invalid quaternion "
                    f"at sample {index}"
                )

    # ========================================================
    # Length
    # ========================================================

    def __len__(self):

        return len(self.samples)

    # ========================================================
    # Get item
    # ========================================================

    def __getitem__(self, index):

        sample = self.samples[index]

        filename = sample["filename"]

        trajectory = sample["trajectory"]

        domain = sample["domain"]

        # ----------------------------------------------------
        # Image path
        # ----------------------------------------------------

        image_path = (
            self.dataset_root
            / trajectory
            / domain
            / "images"
            / filename
        )

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path}"
            )

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        image = Image.open(
            image_path
        ).convert("RGB")

        # ----------------------------------------------------
        # Transform
        # ----------------------------------------------------

        image = self.transform(image)

        # ----------------------------------------------------
        # Translation
        # ----------------------------------------------------

        translation = torch.tensor(
            sample["translation"],
            dtype=torch.float32,
        )

        # ----------------------------------------------------
        # Quaternion
        # ----------------------------------------------------

        quaternion = torch.tensor(
            sample["quaternion"],
            dtype=torch.float32,
        )

        # Normalize quaternion
        quaternion = (
            torch.nn.functional.normalize(
                quaternion,
                p=2,
                dim=0,
            )
        )

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # Return tensors first.
        # Metadata is returned separately.
        # ----------------------------------------------------

        return {
            "image": image,
            "translation": translation,
            "quaternion": quaternion,
            "filename": filename,
            "trajectory": trajectory,
            "domain": domain,
        }


# ============================================================
# Move tensor batch to device
# ============================================================

def move_batch_to_device(
    batch,
    device,
):

    images = batch["image"].to(
        device,
        non_blocking=True,
    )

    translations = batch[
        "translation"
    ].to(
        device,
        non_blocking=True,
    )

    quaternions = batch[
        "quaternion"
    ].to(
        device,
        non_blocking=True,
    )

    return (
        images,
        translations,
        quaternions,
    )


# ============================================================
# Train one epoch
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch,
):

    model.train()

    total_loss = 0.0

    total_translation = 0.0

    total_rotation = 0.0

    num_samples = 0

    start_time = time.time()

    for batch_index, batch in enumerate(
        loader,
        start=1,
    ):

        # ----------------------------------------------------
        # Get ONLY tensor targets
        # ----------------------------------------------------

        images, target_translation, target_quaternion = (
            move_batch_to_device(
                batch,
                device,
            )
        )

        batch_size = images.size(0)

        # ----------------------------------------------------
        # Clear gradients
        # ----------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        predictions = model(images)

        # ----------------------------------------------------
        # PoseResNet18 returns:
        #
        # predicted_translation
        # predicted_quaternion
        # ----------------------------------------------------

        predicted_translation = (
            predictions["translation"]
            if isinstance(predictions, dict)
            else predictions[0]
        )

        predicted_quaternion = (
            predictions["quaternion"]
            if isinstance(predictions, dict)
            else predictions[1]
        )

        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        losses = criterion(
            predicted_translation,
            predicted_quaternion,
            target_translation,
            target_quaternion,
        )

        loss = losses["total"]

        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        loss.backward()

        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        # ----------------------------------------------------
        # Optimizer
        # ----------------------------------------------------

        optimizer.step()

        # ----------------------------------------------------
        # Accumulate
        # ----------------------------------------------------

        total_loss += (
            loss.item()
            * batch_size
        )

        total_translation += (
            losses["translation"].item()
            * batch_size
        )

        total_rotation += (
            losses["rotation"].item()
            * batch_size
        )

        num_samples += batch_size

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        if (
            batch_index == 1
            or batch_index % PRINT_EVERY == 0
            or batch_index == len(loader)
        ):

            print(
                f"    Batch "
                f"{batch_index:3d}/"
                f"{len(loader)}"
                f" | Loss: "
                f"{loss.item():.6f}"
            )

    elapsed = (
        time.time()
        - start_time
    )

    return {
        "total": total_loss / num_samples,
        "translation": (
            total_translation
            / num_samples
        ),
        "rotation": (
            total_rotation
            / num_samples
        ),
        "time": elapsed,
    }


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0

    total_translation = 0.0

    total_rotation = 0.0

    num_samples = 0

    for batch in loader:

        images, target_translation, target_quaternion = (
            move_batch_to_device(
                batch,
                device,
            )
        )

        batch_size = images.size(0)

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        predictions = model(images)

        predicted_translation = (
            predictions["translation"]
            if isinstance(predictions, dict)
            else predictions[0]
        )

        predicted_quaternion = (
            predictions["quaternion"]
            if isinstance(predictions, dict)
            else predictions[1]
        )

        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        losses = criterion(
            predicted_translation,
            predicted_quaternion,
            target_translation,
            target_quaternion,
        )

        total_loss += (
            losses["total"].item()
            * batch_size
        )

        total_translation += (
            losses["translation"].item()
            * batch_size
        )

        total_rotation += (
            losses["rotation"].item()
            * batch_size
        )

        num_samples += batch_size

    return {
        "total": total_loss / num_samples,
        "translation": (
            total_translation
            / num_samples
        ),
        "rotation": (
            total_rotation
            / num_samples
        ),
    }


# ============================================================
# Save checkpoint
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    train_metrics,
    validation_metrics,
    best_validation_loss,
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict()
            if scheduler is not None
            else None,

        "train_metrics":
            train_metrics,

        "validation_metrics":
            validation_metrics,

        "best_validation_loss":
            best_validation_loss,

    }

    torch.save(
        checkpoint,
        path,
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)

    print(
        "SPACEPOSE-AI"
    )

    print(
        "COMBINED ROE1 + ROE2 TRAINING"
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
    # Paths
    # --------------------------------------------------------

    print(
        f"\nDataset root:"
        f"\n{DATASET_ROOT}"
    )

    print(
        f"\nTraining split:"
        f"\n{TRAIN_SPLIT}"
    )

    print(
        f"\nValidation split:"
        f"\n{VALIDATION_SPLIT}"
    )

    print(
        f"\nExperiment directory:"
        f"\n{EXPERIMENT_DIR}"
    )

    # --------------------------------------------------------
    # Create directories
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
    # Check files
    # --------------------------------------------------------

    if not TRAIN_SPLIT.exists():

        raise FileNotFoundError(
            f"Training split not found:\n"
            f"{TRAIN_SPLIT}"
        )

    if not VALIDATION_SPLIT.exists():

        raise FileNotFoundError(
            f"Validation split not found:\n"
            f"{VALIDATION_SPLIT}"
        )

    # --------------------------------------------------------
    # Training dataset
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "LOADING TRAINING DATASET"
    )

    print("=" * 70)

    train_dataset = CombinedSHIRTDataset(
        split_file=TRAIN_SPLIT,
        dataset_root=DATASET_ROOT,
        image_size=IMAGE_SIZE,
    )

    print(
        f"Training samples: "
        f"{len(train_dataset)}"
    )

    # --------------------------------------------------------
    # Validation dataset
    # --------------------------------------------------------

    print(
        "\nLoading validation dataset..."
    )

    validation_dataset = CombinedSHIRTDataset(
        split_file=VALIDATION_SPLIT,
        dataset_root=DATASET_ROOT,
        image_size=IMAGE_SIZE,
    )

    print(
        f"Validation samples: "
        f"{len(validation_dataset)}"
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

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

    print(
        f"\nBatch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"Training batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches: "
        f"{len(validation_loader)}"
    )

    # --------------------------------------------------------
    # Test one batch BEFORE training
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "TESTING FIRST BATCH"
    )

    print("=" * 70)

    first_batch = next(
        iter(train_loader)
    )

    print(
        f"Image shape: "
        f"{tuple(first_batch['image'].shape)}"
    )

    print(
        f"Translation shape: "
        f"{tuple(first_batch['translation'].shape)}"
    )

    print(
        f"Quaternion shape: "
        f"{tuple(first_batch['quaternion'].shape)}"
    )

    print(
        f"Filename type: "
        f"{type(first_batch['filename'][0])}"
    )

    print(
        f"Trajectory type: "
        f"{type(first_batch['trajectory'][0])}"
    )

    print(
        f"Domain type: "
        f"{type(first_batch['domain'][0])}"
    )

    assert (
        first_batch["image"].ndim == 4
    )

    assert (
        first_batch["translation"].ndim
        == 2
    )

    assert (
        first_batch["quaternion"].ndim
        == 2
    )

    assert (
        first_batch["translation"].shape[1]
        == 3
    )

    assert (
        first_batch["quaternion"].shape[1]
        == 4
    )

    print(
        "\n✓ First batch validation PASSED"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "CREATING POSE RESNET-18"
    )

    print("=" * 70)

    model = PoseResNet18(
        pretrained=True
    )

    model = model.to(device)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = PoseLoss(
        translation_weight=
            TRANSLATION_WEIGHT,

        rotation_weight=
            ROTATION_WEIGHT,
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

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=1e-6,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "STARTING TRAINING"
    )

    print("=" * 70)

    print(
        f"\nEpochs: {EPOCHS}"
    )

    print(
        f"Initial learning rate: "
        f"{LEARNING_RATE}"
    )

    best_validation_loss = float(
        "inf"
    )

    best_epoch = 0

    history = []

    # ========================================================
    # Epoch loop
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        current_lr = optimizer.param_groups[0][
            "lr"
        ]

        print(
            "\n" + "=" * 70
        )

        print(
            f"Epoch {epoch}/{EPOCHS}"
        )

        print(
            f"Learning rate: "
            f"{current_lr:.8f}"
        )

        print(
            "=" * 70
        )

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        print(
            "Training..."
        )

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        print(
            "\nValidation..."
        )

        validation_metrics = validate(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step()

        # ----------------------------------------------------
        # Summary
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

        print(
            f"  Epoch time: "
            f"{train_metrics['time']:.1f}s"
        )

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        epoch_record = {

            "epoch": epoch,

            "learning_rate":
                current_lr,

            "train":
                train_metrics,

            "validation":
                validation_metrics,
        }

        history.append(
            epoch_record
        )

        # ----------------------------------------------------
        # Last checkpoint
        # ----------------------------------------------------

        save_checkpoint(
            path=(
                CHECKPOINT_DIR
                / "last_model.pth"
            ),

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            epoch=epoch,

            train_metrics=train_metrics,

            validation_metrics=
                validation_metrics,

            best_validation_loss=
                best_validation_loss,
        )

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        if (
            validation_metrics["total"]
            < best_validation_loss
        ):

            best_validation_loss = (
                validation_metrics["total"]
            )

            best_epoch = epoch

            save_checkpoint(
                path=(
                    CHECKPOINT_DIR
                    / "best_model.pth"
                ),

                model=model,

                optimizer=optimizer,

                scheduler=scheduler,

                epoch=epoch,

                train_metrics=train_metrics,

                validation_metrics=
                    validation_metrics,

                best_validation_loss=
                    best_validation_loss,
            )

            print(
                "\n✓ New best model saved."
            )

            print(
                f"  Best validation loss: "
                f"{best_validation_loss:.6f}"
            )

    # ========================================================
    # Save history
    # ========================================================

    history_file = (
        RESULTS_DIR
        / "training_history.json"
    )

    with open(
        history_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            history,
            f,
            indent=2,
        )

    # ========================================================
    # Final output
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "TRAINING COMPLETED"
    )

    print("=" * 70)

    print(
        f"\nBest epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_validation_loss:.6f}"
    )

    print(
        "\nBest model:"
    )

    print(
        CHECKPOINT_DIR
        / "best_model.pth"
    )

    print(
        "\nLast model:"
    )

    print(
        CHECKPOINT_DIR
        / "last_model.pth"
    )

    print(
        "\nTraining history:"
    )

    print(
        history_file
    )

    print(
        "\n✓ Combined training completed successfully."
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    main()