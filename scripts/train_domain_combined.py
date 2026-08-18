import sys
import json
import time
import random
from pathlib import Path

# ==========================================================
# PROJECT ROOT
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================================
# IMPORTS
# ==========================================================

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from src.models.pose_resnet import PoseResNet18
from src.losses.pose_loss import PoseLoss


# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_ROOT = (
    PROJECT_ROOT.parent / "shirtv1"
)

TRAIN_SPLIT = (
    PROJECT_ROOT
    / "splits"
    / "train_domain_combined.json"
)

# Use the existing validation split
VALIDATION_SPLIT = (
    PROJECT_ROOT
    / "splits"
    / "validation.json"
)

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "domain_combined_training"
)

CHECKPOINT_DIR = (
    EXPERIMENT_DIR
    / "checkpoints"
)

RESULTS_DIR = (
    EXPERIMENT_DIR
    / "results"
)

HISTORY_FILE = (
    RESULTS_DIR
    / "training_history.json"
)


# ==========================================================
# HYPERPARAMETERS
# ==========================================================

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 20

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

SEED = 42

PRINT_EVERY = 20


# ==========================================================
# RANDOM SEED
# ==========================================================

def set_seed(seed):

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
# LETTERBOX RESIZE
# ==========================================================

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


# ==========================================================
# ALL-DOMAIN DATASET
# ==========================================================

class DomainCombinedDataset(Dataset):

    """
    Dataset for:

        ROE1 Synthetic
        ROE2 Synthetic
        ROE1 Lightbox
        ROE2 Lightbox

    Expected split format:

    [
        {
            "trajectory": "roe1",
            "domain": "synthetic",
            "filename": "img000001.jpg"
        },
        ...
    ]

    """

    def __init__(
        self,
        dataset_root,
        split_file,
        image_size=224,
    ):

        self.dataset_root = Path(
            dataset_root
        )

        self.split_file = Path(
            split_file
        )

        self.image_size = image_size

        if not self.dataset_root.exists():

            raise FileNotFoundError(
                f"Dataset root not found:\n"
                f"{self.dataset_root}"
            )

        if not self.split_file.exists():

            raise FileNotFoundError(
                f"Split file not found:\n"
                f"{self.split_file}"
            )

        # --------------------------------------------------
        # Load split
        # --------------------------------------------------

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
                "Split JSON must contain a list."
            )

        # --------------------------------------------------
        # Transform
        # --------------------------------------------------

        self.transform = transforms.Compose(
            [
                LetterboxResize(
                    size=image_size
                ),
                transforms.ToTensor(),
            ]
        )

        # --------------------------------------------------
        # Validate
        # --------------------------------------------------

        self._validate_samples()

    # ======================================================
    # VALIDATION
    # ======================================================

    def _validate_samples(self):

        required = {
            "trajectory",
            "domain",
            "filename",
        }

        for index, sample in enumerate(
            self.samples
        ):

            missing = (
                required
                - sample.keys()
            )

            if missing:

                raise ValueError(
                    f"Sample {index} missing "
                    f"fields: {missing}"
                )

            trajectory = sample[
                "trajectory"
            ]

            domain = sample[
                "domain"
            ]

            if trajectory not in {
                "roe1",
                "roe2",
            }:

                raise ValueError(
                    f"Invalid trajectory "
                    f"at sample {index}: "
                    f"{trajectory}"
                )

            if domain not in {
                "synthetic",
                "lightbox",
            }:

                raise ValueError(
                    f"Invalid domain "
                    f"at sample {index}: "
                    f"{domain}"
                )

    # ======================================================
    # LENGTH
    # ======================================================

    def __len__(self):

        return len(
            self.samples
        )

    # ======================================================
    # GET ITEM
    # ======================================================

    def __getitem__(self, index):

        sample = self.samples[index]

        trajectory = sample[
            "trajectory"
        ]

        domain = sample[
            "domain"
        ]

        filename = sample[
            "filename"
        ]

        # --------------------------------------------------
        # Determine paths
        # --------------------------------------------------

        trajectory_root = (
            self.dataset_root
            / trajectory
        )

        image_dir = (
            trajectory_root
            / domain
            / "images"
        )

        annotation_file = (
            trajectory_root
            / f"{trajectory}.json"
        )

        image_path = (
            image_dir
            / filename
        )

        # --------------------------------------------------
        # Load annotation
        # --------------------------------------------------

        with open(
            annotation_file,
            "r",
            encoding="utf-8",
        ) as f:

            annotations = json.load(f)

        # --------------------------------------------------
        # Find annotation
        # --------------------------------------------------

        annotation = None

        for item in annotations:

            if item["filename"] == filename:

                annotation = item

                break

        if annotation is None:

            raise FileNotFoundError(
                f"Annotation not found for:\n"
                f"{filename}\n"
                f"in {annotation_file}"
            )

        # --------------------------------------------------
        # Load image
        # --------------------------------------------------

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path}"
            )

        image = Image.open(
            image_path
        ).convert("RGB")

        image = self.transform(
            image
        )

        # --------------------------------------------------
        # Translation
        # --------------------------------------------------

        translation = torch.tensor(
            annotation[
                "r_Vo2To_vbs_true"
            ],
            dtype=torch.float32,
        )

        # --------------------------------------------------
        # Quaternion
        # --------------------------------------------------

        quaternion = torch.tensor(
            annotation[
                "q_vbs2tango_true"
            ],
            dtype=torch.float32,
        )

        # --------------------------------------------------
        # Return
        # --------------------------------------------------

        return {
            "image": image,
            "translation": translation,
            "quaternion": quaternion,
            "filename": filename,
            "trajectory": trajectory,
            "domain": domain,
        }


# ==========================================================
# MODEL OUTPUT HANDLER
# ==========================================================

def extract_predictions(outputs):

    """
    Supports either:

        tuple/list:
            translation, quaternion

    or:

        dictionary:
            {
                "translation": ...,
                "quaternion": ...
            }
    """

    if isinstance(
        outputs,
        dict,
    ):

        predicted_translation = (
            outputs["translation"]
        )

        predicted_quaternion = (
            outputs["quaternion"]
        )

    elif isinstance(
        outputs,
        (tuple, list),
    ):

        predicted_translation = (
            outputs[0]
        )

        predicted_quaternion = (
            outputs[1]
        )

    else:

        raise TypeError(
            "Unexpected model output type: "
            f"{type(outputs)}"
        )

    return (
        predicted_translation,
        predicted_quaternion,
    )


# ==========================================================
# TRAIN ONE EPOCH
# ==========================================================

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

    num_batches = len(loader)

    print("Training...")

    for batch_index, batch in enumerate(
        loader,
        start=1,
    ):

        images = batch[
            "image"
        ].to(device)

        target_translation = batch[
            "translation"
        ].to(device)

        target_quaternion = batch[
            "quaternion"
        ].to(device)

        # --------------------------------------------------
        # Forward
        # --------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(
            images
        )

        (
            predicted_translation,
            predicted_quaternion,
        ) = extract_predictions(
            outputs
        )

        # --------------------------------------------------
        # Loss
        # --------------------------------------------------

        losses = criterion(
            predicted_translation,
            predicted_quaternion,
            target_translation,
            target_quaternion,
        )

        loss = losses[
            "total"
        ]

        # --------------------------------------------------
        # Backward
        # --------------------------------------------------

        loss.backward()

        optimizer.step()

        # --------------------------------------------------
        # Statistics
        # --------------------------------------------------

        batch_size = (
            images.size(0)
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

        # --------------------------------------------------
        # Progress
        # --------------------------------------------------

        if (
            batch_index == 1
            or batch_index % PRINT_EVERY == 0
            or batch_index == num_batches
        ):

            print(
                f"    Batch "
                f"{batch_index:3d}/{num_batches} "
                f"| Loss: "
                f"{loss.item():.6f}"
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
    }


# ==========================================================
# VALIDATION
# ==========================================================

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

    print("Validation...")

    for batch in loader:

        images = batch[
            "image"
        ].to(device)

        target_translation = batch[
            "translation"
        ].to(device)

        target_quaternion = batch[
            "quaternion"
        ].to(device)

        # --------------------------------------------------
        # Forward
        # --------------------------------------------------

        outputs = model(
            images
        )

        (
            predicted_translation,
            predicted_quaternion,
        ) = extract_predictions(
            outputs
        )

        # --------------------------------------------------
        # Loss
        # --------------------------------------------------

        losses = criterion(
            predicted_translation,
            predicted_quaternion,
            target_translation,
            target_quaternion,
        )

        batch_size = (
            images.size(0)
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


# ==========================================================
# SAVE CHECKPOINT
# ==========================================================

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
            scheduler.state_dict(),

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


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print("SPACEPOSE-AI")
    print("ALL-DOMAIN TRAINING")
    print("=" * 70)

    # ------------------------------------------------------
    # Seed
    # ------------------------------------------------------

    set_seed(SEED)

    # ------------------------------------------------------
    # Device
    # ------------------------------------------------------

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    # ------------------------------------------------------
    # Paths
    # ------------------------------------------------------

    print(
        f"\nDataset root:\n"
        f"{DATASET_ROOT}"
    )

    print(
        f"\nTraining split:\n"
        f"{TRAIN_SPLIT}"
    )

    print(
        f"\nValidation split:\n"
        f"{VALIDATION_SPLIT}"
    )

    print(
        f"\nExperiment directory:\n"
        f"{EXPERIMENT_DIR}"
    )

    # ------------------------------------------------------
    # Create directories
    # ------------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------
    # Load training dataset
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("LOADING ALL-DOMAIN TRAINING DATASET")
    print("=" * 70)

    train_dataset = (
        DomainCombinedDataset(
            dataset_root=DATASET_ROOT,
            split_file=TRAIN_SPLIT,
            image_size=IMAGE_SIZE,
        )
    )

    print(
        f"Training samples: "
        f"{len(train_dataset)}"
    )

    # ------------------------------------------------------
    # Domain counts
    # ------------------------------------------------------

    domain_counts = {}

    for sample in train_dataset.samples:

        key = (
            sample["trajectory"],
            sample["domain"],
        )

        domain_counts[key] = (
            domain_counts.get(
                key,
                0,
            )
            + 1
        )

    print("\nTraining composition:")

    for (
        trajectory,
        domain,
    ), count in sorted(
        domain_counts.items()
    ):

        print(
            f"  {trajectory.upper():5s} "
            f"{domain.upper():10s}: "
            f"{count}"
        )

    # ------------------------------------------------------
    # Validation dataset
    # ------------------------------------------------------

    print(
        "\nLoading validation dataset..."
    )

    validation_dataset = (
        DomainCombinedDataset(
            dataset_root=DATASET_ROOT,
            split_file=VALIDATION_SPLIT,
            image_size=IMAGE_SIZE,
        )
    )

    print(
        f"Validation samples: "
        f"{len(validation_dataset)}"
    )

    # ------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------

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

    # ------------------------------------------------------
    # Model
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("CREATING POSE RESNET-18")
    print("=" * 70)

    model = PoseResNet18(
        pretrained=True
    ).to(device)

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    # ------------------------------------------------------
    # Loss
    # ------------------------------------------------------

    criterion = PoseLoss(
        translation_weight=1.0,
        rotation_weight=1.0,
    ).to(device)

    # ------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=1e-6,
    )

    # ------------------------------------------------------
    # Training history
    # ------------------------------------------------------

    history = []

    best_validation_loss = float(
        "inf"
    )

    best_epoch = 0

    # ------------------------------------------------------
    # Start training
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING ALL-DOMAIN TRAINING")
    print("=" * 70)

    print(
        f"\nEpochs: "
        f"{EPOCHS}"
    )

    print(
        f"Initial learning rate: "
        f"{LEARNING_RATE}"
    )

    # ------------------------------------------------------
    # Epoch loop
    # ------------------------------------------------------

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        start_time = time.time()

        current_lr = (
            optimizer.param_groups[0][
                "lr"
            ]
        )

        print("\n" + "=" * 70)

        print(
            f"Epoch {epoch}/{EPOCHS}"
        )

        print(
            f"Learning rate: "
            f"{current_lr:.8f}"
        )

        print("=" * 70)

        # --------------------------------------------------
        # Train
        # --------------------------------------------------

        train_metrics = (
            train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
            )
        )

        print(
            "\nValidation..."
        )

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        validation_metrics = validate(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        # --------------------------------------------------
        # Scheduler
        # --------------------------------------------------

        scheduler.step()

        # --------------------------------------------------
        # Epoch time
        # --------------------------------------------------

        epoch_time = (
            time.time()
            - start_time
        )

        # --------------------------------------------------
        # Summary
        # --------------------------------------------------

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
            f"{epoch_time:.1f}s"
        )

        # --------------------------------------------------
        # History
        # --------------------------------------------------

        epoch_record = {

            "epoch": epoch,

            "learning_rate":
                current_lr,

            "train":
                train_metrics,

            "validation":
                validation_metrics,

            "epoch_time":
                epoch_time,

        }

        history.append(
            epoch_record
        )

        # --------------------------------------------------
        # Save history
        # --------------------------------------------------

        with open(
            HISTORY_FILE,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                history,
                f,
                indent=2,
            )

        # --------------------------------------------------
        # Last model
        # --------------------------------------------------

        last_checkpoint = (
            CHECKPOINT_DIR
            / "last_model.pth"
        )

        save_checkpoint(
            path=last_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            best_validation_loss=best_validation_loss,
        )

        # --------------------------------------------------
        # Best model
        # --------------------------------------------------

        current_validation_loss = (
            validation_metrics[
                "total"
            ]
        )

        if (
            current_validation_loss
            < best_validation_loss
        ):

            best_validation_loss = (
                current_validation_loss
            )

            best_epoch = epoch

            best_checkpoint = (
                CHECKPOINT_DIR
                / "best_model.pth"
            )

            save_checkpoint(
                path=best_checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                best_validation_loss=best_validation_loss,
            )

            print(
                "\n✓ New best model saved."
            )

            print(
                f"  Best validation loss: "
                f"{best_validation_loss:.6f}"
            )

    # ------------------------------------------------------
    # Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("ALL-DOMAIN TRAINING COMPLETED")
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
        f"\nBest model:\n"
        f"{CHECKPOINT_DIR / 'best_model.pth'}"
    )

    print(
        f"\nLast model:\n"
        f"{CHECKPOINT_DIR / 'last_model.pth'}"
    )

    print(
        f"\nTraining history:\n"
        f"{HISTORY_FILE}"
    )

    print(
        "\n✓ All-domain training "
        "completed successfully."
    )


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    main()