import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class LetterboxResize:
    """
    Resize an image while preserving its original aspect ratio,
    then pad it to a square canvas.

    Example:
        1920 x 1200
            ↓
        224 x 140
            ↓
        224 x 224
    """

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

        # Black square canvas
        canvas = Image.new(
            "RGB",
            (self.size, self.size),
            (0, 0, 0),
        )

        # Center the resized image
        left = (self.size - new_width) // 2
        top = (self.size - new_height) // 2

        canvas.paste(
            image,
            (left, top),
        )

        return canvas


class SHIRTDataset(Dataset):
    """
    PyTorch Dataset for the SHIRT spacecraft pose dataset.

    Supported:
        trajectory:
            - roe1
            - roe2

        domain:
            - synthetic
            - lightbox

    Each sample contains:

        image
            Tensor [3, 224, 224]

        translation
            Tensor [3]
            [x, y, z]

        quaternion
            Tensor [4]
            [qw, qx, qy, qz]

        filename
            Original image filename

        trajectory
            ROE1 or ROE2

        domain
            Synthetic or Lightbox
    """

    def __init__(
        self,
        dataset_root,
        trajectory,
        domain="synthetic",
        transform=None,
        image_size=224,
    ):
        self.dataset_root = Path(dataset_root)
        self.trajectory = trajectory
        self.domain = domain
        self.image_size = image_size

        # --------------------------------------------------
        # Validate arguments
        # --------------------------------------------------

        if trajectory not in {"roe1", "roe2"}:
            raise ValueError(
                "trajectory must be 'roe1' or 'roe2'"
            )

        if domain not in {"synthetic", "lightbox"}:
            raise ValueError(
                "domain must be 'synthetic' or 'lightbox'"
            )

        # --------------------------------------------------
        # Dataset paths
        # --------------------------------------------------

        self.trajectory_root = (
            self.dataset_root / trajectory
        )

        self.image_dir = (
            self.trajectory_root
            / domain
            / "images"
        )

        self.annotation_file = (
            self.trajectory_root
            / f"{trajectory}.json"
        )

        # --------------------------------------------------
        # Check paths
        # --------------------------------------------------

        if not self.dataset_root.exists():
            raise FileNotFoundError(
                f"Dataset root not found:\n"
                f"{self.dataset_root}"
            )

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found:\n"
                f"{self.image_dir}"
            )

        if not self.annotation_file.exists():
            raise FileNotFoundError(
                f"Annotation file not found:\n"
                f"{self.annotation_file}"
            )

        # --------------------------------------------------
        # Load annotations
        # --------------------------------------------------

        with open(
            self.annotation_file,
            "r",
            encoding="utf-8",
        ) as f:
            self.annotations = json.load(f)

        # --------------------------------------------------
        # Image transformation
        # --------------------------------------------------

        if transform is None:
            self.transform = transforms.Compose(
                [
                    LetterboxResize(
                        size=image_size
                    ),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.transform = transform

        # --------------------------------------------------
        # Validate annotations
        # --------------------------------------------------

        self._validate_annotations()

    # ======================================================
    # Annotation validation
    # ======================================================

    def _validate_annotations(self):
        """
        Validate the SHIRT JSON annotation format.
        """

        if not isinstance(
            self.annotations,
            list,
        ):
            raise ValueError(
                "Annotation JSON must contain a list."
            )

        required_fields = {
            "filename",
            "q_vbs2tango_true",
            "r_Vo2To_vbs_true",
        }

        for index, annotation in enumerate(
            self.annotations
        ):

            missing_fields = (
                required_fields
                - annotation.keys()
            )

            if missing_fields:
                raise ValueError(
                    f"Annotation {index} is missing: "
                    f"{missing_fields}"
                )

            filename = annotation[
                "filename"
            ]

            quaternion = annotation[
                "q_vbs2tango_true"
            ]

            translation = annotation[
                "r_Vo2To_vbs_true"
            ]

            if not isinstance(
                filename,
                str,
            ):
                raise ValueError(
                    f"Invalid filename at index "
                    f"{index}"
                )

            if len(quaternion) != 4:
                raise ValueError(
                    f"Invalid quaternion at index "
                    f"{index}: expected 4 values, "
                    f"got {len(quaternion)}"
                )

            if len(translation) != 3:
                raise ValueError(
                    f"Invalid translation at index "
                    f"{index}: expected 3 values, "
                    f"got {len(translation)}"
                )

    # ======================================================
    # Dataset length
    # ======================================================

    def __len__(self):
        return len(self.annotations)

    # ======================================================
    # Get one sample
    # ======================================================

    def __getitem__(self, index):

        annotation = self.annotations[index]

        filename = annotation["filename"]

        image_path = (
            self.image_dir / filename
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path}"
            )

        # --------------------------------------------------
        # Load image
        # --------------------------------------------------

        image = Image.open(
            image_path
        ).convert("RGB")

        # --------------------------------------------------
        # Apply preprocessing
        # --------------------------------------------------

        if self.transform is not None:
            image = self.transform(image)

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
        # Dataset convention:
        # [qw, qx, qy, qz]
        # --------------------------------------------------

        quaternion = torch.tensor(
            annotation[
                "q_vbs2tango_true"
            ],
            dtype=torch.float32,
        )

        # Normalize quaternion
        quaternion = F.normalize(
            quaternion,
            dim=0,
        )

        # --------------------------------------------------
        # Return sample
        # --------------------------------------------------

        return {
            "image": image,
            "translation": translation,
            "quaternion": quaternion,
            "filename": filename,
            "trajectory": self.trajectory,
            "domain": self.domain,
        }