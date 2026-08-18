import json
from pathlib import Path


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

SPLIT_DIR = PROJECT_ROOT / "splits"


# ============================================================
# Configuration
# ============================================================

CONFIG = {
    "roe1": {
        "trajectory": "roe1",
        "domain": "synthetic",
    },
    "roe2": {
        "trajectory": "roe2",
        "domain": "synthetic",
    },
}


# ============================================================
# Load annotations
# ============================================================

def load_annotations(trajectory):

    annotation_file = (
        DATASET_ROOT
        / trajectory
        / f"{trajectory}.json"
    )

    if not annotation_file.exists():

        raise FileNotFoundError(
            f"Annotation file not found:\n"
            f"{annotation_file}"
        )

    with open(
        annotation_file,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# ============================================================
# Create samples
# ============================================================

def create_samples(
    trajectory,
    domain,
):

    annotations = load_annotations(
        trajectory
    )

    image_dir = (
        DATASET_ROOT
        / trajectory
        / domain
        / "images"
    )

    if not image_dir.exists():

        raise FileNotFoundError(
            f"Image directory not found:\n"
            f"{image_dir}"
        )

    samples = []

    for annotation in annotations:

        filename = annotation[
            "filename"
        ]

        image_path = (
            image_dir / filename
        )

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path}"
            )

        samples.append(
            {
                "filename": filename,

                "trajectory": trajectory,

                "domain": domain,

                "translation": annotation[
                    "r_Vo2To_vbs_true"
                ],

                "quaternion": annotation[
                    "q_vbs2tango_true"
                ],
            }
        )

    return samples


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)

    print(
        "CREATING COMBINED TRAINING DATASET"
    )

    print("=" * 70)

    print(
        f"\nDataset root:"
        f"\n{DATASET_ROOT}"
    )

    all_samples = []

    # --------------------------------------------------------
    # Load ROE1
    # --------------------------------------------------------

    print(
        "\nLoading ROE1 / SYNTHETIC..."
    )

    roe1_samples = create_samples(
        "roe1",
        "synthetic",
    )

    print(
        f"ROE1 samples: "
        f"{len(roe1_samples)}"
    )

    all_samples.extend(
        roe1_samples
    )

    # --------------------------------------------------------
    # Load ROE2
    # --------------------------------------------------------

    print(
        "\nLoading ROE2 / SYNTHETIC..."
    )

    roe2_samples = create_samples(
        "roe2",
        "synthetic",
    )

    print(
        f"ROE2 samples: "
        f"{len(roe2_samples)}"
    )

    all_samples.extend(
        roe2_samples
    )

    # --------------------------------------------------------
    # Check duplicates
    # --------------------------------------------------------

    identifiers = [

        (
            sample["trajectory"],

            sample["domain"],

            sample["filename"],
        )

        for sample in all_samples
    ]

    if len(
        identifiers
    ) != len(
        set(identifiers)
    ):

        raise ValueError(
            "Duplicate samples detected."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        SPLIT_DIR
        / "train_combined.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            all_samples,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "COMBINED DATASET SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        f"ROE1 Synthetic: "
        f"{len(roe1_samples)}"
    )

    print(
        f"ROE2 Synthetic: "
        f"{len(roe2_samples)}"
    )

    print(
        f"Total: "
        f"{len(all_samples)}"
    )

    print(
        "\nSaved to:"
    )

    print(
        output_file
    )

    print(
        "\n✓ Combined training split created."
    )


if __name__ == "__main__":
    main()