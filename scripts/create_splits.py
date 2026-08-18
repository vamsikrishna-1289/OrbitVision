import json
from pathlib import Path


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# shirtv1 is beside SpacePose-AI
DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

SPLIT_DIR = PROJECT_ROOT / "splits"


# ============================================================
# Dataset configuration
# ============================================================

CONFIG = {
    "train": {
        "trajectory": "roe1",
        "domain": "synthetic",
    },
    "validation": {
        "trajectory": "roe2",
        "domain": "synthetic",
    },
    "test_lightbox_roe2": {
        "trajectory": "roe2",
        "domain": "lightbox",
    },
    "test_lightbox_roe1": {
        "trajectory": "roe1",
        "domain": "lightbox",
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

def create_samples(trajectory, domain):

    annotations = load_annotations(trajectory)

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

        filename = annotation["filename"]

        image_path = image_dir / filename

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
# Validate split
# ============================================================

def validate_split(split_name, samples):

    if len(samples) == 0:
        raise ValueError(
            f"{split_name} is empty."
        )

    identifiers = [
        (
            sample["trajectory"],
            sample["domain"],
            sample["filename"],
        )
        for sample in samples
    ]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError(
            f"Duplicate samples detected in "
            f"{split_name}."
        )

    for sample in samples:

        if len(sample["translation"]) != 3:
            raise ValueError(
                f"Invalid translation in "
                f"{split_name}: "
                f"{sample['filename']}"
            )

        if len(sample["quaternion"]) != 4:
            raise ValueError(
                f"Invalid quaternion in "
                f"{split_name}: "
                f"{sample['filename']}"
            )


# ============================================================
# Check leakage
# ============================================================

def check_cross_split_leakage(splits):

    seen = {}

    for split_name, samples in splits.items():

        for sample in samples:

            key = (
                sample["trajectory"],
                sample["domain"],
                sample["filename"],
            )

            if key in seen:
                raise ValueError(
                    "DATA LEAKAGE DETECTED\n"
                    f"Sample: {key}\n"
                    f"First found in: {seen[key]}\n"
                    f"Found again in: {split_name}"
                )

            seen[key] = split_name

    print(
        "\nCross-split leakage check: PASSED"
    )


# ============================================================
# Save split
# ============================================================

def save_split(split_name, samples):

    output_file = (
        SPLIT_DIR / f"{split_name}.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            samples,
            f,
            indent=2,
        )

    print(
        f"{split_name:22s}: "
        f"{len(samples):4d} samples"
    )

    print(
        f"  Saved to: {output_file}"
    )


# ============================================================
# Print summary
# ============================================================

def print_summary(splits):

    print("\n" + "=" * 70)
    print("DATASET SPLIT SUMMARY")
    print("=" * 70)

    for split_name, samples in splits.items():

        trajectory = samples[0]["trajectory"]
        domain = samples[0]["domain"]

        print(
            f"{split_name:22s} | "
            f"{trajectory.upper():5s} | "
            f"{domain.upper():9s} | "
            f"{len(samples):4d}"
        )

    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("Creating SHIRT dataset splits")
    print("=" * 70)

    print(f"\nProject root:")
    print(PROJECT_ROOT)

    print(f"\nDataset root:")
    print(DATASET_ROOT)

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset root does not exist:\n"
            f"{DATASET_ROOT}"
        )

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    splits = {}

    for split_name, config in CONFIG.items():

        trajectory = config["trajectory"]
        domain = config["domain"]

        print(
            f"\nLoading "
            f"{trajectory.upper()} / "
            f"{domain.upper()}..."
        )

        samples = create_samples(
            trajectory,
            domain,
        )

        validate_split(
            split_name,
            samples,
        )

        splits[split_name] = samples

        save_split(
            split_name,
            samples,
        )

    check_cross_split_leakage(
        splits
    )

    print_summary(splits)

    total = sum(
        len(samples)
        for samples in splits.values()
    )

    print(
        f"\nTotal samples represented: "
        f"{total}"
    )

    print(
        "\n✓ Dataset splitting completed successfully."
    )


if __name__ == "__main__":
    main()