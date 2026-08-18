import json
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

OUTPUT_FILE = PROJECT_ROOT / "splits" / "train_domain_combined.json"


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DOMAINS = [
    ("roe1", "synthetic"),
    ("roe2", "synthetic"),
    ("roe1", "lightbox"),
    ("roe2", "lightbox"),
]


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

def load_annotations(trajectory, domain):

    annotation_file = (
        DATASET_ROOT
        / trajectory
        / f"{trajectory}.json"
    )

    image_dir = (
        DATASET_ROOT
        / trajectory
        / domain
        / "images"
    )

    print(
        f"\nLoading "
        f"{trajectory.upper()} / "
        f"{domain.upper()}..."
    )

    if not annotation_file.exists():
        raise FileNotFoundError(
            f"Annotation file not found:\n"
            f"{annotation_file}"
        )

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found:\n"
            f"{image_dir}"
        )

    with open(
        annotation_file,
        "r",
        encoding="utf-8",
    ) as f:

        annotations = json.load(f)

    print(
        f"Samples: {len(annotations)}"
    )

    records = []

    for annotation in annotations:

        filename = annotation["filename"]

        image_path = image_dir / filename

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path}"
            )

        records.append(
            {
                "filename": filename,
                "trajectory": trajectory,
                "domain": domain,
                "image_path": str(
                    image_path
                ),
                "translation": annotation[
                    "r_Vo2To_vbs_true"
                ],
                "quaternion": annotation[
                    "q_vbs2tango_true"
                ],
            }
        )

    return records


# ============================================================
# VALIDATE RECORD
# ============================================================

def validate_record(record):

    required_fields = {
        "filename",
        "trajectory",
        "domain",
        "image_path",
        "translation",
        "quaternion",
    }

    missing = (
        required_fields
        - record.keys()
    )

    if missing:

        raise ValueError(
            f"Missing fields: {missing}"
        )

    if record["trajectory"] not in {
        "roe1",
        "roe2",
    }:

        raise ValueError(
            "Invalid trajectory: "
            f"{record['trajectory']}"
        )

    if record["domain"] not in {
        "synthetic",
        "lightbox",
    }:

        raise ValueError(
            "Invalid domain: "
            f"{record['domain']}"
        )

    if len(record["translation"]) != 3:

        raise ValueError(
            "Translation must contain "
            "exactly 3 values."
        )

    if len(record["quaternion"]) != 4:

        raise ValueError(
            "Quaternion must contain "
            "exactly 4 values."
        )


# ============================================================
# CHECK CROSS-DOMAIN CONSISTENCY
# ============================================================

def check_consistency(all_records):

    print("\n" + "=" * 70)
    print("CROSS-DOMAIN CONSISTENCY CHECK")
    print("=" * 70)

    grouped = {}

    for record in all_records:

        key = (
            record["trajectory"],
            record["filename"],
        )

        grouped.setdefault(
            key,
            []
        ).append(record)

    expected_domains = {
        "synthetic",
        "lightbox",
    }

    problems = 0

    for (
        trajectory,
        filename,
    ), records in grouped.items():

        domains = {
            record["domain"]
            for record in records
        }

        if domains != expected_domains:

            print(
                f"WARNING: {trajectory} "
                f"{filename} has domains: "
                f"{domains}"
            )

            problems += 1

    if problems == 0:

        print(
            "✓ Every image has both "
            "synthetic and lightbox versions."
        )

    else:

        raise ValueError(
            f"Found {problems} "
            "cross-domain consistency problems."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATING ALL-DOMAIN TRAINING DATASET")
    print("=" * 70)

    print(
        f"\nProject root:\n"
        f"{PROJECT_ROOT}"
    )

    print(
        f"\nDataset root:\n"
        f"{DATASET_ROOT}"
    )

    all_records = []

    # --------------------------------------------------------
    # Load all four domains
    # --------------------------------------------------------

    for trajectory, domain in DOMAINS:

        records = load_annotations(
            trajectory,
            domain,
        )

        for record in records:

            validate_record(record)

        all_records.extend(records)

    # --------------------------------------------------------
    # Consistency check
    # --------------------------------------------------------

    check_consistency(
        all_records
    )

    # --------------------------------------------------------
    # Count each domain
    # --------------------------------------------------------

    counts = {}

    for record in all_records:

        key = (
            record["trajectory"],
            record["domain"],
        )

        counts[key] = (
            counts.get(key, 0) + 1
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ALL-DOMAIN DATASET SUMMARY")
    print("=" * 70)

    for trajectory, domain in DOMAINS:

        count = counts[
            (trajectory, domain)
        ]

        print(
            f"{trajectory.upper():6s} "
            f"{domain.upper():10s}: "
            f"{count}"
        )

    print("-" * 70)

    print(
        f"Total samples: "
        f"{len(all_records)}"
    )

    # --------------------------------------------------------
    # Expected size
    # --------------------------------------------------------

    expected_total = 2371 * 4

    if len(all_records) != expected_total:

        raise ValueError(
            f"Expected {expected_total} "
            f"samples but found "
            f"{len(all_records)}"
        )

    print(
        f"✓ Expected total "
        f"{expected_total} samples confirmed."
    )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save split
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            all_records,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DOMAIN-COMBINED TRAINING SPLIT CREATED")
    print("=" * 70)

    print(
        f"\nSaved to:\n"
        f"{OUTPUT_FILE}"
    )

    print(
        "\nDataset contains:"
    )

    print(
        "  ROE1 Synthetic : 2371"
    )

    print(
        "  ROE2 Synthetic : 2371"
    )

    print(
        "  ROE1 Lightbox  : 2371"
    )

    print(
        "  ROE2 Lightbox  : 2371"
    )

    print(
        "\nTotal            : 9484"
    )

    print(
        "\n✓ Domain-combined "
        "training split created successfully."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()