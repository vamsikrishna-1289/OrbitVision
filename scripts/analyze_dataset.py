import sys
import json
from pathlib import Path

import numpy as np


# ============================================================
# Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Paths
# ============================================================

DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# Configuration
# ============================================================

DATASETS = {
    "ROE1 Synthetic": {
        "trajectory": "roe1",
        "domain": "synthetic",
    },

    "ROE2 Synthetic": {
        "trajectory": "roe2",
        "domain": "synthetic",
    },

    "ROE1 Lightbox": {
        "trajectory": "roe1",
        "domain": "lightbox",
    },

    "ROE2 Lightbox": {
        "trajectory": "roe2",
        "domain": "lightbox",
    },
}


# ============================================================
# Load annotations
# ============================================================

def load_annotations(
    trajectory,
):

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

        annotations = json.load(f)

    return annotations


# ============================================================
# Convert annotations to arrays
# ============================================================

def extract_arrays(
    annotations,
):

    translations = []

    quaternions = []

    filenames = []

    for annotation in annotations:

        filenames.append(
            annotation["filename"]
        )

        translations.append(
            annotation[
                "r_Vo2To_vbs_true"
            ]
        )

        quaternions.append(
            annotation[
                "q_vbs2tango_true"
            ]
        )

    translations = np.asarray(
        translations,
        dtype=np.float64,
    )

    quaternions = np.asarray(
        quaternions,
        dtype=np.float64,
    )

    return (
        translations,
        quaternions,
        filenames,
    )


# ============================================================
# Quaternion normalization
# ============================================================

def normalize_quaternions(
    quaternions,
):

    norms = np.linalg.norm(
        quaternions,
        axis=1,
        keepdims=True,
    )

    return quaternions / norms


# ============================================================
# Quaternion angular distance
# ============================================================

def quaternion_angle_degrees(
    q1,
    q2,
):

    q1 = normalize_quaternions(q1)

    q2 = normalize_quaternions(q2)

    dot = np.sum(
        q1 * q2,
        axis=1,
    )

    # q and -q represent the same rotation
    dot = np.abs(dot)

    dot = np.clip(
        dot,
        -1.0,
        1.0,
    )

    angle = (
        2.0
        * np.arccos(dot)
    )

    return (
        np.degrees(angle)
    )


# ============================================================
# Basic statistics
# ============================================================

def calculate_statistics(
    translations,
    quaternions,
):

    translation_norms = np.linalg.norm(
        translations,
        axis=1,
    )

    quaternion_norms = np.linalg.norm(
        quaternions,
        axis=1,
    )

    statistics = {

        "samples": int(
            len(translations)
        ),

        "translation": {

            "mean": translations.mean(
                axis=0
            ).tolist(),

            "std": translations.std(
                axis=0
            ).tolist(),

            "min": translations.min(
                axis=0
            ).tolist(),

            "max": translations.max(
                axis=0
            ).tolist(),

            "mean_norm": float(
                translation_norms.mean()
            ),

            "std_norm": float(
                translation_norms.std()
            ),

            "min_norm": float(
                translation_norms.min()
            ),

            "max_norm": float(
                translation_norms.max()
            ),
        },

        "quaternion": {

            "mean": quaternions.mean(
                axis=0
            ).tolist(),

            "std": quaternions.std(
                axis=0
            ).tolist(),

            "min": quaternions.min(
                axis=0
            ).tolist(),

            "max": quaternions.max(
                axis=0
            ).tolist(),

            "mean_norm": float(
                quaternion_norms.mean()
            ),

            "std_norm": float(
                quaternion_norms.std()
            ),

            "min_norm": float(
                quaternion_norms.min()
            ),

            "max_norm": float(
                quaternion_norms.max()
            ),
        },
    }

    return statistics


# ============================================================
# Print dataset statistics
# ============================================================

def print_statistics(
    name,
    statistics,
):

    print(
        "\n" + "=" * 70
    )

    print(name)

    print(
        "=" * 70
    )

    print(
        f"Samples: "
        f"{statistics['samples']}"
    )

    # --------------------------------------------------------
    # Translation
    # --------------------------------------------------------

    translation = (
        statistics["translation"]
    )

    print(
        "\nTranslation"
    )

    print(
        f"  Mean: "
        f"{np.array(translation['mean'])}"
    )

    print(
        f"  Std:  "
        f"{np.array(translation['std'])}"
    )

    print(
        f"  Min:  "
        f"{np.array(translation['min'])}"
    )

    print(
        f"  Max:  "
        f"{np.array(translation['max'])}"
    )

    print(
        f"  Norm mean: "
        f"{translation['mean_norm']:.6f}"
    )

    print(
        f"  Norm std:  "
        f"{translation['std_norm']:.6f}"
    )

    print(
        f"  Norm min:  "
        f"{translation['min_norm']:.6f}"
    )

    print(
        f"  Norm max:  "
        f"{translation['max_norm']:.6f}"
    )

    # --------------------------------------------------------
    # Quaternion
    # --------------------------------------------------------

    quaternion = (
        statistics["quaternion"]
    )

    print(
        "\nQuaternion"
    )

    print(
        f"  Mean: "
        f"{np.array(quaternion['mean'])}"
    )

    print(
        f"  Std:  "
        f"{np.array(quaternion['std'])}"
    )

    print(
        f"  Min:  "
        f"{np.array(quaternion['min'])}"
    )

    print(
        f"  Max:  "
        f"{np.array(quaternion['max'])}"
    )

    print(
        f"  Norm mean: "
        f"{quaternion['mean_norm']:.6f}"
    )

    print(
        f"  Norm std:  "
        f"{quaternion['std_norm']:.6f}"
    )

    print(
        f"  Norm min:  "
        f"{quaternion['min_norm']:.6f}"
    )

    print(
        f"  Norm max:  "
        f"{quaternion['max_norm']:.6f}"
    )


# ============================================================
# Compare two datasets
# ============================================================

def compare_datasets(
    name_a,
    data_a,
    name_b,
    data_b,
):

    translations_a = data_a[
        "translations"
    ]

    translations_b = data_b[
        "translations"
    ]

    quaternions_a = data_a[
        "quaternions"
    ]

    quaternions_b = data_b[
        "quaternions"
    ]

    print(
        "\n" + "=" * 70
    )

    print(
        f"COMPARISON:"
        f" {name_a}"
        f" VS "
        f"{name_b}"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Translation mean difference
    # --------------------------------------------------------

    translation_mean_a = (
        translations_a.mean(
            axis=0
        )
    )

    translation_mean_b = (
        translations_b.mean(
            axis=0
        )
    )

    translation_mean_difference = (
        translation_mean_b
        - translation_mean_a
    )

    print(
        "\nTranslation mean difference:"
    )

    print(
        translation_mean_difference
    )

    # --------------------------------------------------------
    # Translation std difference
    # --------------------------------------------------------

    translation_std_a = (
        translations_a.std(
            axis=0
        )
    )

    translation_std_b = (
        translations_b.std(
            axis=0
        )
    )

    print(
        "\nTranslation std difference:"
    )

    print(
        translation_std_b
        - translation_std_a
    )

    # --------------------------------------------------------
    # Quaternion mean difference
    # --------------------------------------------------------

    quaternion_mean_a = (
        quaternions_a.mean(
            axis=0
        )
    )

    quaternion_mean_b = (
        quaternions_b.mean(
            axis=0
        )
    )

    print(
        "\nQuaternion mean difference:"
    )

    print(
        quaternion_mean_b
        - quaternion_mean_a
    )

    # --------------------------------------------------------
    # Quaternion angular difference
    #
    # Only valid when datasets correspond
    # sample-by-sample.
    # --------------------------------------------------------

    if (
        len(quaternions_a)
        == len(quaternions_b)
    ):

        angles = (
            quaternion_angle_degrees(
                quaternions_a,
                quaternions_b,
            )
        )

        print(
            "\nQuaternion angular "
            "difference:"
        )

        print(
            f"  Mean: "
            f"{angles.mean():.6f}°"
        )

        print(
            f"  Median: "
            f"{np.median(angles):.6f}°"
        )

        print(
            f"  Max: "
            f"{angles.max():.6f}°"
        )

    else:

        print(
            "\nCannot compare "
            "quaternions sample-by-sample:"
        )

        print(
            "Dataset lengths differ."
        )


# ============================================================
# Check synthetic/lightbox annotation consistency
# ============================================================

def check_corresponding_annotations(
    trajectory,
    synthetic_data,
    lightbox_data,
):

    print(
        "\n" + "=" * 70
    )

    print(
        f"ANNOTATION CONSISTENCY: "
        f"{trajectory.upper()}"
    )

    print(
        "=" * 70
    )

    synthetic_filenames = (
        synthetic_data["filenames"]
    )

    lightbox_filenames = (
        lightbox_data["filenames"]
    )

    # --------------------------------------------------------
    # Filename comparison
    # --------------------------------------------------------

    same_filenames = (
        synthetic_filenames
        == lightbox_filenames
    )

    print(
        f"\nSame filename ordering: "
        f"{same_filenames}"
    )

    synthetic_map = {
        filename: index
        for index, filename
        in enumerate(
            synthetic_filenames
        )
    }

    lightbox_map = {
        filename: index
        for index, filename
        in enumerate(
            lightbox_filenames
        )
    }

    common_filenames = sorted(
        set(synthetic_map)
        & set(lightbox_map)
    )

    print(
        f"Common filenames: "
        f"{len(common_filenames)}"
    )

    # --------------------------------------------------------
    # Compare annotations by filename
    # --------------------------------------------------------

    synthetic_translations = (
        synthetic_data[
            "translations"
        ]
    )

    lightbox_translations = (
        lightbox_data[
            "translations"
        ]
    )

    synthetic_quaternions = (
        synthetic_data[
            "quaternions"
        ]
    )

    lightbox_quaternions = (
        lightbox_data[
            "quaternions"
        ]
    )

    translation_differences = []

    rotation_differences = []

    for filename in common_filenames:

        synthetic_index = (
            synthetic_map[filename]
        )

        lightbox_index = (
            lightbox_map[filename]
        )

        translation_difference = (
            synthetic_translations[
                synthetic_index
            ]
            - lightbox_translations[
                lightbox_index
            ]
        )

        translation_distance = (
            np.linalg.norm(
                translation_difference
            )
        )

        rotation_difference = (
            quaternion_angle_degrees(
                synthetic_quaternions[
                    synthetic_index
                ][None, :],

                lightbox_quaternions[
                    lightbox_index
                ][None, :],
            )[0]
        )

        translation_differences.append(
            translation_distance
        )

        rotation_differences.append(
            rotation_difference
        )

    translation_differences = np.asarray(
        translation_differences
    )

    rotation_differences = np.asarray(
        rotation_differences
    )

    if len(
        translation_differences
    ) > 0:

        print(
            "\nSynthetic vs Lightbox "
            "translation target difference:"
        )

        print(
            f"  Mean: "
            f"{translation_differences.mean():.6f}"
        )

        print(
            f"  Median: "
            f"{np.median(translation_differences):.6f}"
        )

        print(
            f"  Max: "
            f"{translation_differences.max():.6f}"
        )

        print(
            "\nSynthetic vs Lightbox "
            "rotation target difference:"
        )

        print(
            f"  Mean: "
            f"{rotation_differences.mean():.6f}°"
        )

        print(
            f"  Median: "
            f"{np.median(rotation_differences):.6f}°"
        )

        print(
            f"  Max: "
            f"{rotation_differences.max():.6f}°"
        )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)

    print(
        "SPACEPOSE-AI DATASET ANALYSIS"
    )

    print("=" * 70)

    print(
        f"\nDataset root:"
        f"\n{DATASET_ROOT}"
    )

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset root does not exist:\n"
            f"{DATASET_ROOT}"
        )

    # ========================================================
    # Load all datasets
    # ========================================================

    all_data = {}

    for (
        dataset_name,
        config,
    ) in DATASETS.items():

        trajectory = (
            config["trajectory"]
        )

        domain = (
            config["domain"]
        )

        print(
            f"\nLoading "
            f"{dataset_name}..."
        )

        annotations = (
            load_annotations(
                trajectory
            )
        )

        translations, quaternions, filenames = (
            extract_arrays(
                annotations
            )
        )

        statistics = (
            calculate_statistics(
                translations,
                quaternions,
            )
        )

        all_data[
            dataset_name
        ] = {

            "translations":
                translations,

            "quaternions":
                quaternions,

            "filenames":
                filenames,

            "statistics":
                statistics,
        }

        print_statistics(
            dataset_name,
            statistics,
        )

    # ========================================================
    # Compare ROE1 vs ROE2
    # ========================================================

    compare_datasets(
        "ROE1 Synthetic",
        all_data["ROE1 Synthetic"],
        "ROE2 Synthetic",
        all_data["ROE2 Synthetic"],
    )

    # ========================================================
    # Compare Lightbox trajectories
    # ========================================================

    compare_datasets(
        "ROE1 Lightbox",
        all_data["ROE1 Lightbox"],
        "ROE2 Lightbox",
        all_data["ROE2 Lightbox"],
    )

    # ========================================================
    # Synthetic vs Lightbox
    # ========================================================

    compare_datasets(
        "ROE1 Synthetic",
        all_data["ROE1 Synthetic"],
        "ROE1 Lightbox",
        all_data["ROE1 Lightbox"],
    )

    compare_datasets(
        "ROE2 Synthetic",
        all_data["ROE2 Synthetic"],
        "ROE2 Lightbox",
        all_data["ROE2 Lightbox"],
    )

    # ========================================================
    # Annotation consistency
    # ========================================================

    check_corresponding_annotations(
        "ROE1",
        all_data["ROE1 Synthetic"],
        all_data["ROE1 Lightbox"],
    )

    check_corresponding_annotations(
        "ROE2",
        all_data["ROE2 Synthetic"],
        all_data["ROE2 Lightbox"],
    )

    # ========================================================
    # Save analysis
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {}

    for (
        dataset_name,
        data,
    ) in all_data.items():

        output[
            dataset_name
        ] = data["statistics"]

    output_file = (
        RESULTS_DIR
        / "dataset_analysis.json"
    )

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
        "\n" + "=" * 70
    )

    print(
        "ANALYSIS COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"\nSaved analysis to:"
        f"\n{output_file}"
    )

    print(
        "\n✓ Dataset analysis completed."
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()