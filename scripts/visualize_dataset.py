import sys
from pathlib import Path

import matplotlib.pyplot as plt


# ==========================================================
# Project paths
# ==========================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


from src.datasets.shirt_dataset import SHIRTDataset


DATASET_ROOT = (
    PROJECT_ROOT.parent / "shirtv1"
)


# ==========================================================
# Visualization function
# ==========================================================

def visualize_samples(
    trajectory="roe1",
    domain="lightbox",
    num_samples=6,
):

    print("=" * 60)
    print(
        f"Dataset: {trajectory.upper()} / "
        f"{domain.upper()}"
    )
    print("=" * 60)

    # ------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------

    dataset = SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory=trajectory,
        domain=domain,
        image_size=224,
    )

    print(
        f"Number of samples: {len(dataset)}"
    )

    # ------------------------------------------------------
    # Select evenly distributed frames
    # ------------------------------------------------------

    if num_samples < 2:
        indices = [0]
    else:
        indices = [
            int(
                i
                * (len(dataset) - 1)
                / (num_samples - 1)
            )
            for i in range(num_samples)
        ]

    # ------------------------------------------------------
    # Create figure
    # ------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 9),
    )

    axes = axes.flatten()

    # ------------------------------------------------------
    # Display samples
    # ------------------------------------------------------

    for ax, index in zip(
        axes,
        indices,
    ):

        sample = dataset[index]

        image = (
            sample["image"]
            .permute(1, 2, 0)
            .numpy()
        )

        filename = sample[
            "filename"
        ]

        translation = sample[
            "translation"
        ].numpy()

        quaternion = sample[
            "quaternion"
        ].numpy()

        ax.imshow(image)

        ax.set_title(
            f"{filename}\n"
            f"T = ["
            f"{translation[0]:.3f}, "
            f"{translation[1]:.3f}, "
            f"{translation[2]:.3f}"
            f"]\n"
            f"Q = ["
            f"{quaternion[0]:.3f}, "
            f"{quaternion[1]:.3f}, "
            f"{quaternion[2]:.3f}, "
            f"{quaternion[3]:.3f}"
            f"]",
            fontsize=9,
        )

        ax.axis("off")

    # ------------------------------------------------------
    # Figure title
    # ------------------------------------------------------

    fig.suptitle(
        f"SHIRT Dataset — "
        f"{trajectory.upper()} / "
        f"{domain.upper()}",
        fontsize=16,
    )

    plt.tight_layout()

    # ------------------------------------------------------
    # Save visualization
    # ------------------------------------------------------

    output_dir = (
        PROJECT_ROOT / "visualization"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / (
            f"{trajectory}_"
            f"{domain}_"
            f"samples.png"
        )
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight",
    )

    print()
    print(
        f"Saved visualization:"
    )
    print(output_file)

    plt.show()


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    visualize_samples(
        trajectory="roe1",
        domain="lightbox",
        num_samples=6,
    )