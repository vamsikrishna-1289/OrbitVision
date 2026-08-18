import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.shirt_dataset import SHIRTDataset


# Dataset location
DATASET_ROOT = (
    PROJECT_ROOT.parent / "shirtv1"
)


def test_dataset(trajectory, domain):

    print("=" * 60)
    print(f"Testing: {trajectory} / {domain}")
    print("=" * 60)

    dataset = SHIRTDataset(
        dataset_root=DATASET_ROOT,
        trajectory=trajectory,
        domain=domain,
    )

    print(f"Dataset size: {len(dataset)}")

    sample = dataset[0]

    print("\nFirst sample:")
    print(f"Filename:      {sample['filename']}")
    print(f"Trajectory:    {sample['trajectory']}")
    print(f"Domain:        {sample['domain']}")
    print(f"Image shape:   {sample['image'].shape}")
    print(f"Translation:   {sample['translation']}")
    print(f"Quaternion:    {sample['quaternion']}")

    # Check tensor shapes
    assert sample["image"].shape == (3, 224, 224)
    assert sample["translation"].shape == (3,)
    assert sample["quaternion"].shape == (4,)

    # Check quaternion normalization
    quaternion_norm = torch.linalg.vector_norm(
        sample["quaternion"]
    )

    print(
        f"Quaternion norm: "
        f"{quaternion_norm.item():.8f}"
    )

    assert torch.isclose(
        quaternion_norm,
        torch.tensor(1.0),
        atol=1e-5,
    )

    # Test DataLoader
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    print("\nDataLoader batch:")
    print(
        f"Images:        {batch['image'].shape}"
    )
    print(
        f"Translations:  {batch['translation'].shape}"
    )
    print(
        f"Quaternions:   {batch['quaternion'].shape}"
    )

    assert batch["image"].shape == (
        4,
        3,
        224,
        224,
    )

    assert batch["translation"].shape == (
        4,
        3,
    )

    assert batch["quaternion"].shape == (
        4,
        4,
    )

    print("\n✓ Dataset test passed")


if __name__ == "__main__":

    # Test all four combinations
    combinations = [
        ("roe1", "synthetic"),
        ("roe1", "lightbox"),
        ("roe2", "synthetic"),
        ("roe2", "lightbox"),
    ]

    for trajectory, domain in combinations:
        test_dataset(
            trajectory,
            domain,
        )

    print("\n" + "=" * 60)
    print("ALL DATASET TESTS PASSED")
    print("=" * 60)