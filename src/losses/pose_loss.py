import torch
import torch.nn as nn
import torch.nn.functional as F


class PoseLoss(nn.Module):
    """
    Combined translation + rotation loss.

    Translation:
        Smooth L1 loss

    Rotation:
        Numerically stable quaternion geodesic loss

    Total:
        total =
            translation_weight * translation_loss
            +
            rotation_weight * rotation_loss
    """

    def __init__(
        self,
        translation_weight=1.0,
        rotation_weight=1.0,
    ):
        super().__init__()

        self.translation_weight = translation_weight
        self.rotation_weight = rotation_weight

        self.translation_loss = nn.SmoothL1Loss()

    def quaternion_geodesic_loss(
        self,
        predicted,
        target,
    ):
        """
        Stable quaternion angular distance.

        q and -q represent the same rotation.

        Instead of directly using:

            2 * acos(dot)

        we use:

            2 * atan2(sqrt(1-dot^2), dot)

        which is numerically more stable.

        An epsilon is also used to prevent NaN values.
        """

        # Normalize predicted quaternion
        predicted = F.normalize(
            predicted,
            p=2,
            dim=1,
            eps=1e-8,
        )

        # Normalize target quaternion
        target = F.normalize(
            target,
            p=2,
            dim=1,
            eps=1e-8,
        )

        # Quaternion dot product
        dot_product = torch.sum(
            predicted * target,
            dim=1,
        )

        # q and -q represent the same rotation
        dot_product = torch.abs(dot_product)

        # Numerical protection
        dot_product = torch.clamp(
            dot_product,
            min=0.0,
            max=1.0 - 1e-7,
        )

        # Stable angular distance
        sin_half_angle = torch.sqrt(
            torch.clamp(
                1.0 - dot_product * dot_product,
                min=1e-8,
            )
        )

        angle = 2.0 * torch.atan2(
            sin_half_angle,
            dot_product,
        )

        # Final safety check
        angle = torch.nan_to_num(
            angle,
            nan=0.0,
            posinf=torch.pi,
            neginf=0.0,
        )

        return angle.mean()

    def forward(
        self,
        predicted_translation,
        predicted_quaternion,
        target_translation,
        target_quaternion,
    ):

        # --------------------------------------------------
        # Translation loss
        # --------------------------------------------------

        translation_loss = self.translation_loss(
            predicted_translation,
            target_translation,
        )

        # --------------------------------------------------
        # Rotation loss
        # --------------------------------------------------

        rotation_loss = self.quaternion_geodesic_loss(
            predicted_quaternion,
            target_quaternion,
        )

        # --------------------------------------------------
        # Total loss
        # --------------------------------------------------

        total_loss = (
            self.translation_weight * translation_loss
            +
            self.rotation_weight * rotation_loss
        )

        # --------------------------------------------------
        # Final numerical safety
        # --------------------------------------------------

        total_loss = torch.nan_to_num(
            total_loss,
            nan=0.0,
            posinf=100.0,
            neginf=0.0,
        )

        translation_loss = torch.nan_to_num(
            translation_loss,
            nan=0.0,
            posinf=100.0,
            neginf=0.0,
        )

        rotation_loss = torch.nan_to_num(
            rotation_loss,
            nan=0.0,
            posinf=torch.pi,
            neginf=0.0,
        )

        return {
            "total": total_loss,
            "translation": translation_loss,
            "rotation": rotation_loss,
        }


# ==========================================================
# TEST
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Testing PoseLoss")
    print("=" * 60)

    # ------------------------------------------------------
    # Device
    # ------------------------------------------------------

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\nDevice: {device}")

    # ------------------------------------------------------
    # Dummy data
    # ------------------------------------------------------

    batch_size = 8

    predicted_translation = torch.randn(
        batch_size,
        3,
        device=device,
        requires_grad=True,
    )

    target_translation = torch.randn(
        batch_size,
        3,
        device=device,
    )

    predicted_quaternion_raw = torch.randn(
        batch_size,
        4,
        device=device,
        requires_grad=True,
    )

    predicted_quaternion = F.normalize(
        predicted_quaternion_raw,
        p=2,
        dim=1,
        eps=1e-8,
    )

    target_quaternion = F.normalize(
        torch.randn(
            batch_size,
            4,
            device=device,
        ),
        p=2,
        dim=1,
        eps=1e-8,
    )

    # ------------------------------------------------------
    # Create criterion
    # ------------------------------------------------------

    criterion = PoseLoss(
        translation_weight=1.0,
        rotation_weight=1.0,
    ).to(device)

    # ------------------------------------------------------
    # Forward
    # ------------------------------------------------------

    losses = criterion(
        predicted_translation,
        predicted_quaternion,
        target_translation,
        target_quaternion,
    )

    # ------------------------------------------------------
    # Print
    # ------------------------------------------------------

    print(
        f"\nTranslation loss: "
        f"{losses['translation'].item():.6f}"
    )

    print(
        f"Rotation loss: "
        f"{losses['rotation'].item():.6f}"
    )

    print(
        f"Total loss: "
        f"{losses['total'].item():.6f}"
    )

    # ------------------------------------------------------
    # Check NaN
    # ------------------------------------------------------

    assert torch.isfinite(
        losses["translation"]
    )

    assert torch.isfinite(
        losses["rotation"]
    )

    assert torch.isfinite(
        losses["total"]
    )

    # ------------------------------------------------------
    # Backpropagation
    # ------------------------------------------------------

    losses["total"].backward()

    # ------------------------------------------------------
    # Gradient checks
    # ------------------------------------------------------

    assert predicted_translation.grad is not None

    assert predicted_quaternion_raw.grad is not None

    assert torch.isfinite(
        predicted_translation.grad
    ).all()

    assert torch.isfinite(
        predicted_quaternion_raw.grad
    ).all()

    print("\n✓ Translation loss: PASSED")
    print("✓ Rotation loss: PASSED")
    print("✓ Total loss: PASSED")
    print("✓ NaN protection: PASSED")
    print("✓ Backpropagation: PASSED")
    print("✓ Gradient check: PASSED")

    print("\n✓ PoseLoss test PASSED")