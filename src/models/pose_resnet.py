import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class PoseResNet18(nn.Module):
    """
    ResNet-18 based spacecraft pose estimation model.

    Input:
        [B, 3, 224, 224]

    Outputs:
        translation:
            [B, 3]

        quaternion:
            [B, 4]

    Quaternion convention:
        [qw, qx, qy, qz]
    """

    def __init__(
        self,
        pretrained=True,
    ):
        super().__init__()

        # --------------------------------------------------
        # ResNet-18 backbone
        # --------------------------------------------------

        if pretrained:
            weights = ResNet18_Weights.DEFAULT
        else:
            weights = None

        backbone = resnet18(
            weights=weights
        )

        # Number of features produced by ResNet-18
        feature_dim = backbone.fc.in_features

        # Remove original ImageNet classifier
        backbone.fc = nn.Identity()

        self.backbone = backbone

        # --------------------------------------------------
        # Translation head
        # --------------------------------------------------

        self.translation_head = nn.Sequential(
            nn.Linear(
                feature_dim,
                256,
            ),
            nn.ReLU(inplace=True),

            nn.Dropout(
                p=0.2
            ),

            nn.Linear(
                256,
                3,
            ),
        )

        # --------------------------------------------------
        # Rotation / quaternion head
        # --------------------------------------------------

        self.rotation_head = nn.Sequential(
            nn.Linear(
                feature_dim,
                256,
            ),
            nn.ReLU(inplace=True),

            nn.Dropout(
                p=0.2
            ),

            nn.Linear(
                256,
                4,
            ),
        )

    # ======================================================
    # Forward pass
    # ======================================================

    def forward(self, x):

        # Extract visual features
        features = self.backbone(x)

        # Translation prediction
        translation = self.translation_head(
            features
        )

        # Quaternion prediction
        quaternion = self.rotation_head(
            features
        )

        # Normalize quaternion
        quaternion = torch.nn.functional.normalize(
            quaternion,
            p=2,
            dim=1,
        )

        return {
            "translation": translation,
            "quaternion": quaternion,
        }


# ==========================================================
# Model information helper
# ==========================================================

def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Testing PoseResNet18")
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

    print(
        f"\nDevice: {device}"
    )

    # ------------------------------------------------------
    # Create model
    # ------------------------------------------------------

    model = PoseResNet18(
        pretrained=False
    )

    model = model.to(device)

    # ------------------------------------------------------
    # Print model
    # ------------------------------------------------------

    print(
        "\nModel:"
    )

    print(model)

    # ------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------

    parameters = count_parameters(
        model
    )

    print(
        f"\nTrainable parameters: "
        f"{parameters:,}"
    )

    # ------------------------------------------------------
    # Dummy input
    # ------------------------------------------------------

    batch_size = 4

    dummy_input = torch.randn(
        batch_size,
        3,
        224,
        224,
        device=device,
    )

    print(
        f"\nInput shape: "
        f"{tuple(dummy_input.shape)}"
    )

    # ------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            dummy_input
        )

    translation = outputs[
        "translation"
    ]

    quaternion = outputs[
        "quaternion"
    ]

    # ------------------------------------------------------
    # Output shapes
    # ------------------------------------------------------

    print(
        f"Translation shape: "
        f"{tuple(translation.shape)}"
    )

    print(
        f"Quaternion shape: "
        f"{tuple(quaternion.shape)}"
    )

    # ------------------------------------------------------
    # Quaternion norms
    # ------------------------------------------------------

    quaternion_norms = torch.linalg.vector_norm(
        quaternion,
        dim=1,
    )

    print(
        "\nQuaternion norms:"
    )

    print(
        quaternion_norms
        .detach()
        .cpu()
    )

    # ------------------------------------------------------
    # Validation
    # ------------------------------------------------------

    assert translation.shape == (
        batch_size,
        3,
    )

    assert quaternion.shape == (
        batch_size,
        4,
    )

    assert torch.allclose(
        quaternion_norms,
        torch.ones_like(
            quaternion_norms
        ),
        atol=1e-5,
    )

    print(
        "\n✓ Translation output shape: PASSED"
    )

    print(
        "✓ Quaternion output shape: PASSED"
    )

    print(
        "✓ Quaternion normalization: PASSED"
    )

    print(
        "\n✓ PoseResNet18 test PASSED"
    )