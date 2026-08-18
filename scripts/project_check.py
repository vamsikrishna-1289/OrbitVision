# ======================================================================
# SPACEPOSE-AI
# FINAL PROJECT INTEGRITY CHECK
# ======================================================================

from pathlib import Path
import json
import sys
import torch


# ======================================================================
# PATH CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT.parent / "shirtv1"

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "domain_combined_training"
)

CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints"
RESULTS_DIR = EXPERIMENT_DIR / "results"

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_model.pth"

TRAINING_HISTORY = RESULTS_DIR / "training_history.json"
EVALUATION_RESULTS = RESULTS_DIR / "evaluation_results.json"

VISUALIZATION_DIR = RESULTS_DIR / "visualizations"

LATEST_INFERENCE = RESULTS_DIR / "latest_inference.json"

DEMO_DIR = RESULTS_DIR / "demo"


# ======================================================================
# COUNTERS
# ======================================================================

checks_passed = 0
checks_failed = 0


def passed(message):
    global checks_passed
    print(f"✓ {message}")
    checks_passed += 1


def failed(message):
    global checks_failed
    print(f"✗ {message}")
    checks_failed += 1


def info(message):
    print(message)


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SPACEPOSE-AI")
print("FINAL PROJECT INTEGRITY CHECK")
print("=" * 70)

print()
print("Project root:")
print(PROJECT_ROOT)

print()
print("Dataset root:")
print(DATASET_ROOT)

print()
print("Final checkpoint:")
print(BEST_CHECKPOINT)


# ======================================================================
# 0. ENVIRONMENT CHECK
# ======================================================================

print()
print("=" * 70)
print("0. ENVIRONMENT CHECK")
print("=" * 70)

print(f"Python: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
print(f"PyTorch: {torch.__version__}")

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Device: {device}")

passed("PyTorch available")


# ======================================================================
# HELPER: COUNT IMAGES
# ======================================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}


def count_images(directory):
    if not directory.exists():
        return 0

    return sum(
        1
        for p in directory.rglob("*")
        if p.is_file() and p.suffix in IMAGE_EXTENSIONS
    )


# ======================================================================
# 1. DATASET CHECK
# ======================================================================

print()
print("=" * 70)
print("1. DATASET CHECK")
print("=" * 70)

if DATASET_ROOT.exists():
    passed("Dataset root exists")
    print(f"  {DATASET_ROOT}")
else:
    failed("Dataset root does not exist")
    print(f"  {DATASET_ROOT}")


domains = {
    "Roe1 Synthetic": DATASET_ROOT / "roe1" / "synthetic",
    "Roe2 Synthetic": DATASET_ROOT / "roe2" / "synthetic",
    "Roe1 Lightbox": DATASET_ROOT / "roe1" / "lightbox",
    "Roe2 Lightbox": DATASET_ROOT / "roe2" / "lightbox",
}

expected_images_per_domain = 2371

total_dataset_images = 0

for domain_name, domain_path in domains.items():

    count = count_images(domain_path)
    total_dataset_images += count

    print()
    print(f"{domain_name}: {count} images")

    if domain_path.exists() and count == expected_images_per_domain:
        passed(
            f"{domain_name} available "
            f"({count} images)"
        )
        print(f"  {domain_path}")

    elif domain_path.exists():
        failed(
            f"{domain_name} expected "
            f"{expected_images_per_domain} "
            f"but found {count}"
        )
        print(f"  {domain_path}")

    else:
        failed(f"{domain_name} directory does not exist")
        print(f"  {domain_path}")


print()
print(f"Total discovered images: {total_dataset_images}")

expected_total_images = 9484

if total_dataset_images == expected_total_images:
    passed(
        f"All-domain dataset contains "
        f"{expected_total_images} samples"
    )
else:
    failed(
        f"All-domain dataset does not contain "
        f"{expected_total_images} samples: "
        f"{total_dataset_images}"
    )


# ======================================================================
# 2. DATA SPLIT CHECK
# ======================================================================

print()
print("=" * 70)
print("2. DATA SPLIT CHECK")
print("=" * 70)


train_split = RESULTS_DIR / "train_domain_combined.json"

if not train_split.exists():

    # Search entire project if location differs
    candidates = list(
        PROJECT_ROOT.rglob("train_domain_combined.json")
    )

    if candidates:
        train_split = candidates[0]


if train_split.exists():

    try:

        with open(train_split, "r") as f:
            train_data = json.load(f)

        passed("Combined training split")
        print(f"  Valid JSON: {train_split.name}")

        if isinstance(train_data, list):

            passed("Training split is a list")

            train_count = len(train_data)

            print(f"  Training samples: {train_count}")

            if train_count == 9484:
                passed("Training split contains 9484 samples")
            else:
                failed(
                    f"Training split contains "
                    f"{train_count} instead of 9484"
                )

        else:
            failed("Training split is not a list")

    except Exception as e:

        failed("Combined training split could not be read")
        print(f"  Error: {e}")

else:

    failed("Combined training split does not exist")


validation_split = RESULTS_DIR / "validation.json"

if not validation_split.exists():

    candidates = list(
        PROJECT_ROOT.rglob("validation.json")
    )

    if candidates:
        validation_split = candidates[0]


if validation_split.exists():

    try:

        with open(validation_split, "r") as f:
            validation_data = json.load(f)

        passed("Validation split")
        print(f"  Valid JSON: {validation_split.name}")

        if isinstance(validation_data, list):

            validation_count = len(validation_data)

            print(
                f"  Validation samples: "
                f"{validation_count}"
            )

            if validation_count == 2371:
                passed("Validation split contains 2371 samples")
            else:
                failed(
                    f"Validation split contains "
                    f"{validation_count} instead of 2371"
                )

    except Exception as e:

        failed("Validation split could not be read")
        print(f"  Error: {e}")

else:

    failed("Validation split does not exist")


# ======================================================================
# 3. FINAL EXPERIMENT CHECK
# ======================================================================

print()
print("=" * 70)
print("3. FINAL EXPERIMENT CHECK")
print("=" * 70)


if EXPERIMENT_DIR.exists():
    passed("Final experiment directory")
    print(f"  {EXPERIMENT_DIR}")
else:
    failed("Final experiment directory missing")


if CHECKPOINT_DIR.exists():
    passed("Checkpoint directory")
    print(f"  {CHECKPOINT_DIR}")
else:
    failed("Checkpoint directory missing")


if RESULTS_DIR.exists():
    passed("Results directory")
    print(f"  {RESULTS_DIR}")
else:
    failed("Results directory missing")


if BEST_CHECKPOINT.exists():
    passed("Best model checkpoint")
    print(f"  {BEST_CHECKPOINT}")
else:
    failed("Best model checkpoint missing")


if LAST_CHECKPOINT.exists():
    passed("Last model checkpoint")
    print(f"  {LAST_CHECKPOINT}")
else:
    failed("Last model checkpoint missing")


if TRAINING_HISTORY.exists():
    passed("Training history")
    print(f"  {TRAINING_HISTORY}")
else:
    failed("Training history missing")


if EVALUATION_RESULTS.exists():
    passed("Evaluation results")
    print(f"  {EVALUATION_RESULTS}")
else:
    failed("Evaluation results missing")


# ======================================================================
# 4. TRAINING HISTORY CHECK
# ======================================================================

print()
print("=" * 70)
print("4. TRAINING HISTORY CHECK")
print("=" * 70)


if TRAINING_HISTORY.exists():

    try:

        with open(TRAINING_HISTORY, "r") as f:
            history = json.load(f)

        passed("Training history JSON")
        print("  Valid JSON: training_history.json")

        if isinstance(history, list):

            print(f"History entries: {len(history)}")

            if len(history) > 0:
                passed("Training history contains epochs")
            else:
                failed("Training history is empty")

        elif isinstance(history, dict):

            print("History type: dict")

            if len(history) > 0:
                passed("Training history contains data")
            else:
                failed("Training history is empty")

        else:

            failed("Training history has invalid format")

    except Exception as e:

        failed("Training history JSON invalid")
        print(f"  Error: {e}")

else:

    failed("Training history missing")


# ======================================================================
# 5. FINAL EVALUATION CHECK
# ======================================================================

print()
print("=" * 70)
print("5. FINAL EVALUATION CHECK")
print("=" * 70)


evaluation = None

if EVALUATION_RESULTS.exists():

    try:

        with open(EVALUATION_RESULTS, "r") as f:
            evaluation = json.load(f)

        passed("Evaluation results JSON")

        print("Evaluation JSON type:", type(evaluation).__name__)

        if isinstance(evaluation, dict):

            print("Evaluation keys:")

            for key in evaluation.keys():
                print(f"  - {key}")

            if len(evaluation) > 0:
                passed("Evaluation results contain data")
            else:
                failed("Evaluation results are empty")

            required_keys = {
                "checkpoint",
                "dataset_root",
                "device",
                "results",
                "domain_gap",
            }

            if required_keys.issubset(evaluation.keys()):
                passed("Evaluation contains required fields")
            else:
                missing = required_keys - set(evaluation.keys())
                failed(
                    f"Evaluation missing fields: "
                    f"{sorted(missing)}"
                )

            # Check four domains if results is available
            if isinstance(evaluation.get("results"), dict):

                evaluation_domains = {
                    "roe1_synthetic",
                    "roe2_synthetic",
                    "roe1_lightbox",
                    "roe2_lightbox",
                }

                available_domains = set(
                    evaluation["results"].keys()
                )

                if evaluation_domains.issubset(
                    available_domains
                ):
                    passed(
                        "Evaluation contains all four domains"
                    )
                else:

                    missing_domains = (
                        evaluation_domains
                        - available_domains
                    )

                    failed(
                        "Evaluation missing domains: "
                        f"{sorted(missing_domains)}"
                    )

        else:

            failed("Evaluation results are not a dictionary")

    except Exception as e:

        failed("Evaluation results JSON invalid")
        print(f"  Error: {e}")

else:

    failed("Evaluation results missing")


# ======================================================================
# 6. VISUALIZATION CHECK
# ======================================================================

print()
print("=" * 70)
print("6. VISUALIZATION CHECK")
print("=" * 70)


visualization_dir = RESULTS_DIR / "visualizations"


if visualization_dir.exists():

    passed("Visualization directory")
    print(f"  {visualization_dir}")

    # --------------------------------------------------------------
    # IMPORTANT:
    # Search recursively.
    # The visualization script may create files inside subdirectories.
    # --------------------------------------------------------------

    visualization_files = [
        p
        for p in visualization_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
        }
    ]

    total_visualizations = len(visualization_files)

    print(
        f"Visualization files: "
        f"{total_visualizations}"
    )

    # --------------------------------------------------------------
    # Expected domain filename prefixes
    # --------------------------------------------------------------

    visualization_domains = {
        "roe1_synthetic": "roe1_synthetic",
        "roe2_synthetic": "roe2_synthetic",
        "roe1_lightbox": "roe1_lightbox",
        "roe2_lightbox": "roe2_lightbox",
    }

    visualization_passed = True

    for domain_name, prefix in visualization_domains.items():

        domain_files = [
            p
            for p in visualization_files
            if p.name.lower().startswith(
                prefix.lower()
            )
        ]

        count = len(domain_files)

        print()
        print(f"{domain_name}: {count}")

        if count >= 12:

            print(
                f"✓ {domain_name} visualizations "
                f"complete: {count}/12"
            )

        else:

            print(
                f"✗ {domain_name} visualizations "
                f"incomplete: {count}/12"
            )

            visualization_passed = False

    print()

    if (
        total_visualizations >= 48
        and visualization_passed
    ):

        passed(
            "Visualization outputs generated "
            "(48/48)"
        )

    else:

        failed(
            "Visualization outputs incomplete: "
            f"{total_visualizations}/48"
        )

        # ----------------------------------------------------------
        # DEBUG INFORMATION
        # ----------------------------------------------------------

        print()
        print("Visualization files actually found:")

        if total_visualizations == 0:

            print(
                "  No .jpg/.jpeg/.png files were found "
                "inside the visualization directory."
            )

            print()
            print("Directory contents:")

            try:

                for p in visualization_dir.rglob("*"):

                    print(
                        f"  {p.relative_to(visualization_dir)}"
                    )

            except Exception as e:

                print(
                    f"  Could not inspect directory: {e}"
                )

        else:

            for p in visualization_files[:60]:

                print(
                    f"  {p.relative_to(visualization_dir)}"
                )

else:

    failed("Visualization directory does not exist")


# ======================================================================
# 7. SINGLE-IMAGE INFERENCE CHECK
# ======================================================================

print()
print("=" * 70)
print("7. SINGLE-IMAGE INFERENCE CHECK")
print("=" * 70)


if not LATEST_INFERENCE.exists():

    candidates = list(
        PROJECT_ROOT.rglob("latest_inference.json")
    )

    if candidates:
        latest_inference = candidates[0]
    else:
        latest_inference = LATEST_INFERENCE

else:

    latest_inference = LATEST_INFERENCE


if latest_inference.exists():

    try:

        with open(latest_inference, "r") as f:
            inference = json.load(f)

        passed("Latest inference JSON")

        if isinstance(inference, dict):

            print("Inference JSON keys:")

            for key in inference.keys():
                print(f"  - {key}")

            required_inference_keys = {
                "image",
                "translation",
                "quaternion",
                "euler_degrees",
            }

            if required_inference_keys.issubset(
                inference.keys()
            ):

                passed(
                    "Inference output contains prediction"
                )

            else:

                missing = (
                    required_inference_keys
                    - set(inference.keys())
                )

                failed(
                    f"Inference missing fields: "
                    f"{sorted(missing)}"
                )

        else:

            failed("Inference JSON is not a dictionary")

    except Exception as e:

        failed("Inference JSON invalid")
        print(f"  Error: {e}")

else:

    failed("Latest inference JSON missing")


# ======================================================================
# 8. END-TO-END DEMO CHECK
# ======================================================================

print()
print("=" * 70)
print("8. END-TO-END DEMO CHECK")
print("=" * 70)


if DEMO_DIR.exists():

    passed("Demo output directory")
    print(f"  {DEMO_DIR}")

    demo_json_files = [
        p
        for p in DEMO_DIR.rglob("*.json")
        if p.is_file()
    ]

    demo_visualization_files = [
        p
        for p in DEMO_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
        }
    ]

    print(
        f"Demo JSON files: "
        f"{len(demo_json_files)}"
    )

    print(
        f"Demo visualization files: "
        f"{len(demo_visualization_files)}"
    )

    if len(demo_json_files) >= 1:
        passed("Demo JSON output exists")
    else:
        failed("Demo JSON output missing")

    if len(demo_visualization_files) >= 1:
        passed("Demo visualization exists")
    else:
        failed("Demo visualization missing")

else:

    failed("Demo output directory missing")


# ======================================================================
# 9. SOURCE CODE CHECK
# ======================================================================

print()
print("=" * 70)
print("9. SOURCE CODE CHECK")
print("=" * 70)


required_source_files = [

    "src/models/pose_resnet.py",

    "src/losses/pose_loss.py",

    "src/datasets/shirt_dataset.py",

    "scripts/create_combined_splits.py",

    "scripts/create_domain_combined_splits.py",

    "scripts/train_combined.py",

    "scripts/evaluate_combined.py",

    "scripts/train_domain_combined.py",

    "scripts/evaluate_domain_combined.py",

    "scripts/visualize_predictions.py",

    "scripts/visualize_domain_combined.py",

    "scripts/infer.py",

    "scripts/demo.py",

    "scripts/project_check.py",
]


for relative_path in required_source_files:

    file_path = PROJECT_ROOT / relative_path

    if file_path.exists():

        passed(relative_path)
        print(f"  {file_path}")

    else:

        failed(relative_path)
        print(f"  Missing: {file_path}")


# ======================================================================
# 10. FINAL MODEL LOAD CHECK
# ======================================================================

print()
print("=" * 70)
print("10. FINAL MODEL LOAD CHECK")
print("=" * 70)


checkpoint = None


if BEST_CHECKPOINT.exists():

    try:

        checkpoint = torch.load(
            BEST_CHECKPOINT,
            map_location="cpu",
            weights_only=False,
        )

        passed("Checkpoint can be loaded")

        if isinstance(checkpoint, dict):

            print("Checkpoint keys:")

            for key in checkpoint.keys():
                print(f"  - {key}")

            if "epoch" in checkpoint:

                print(
                    f"Checkpoint epoch: "
                    f"{checkpoint['epoch']}"
                )

                passed("Checkpoint contains epoch")

            else:

                failed("Checkpoint missing epoch")

            if "model_state_dict" in checkpoint:
                passed("Checkpoint contains model state")
            else:
                failed("Checkpoint missing model state")

            if "optimizer_state_dict" in checkpoint:
                passed(
                    "Checkpoint contains optimizer state"
                )
            else:
                failed(
                    "Checkpoint missing optimizer state"
                )

            if "scheduler_state_dict" in checkpoint:
                passed(
                    "Checkpoint contains scheduler state"
                )
            else:
                failed(
                    "Checkpoint missing scheduler state"
                )

        else:

            failed("Checkpoint is not a dictionary")

    except Exception as e:

        failed("Checkpoint could not be loaded")
        print(f"  Error: {e}")

else:

    failed("Best checkpoint missing")


# ======================================================================
# 11. POSE LOSS CHECK
# ======================================================================

print()
print("=" * 70)
print("11. POSE LOSS CHECK")
print("=" * 70)


try:

    # Make sure project root is importable.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.losses.pose_loss import PoseLoss

    passed("PoseLoss imports successfully")

    try:

        loss_function = PoseLoss()

        passed("PoseLoss initializes successfully")

    except Exception as e:

        failed("PoseLoss initialization failed")
        print(f"  Error: {e}")

except Exception as e:

    failed("PoseLoss import failed")
    print(f"  PoseLoss error: {e}")


# ======================================================================
# FINAL PROJECT STATUS
# ======================================================================

print()
print("=" * 70)
print("FINAL PROJECT STATUS")
print("=" * 70)

total_checks = checks_passed + checks_failed

print(f"Total checks : {total_checks}")
print(f"Passed       : {checks_passed}")
print(f"Failed       : {checks_failed}")
print("Warnings     : 0")

print()
print("=" * 70)

if checks_failed == 0:

    print("✓ SPACEPOSE-AI PROJECT CHECK PASSED")
    print("✓ ALL CHECKS PASSED")
    print("✓ PROJECT READY TO FREEZE")
    print("=" * 70)

else:

    print("⚠ SPACEPOSE-AI PROJECT CHECK FOUND ISSUES")
    print()
    print("Review the failed checks above.")
    print("=" * 70)