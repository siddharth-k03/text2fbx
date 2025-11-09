#!/usr/bin/env python3
"""Quick verification script to check if everything is set up correctly"""

import sys
from pathlib import Path

print("=" * 70)
print("MEDICAL 3D PIPELINE - SETUP VERIFICATION")
print("=" * 70)

errors = []
warnings = []

# 1. Python version
print("\n1. Checking Python version...")
if sys.version_info < (3, 9):
    errors.append(f"Python 3.9+ required, found {sys.version}")
else:
    print(f"   [OK] Python {sys.version_info.major}.{sys.version_info.minor}")

# 2. Backend availability
print("\n2. Checking PyTorch/backends...")
try:
    import torch
    if torch.cuda.is_available():
        print("   [OK] CUDA available")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("   [OK] MPS available (Apple Silicon)")
    else:
        warnings.append("CUDA/MPS not available; CPU fallback only")
except ImportError:
    errors.append("PyTorch not installed")

# 3. Required packages
print("\n3. Checking required packages...")
required = [
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "accelerate",
    "PIL",
    "kornia",
    "einops",
    "cv2",
    "trimesh",
    "skimage",
]

for pkg in required:
    try:
        if pkg == "PIL":
            __import__("PIL")
        elif pkg == "cv2":
            __import__("cv2")
        elif pkg == "skimage":
            __import__("skimage")
        else:
            __import__(pkg)
        print(f"   [OK] {pkg}")
    except ImportError:
        warnings.append(f"{pkg} not installed")

# 4. File structure
print("\n4. Checking file structure...")
required_files = [
    "src/models/optimized_zero123.py",
    "src/core/medical_sdf_fusion.py",
    "src/validation/clip_validator.py",
    "tests/test_heart_generation.py",
    "scripts/notebooks/samrudh_zero123_pipeline.py",
]

for filepath in required_files:
    if Path(filepath).exists():
        print(f"   [OK] {filepath}")
    else:
        warnings.append(f"Missing file: {filepath}")

# 5. Zero123 model
print("\n5. Checking Zero123 model...")
if Path("models/zero123-xl").exists():
    print("   [OK] Zero123 model found")
else:
    warnings.append("Zero123 model not downloaded yet")

# 6. Test data
print("\n6. Checking test data...")
if Path("test_data/heart_diagram.png").exists():
    print("   [OK] Test heart image found")
else:
    warnings.append("Test image not found: test_data/heart_diagram.png")

# Summary
print("\n" + "=" * 70)
print("VERIFICATION SUMMARY")
print("=" * 70)

if errors:
    print(f"\n[ERROR] {len(errors)} error(s) found:")
    for err in errors:
        print(f"   - {err}")
    print("\nPlease fix these errors before proceeding.")
    sys.exit(1)

if warnings:
    print(f"\n[WARN] {len(warnings)} warning(s):")
    for warn in warnings:
        print(f"   - {warn}")
    print("\nYou can proceed, but some components may be missing.")

if not errors and not warnings:
    print("\n[OK] All checks passed!")
    print("\nReady to run: python tests/test_heart_generation.py test_data/heart_diagram.png")
elif not errors:
    print("\n[INFO] Setup incomplete but usable.")

print("=" * 70)

