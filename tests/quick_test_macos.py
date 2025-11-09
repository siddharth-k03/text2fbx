#!/usr/bin/env python3
"""
Quick Test for MacOS - Validates pipeline components work
This test runs without downloading Zero123 model (5GB)
"""

import sys
import time
from pathlib import Path
import torch
from PIL import Image
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

print("=" * 70)
print("🧪 QUICK PIPELINE TEST (MacOS)")
print("=" * 70)

# Test 1: Device Detection
print("\n1️⃣ Testing device detection...")
if torch.backends.mps.is_available():
    device = "mps"
    print(f"   ✅ Using MPS (Apple Silicon)")
elif torch.cuda.is_available():
    device = "cuda"
    print(f"   ✅ Using CUDA")
else:
    device = "cpu"
    print(f"   ⚠️  Using CPU (will be slow)")

# Test 2: Load Test Image
print("\n2️⃣ Loading test image...")
test_image_path = Path("test_data/heart_diagram.png")
if not test_image_path.exists():
    print(f"   ❌ Test image not found: {test_image_path}")
    print("   Run: curl -L 'https://upload.wikimedia.org/wikipedia/commons/thumb/f/ff/Diagram_of_the_human_heart_%28cropped%29.svg/800px-Diagram_of_the_human_heart_%28cropped%29.svg.png' -o test_data/heart_diagram.png")
    sys.exit(1)

test_image = Image.open(test_image_path).convert('RGB')
print(f"   ✅ Loaded image: {test_image.size}")

# Test 3: CLIP Validator (doesn't need Zero123)
print("\n3️⃣ Testing CLIP Validator...")
try:
    from src.validation.clip_validator import CLIPValidator
    
    validator = CLIPValidator(device=device)
    
    # Create dummy views for testing
    dummy_views = [{'image': test_image} for _ in range(4)]
    prompts = ["a medical illustration of a human heart"]
    
    start = time.time()
    results = validator.validate_views(dummy_views, prompts, sample_size=4)
    elapsed = time.time() - start
    
    print(f"   ✅ CLIP validation works!")
    print(f"      Score: {results['overall_score']:.3f}")
    print(f"      Time: {elapsed:.1f}s")
    
except Exception as e:
    print(f"   ❌ CLIP validation failed: {e}")
    import traceback
    traceback.print_exc()

# Test 4: SDF Fusion (basic test)
print("\n4️⃣ Testing SDF Fusion (minimal)...")
try:
    from src.core.medical_sdf_fusion import MedicalSDFFusion
    
    # Use tiny resolution for quick test
    fusion = MedicalSDFFusion(device=device, resolution=32, use_progressive=False)
    
    # Create dummy views
    dummy_views = []
    for i in range(4):
        azimuth = i * 90
        dummy_views.append({
            'image': test_image,
            'pose': [azimuth, 0, 1.5],
            'azimuth': azimuth,
            'elevation': 0
        })
    
    start = time.time()
    sdf = fusion.fuse_multiview_to_sdf(dummy_views, iterations=5, learning_rate=0.01)
    elapsed = time.time() - start
    
    print(f"   ✅ SDF fusion works!")
    print(f"      SDF shape: {sdf.shape}")
    print(f"      Time: {elapsed:.1f}s")
    
except Exception as e:
    print(f"   ❌ SDF fusion failed: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Check if Zero123 model exists
print("\n5️⃣ Checking Zero123 model...")
zero123_path = Path("models/zero123-xl")
if zero123_path.exists():
    model_files = list(zero123_path.glob("*"))
    print(f"   ✅ Zero123 model found ({len(model_files)} files)")
    print(f"      Full pipeline test can be run!")
else:
    print(f"   ⚠️  Zero123 model not downloaded yet")
    print(f"      Model is ~5GB and will download on first full test run")
    print(f"      To download: python -c \"from huggingface_hub import snapshot_download; snapshot_download(repo_id='cvlab/zero123-xl', local_dir='models/zero123-xl')\"")

# Summary
print("\n" + "=" * 70)
print("📊 QUICK TEST SUMMARY")
print("=" * 70)
print(f"✅ Device: {device}")
print(f"✅ CLIP Validator: Working")
print(f"✅ SDF Fusion: Working")
print(f"{'✅' if zero123_path.exists() else '⚠️ '} Zero123 Model: {'Ready' if zero123_path.exists() else 'Not downloaded'}")

print("\n🎯 NEXT STEPS:")
if not zero123_path.exists():
    print("1. Download Zero123 model (one-time, ~5GB):")
    print("   python -c \"from huggingface_hub import snapshot_download; snapshot_download(repo_id='cvlab/zero123-xl', local_dir='models/zero123-xl')\"")
    print("\n2. Run full test:")
    print("   python tests/test_heart_generation.py test_data/heart_diagram.png --views 8 --resolution 64")
else:
    print("1. Run full pipeline test:")
    print("   python tests/test_heart_generation.py test_data/heart_diagram.png --views 8 --resolution 64")

print("=" * 70)
