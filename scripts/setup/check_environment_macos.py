#!/usr/bin/env python3
"""
Environment Check for Medical 3D Pipeline on MacOS
Validates system requirements before running the full pipeline
"""

import sys
from pathlib import Path

def check_environment():
    """Check if environment is ready for pipeline execution"""
    
    print("=" * 70)
    print("🔍 MEDICAL 3D PIPELINE - ENVIRONMENT CHECK (MacOS)")
    print("=" * 70)
    
    all_checks_passed = True
    
    # Check 1: Python version
    print("\n1️⃣ Checking Python version...")
    python_version = sys.version_info
    if python_version >= (3, 9):
        print(f"   ✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    else:
        print(f"   ❌ Python {python_version.major}.{python_version.minor} (need 3.9+)")
        all_checks_passed = False
    
    # Check 2: PyTorch
    print("\n2️⃣ Checking PyTorch...")
    try:
        import torch
        print(f"   ✅ PyTorch {torch.__version__}")
        
        # Check device support
        if torch.backends.mps.is_available():
            print(f"   ✅ MPS (Apple Silicon) available")
            device = "mps"
        elif torch.cuda.is_available():
            print(f"   ✅ CUDA available")
            device = "cuda"
        else:
            print(f"   ⚠️  CPU only (will be slow)")
            device = "cpu"
        
        print(f"   📍 Device: {device}")
        
    except ImportError:
        print("   ❌ PyTorch not installed")
        print("      Install: pip install torch torchvision")
        all_checks_passed = False
        device = None
    
    # Check 3: Required packages
    print("\n3️⃣ Checking required packages...")
    required_packages = {
        'diffusers': 'Diffusion models',
        'transformers': 'CLIP and encoders',
        'PIL': 'Image processing (Pillow)',
        'numpy': 'Numerical computing',
    }
    
    missing_packages = []
    for package, description in required_packages.items():
        try:
            if package == 'PIL':
                import PIL
                pkg_name = 'Pillow'
            else:
                __import__(package)
                pkg_name = package
            print(f"   ✅ {pkg_name} - {description}")
        except ImportError:
            print(f"   ❌ {package} - {description}")
            missing_packages.append(package)
            all_checks_passed = False
    
    # Check 4: Optional packages for full pipeline
    print("\n4️⃣ Checking optional packages (for full pipeline)...")
    optional_packages = {
        'kornia': 'Advanced image ops',
        'einops': 'Tensor operations',
        'skimage': 'Marching cubes (scikit-image)',
        'cv2': 'OpenCV',
    }
    
    optional_missing = []
    for package, description in optional_packages.items():
        try:
            if package == 'skimage':
                import skimage
                pkg_name = 'scikit-image'
            elif package == 'cv2':
                import cv2
                pkg_name = 'opencv-python'
            else:
                __import__(package)
                pkg_name = package
            print(f"   ✅ {pkg_name} - {description}")
        except ImportError:
            print(f"   ⚠️  {package} - {description} (optional)")
            optional_missing.append(package)
    
    # Check 5: Project structure
    print("\n5️⃣ Checking project structure...")
    required_files = [
        'src/models/optimized_zero123.py',
        'src/core/medical_sdf_fusion.py',
        'src/validation/clip_validator.py',
        'tests/test_heart_generation.py',
    ]
    
    missing_files = []
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path}")
            missing_files.append(file_path)
            all_checks_passed = False
    
    # Check 6: Test data
    print("\n6️⃣ Checking test data...")
    test_image = Path('test_data/heart_diagram.png')
    if test_image.exists():
        print(f"   ✅ Test image: {test_image}")
        print(f"      Size: {test_image.stat().st_size / 1024:.1f} KB")
    else:
        print(f"   ❌ No test image found")
        print(f"      Expected: test_data/heart_diagram.png")
        all_checks_passed = False
    
    # Check 7: Output directories
    print("\n7️⃣ Checking output directories...")
    for dir_name in ['outputs', 'models', 'test_data']:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f"   ✅ {dir_name}/")
        else:
            print(f"   ⚠️  {dir_name}/ (creating...)")
            dir_path.mkdir(parents=True, exist_ok=True)
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    
    if all_checks_passed and not missing_packages:
        print("✅ All critical checks passed!")
        print("\n🚀 Ready to run pipeline:")
        print("   python tests/test_heart_generation.py test_data/heart_diagram.png")
    else:
        print("❌ Some checks failed")
        
        if missing_packages:
            print("\n📦 Install missing packages:")
            print("   pip install " + " ".join(missing_packages))
        
        if optional_missing:
            print("\n📦 Optional packages (recommended):")
            if 'skimage' in optional_missing:
                optional_missing[optional_missing.index('skimage')] = 'scikit-image'
            if 'cv2' in optional_missing:
                optional_missing[optional_missing.index('cv2')] = 'opencv-python'
            print("   pip install " + " ".join(optional_missing))
        
        if missing_files:
            print("\n⚠️  Missing files - ensure you're in the project root directory")
    
    print("\n" + "=" * 70)
    
    return all_checks_passed and not missing_packages


if __name__ == "__main__":
    success = check_environment()
    sys.exit(0 if success else 1)
