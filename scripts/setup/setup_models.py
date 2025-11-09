#!/usr/bin/env python3
"""
Setup script for Text2FBX-3090 Pipeline
Downloads required models and sets up the environment
"""

import os
import sys
import subprocess
import logging
from pathlib import Path
import requests
from tqdm import tqdm
import json

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def check_requirements():
    """Check if system meets requirements"""
    logger.info("Checking system requirements...")
    
    # Check Python version
    if sys.version_info < (3, 9):
        logger.error("Python 3.9+ required")
        return False
        
    # Check PyTorch
    try:
        import torch
        logger.info(f"✓ PyTorch {torch.__version__} installed")
        
        if torch.cuda.is_available():
            logger.info(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("⚠ CUDA not available. GPU acceleration disabled.")
    except ImportError:
        logger.error("✗ PyTorch not installed")
        return False
        
    return True


def install_dependencies():
    """Install Python dependencies"""
    logger.info("\nInstalling dependencies...")
    
    requirements = [
        "torch>=2.1.0",
        "torchvision",
        "transformers>=4.36.0",
        "diffusers>=0.24.0",
        "accelerate>=0.25.0",
        "trimesh>=4.0.5",
        "scipy",
        "numpy",
        "Pillow",
        "pyyaml",
        "tqdm",
        "psutil",
    ]
    
    for req in requirements:
        logger.info(f"Installing {req}...")
        subprocess.run([sys.executable, "-m", "pip", "install", req], check=False)
        
    # Optional dependencies
    optional = [
        "xformers",  # For memory efficiency
        "pymeshlab",  # For advanced mesh processing
        "xatlas",  # For UV mapping
        "GPUtil",  # For GPU monitoring
    ]
    
    for opt in optional:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", opt], 
                         check=True, capture_output=True)
            logger.info(f"✓ Installed optional: {opt}")
        except:
            logger.warning(f"⚠ Could not install optional: {opt}")


def create_directories():
    """Create required directories"""
    logger.info("\nCreating directories...")
    
    dirs = [
        "models",
        "models/clip_cache",
        "outputs",
        "cache",
        "logs",
        "temp",
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        logger.info(f"✓ Created {dir_path}/")


def download_clip_models():
    """Download CLIP models from Hugging Face"""
    logger.info("\nDownloading CLIP models...")
    
    try:
        from transformers import CLIPModel, CLIPTokenizer
        
        model_name = "openai/clip-vit-large-patch14"
        cache_dir = "./models/clip_cache"
        
        logger.info(f"Downloading {model_name}...")
        
        # This will download and cache the models
        tokenizer = CLIPTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        model = CLIPModel.from_pretrained(model_name, cache_dir=cache_dir)
        
        logger.info("✓ CLIP models downloaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download CLIP: {e}")
        return False


def setup_direct25():
    """Setup Direct2.5 model"""
    logger.info("\nSetting up Direct2.5...")
    
    # Check if Apple repo should be cloned
    apple_repo_path = Path("external/ml-direct2.5")
    
    if not apple_repo_path.exists():
        logger.info("Cloning Apple Direct2.5 repository...")
        apple_repo_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            subprocess.run([
                "git", "clone",
                "https://github.com/apple/ml-direct2.5.git",
                str(apple_repo_path)
            ], check=True)
            logger.info("✓ Direct2.5 repository cloned")
        except:
            logger.warning("⚠ Could not clone Direct2.5 repo. Will use fallback implementation.")
            
    # Create placeholder for model weights
    models_info = {
        "direct25": {
            "path": "models/direct25_base.safetensors",
            "url": None,  # Would be actual URL if available
            "size": "~4GB",
            "status": "manual_download_required"
        },
        "att3d": {
            "path": "models/att3d_amortized.pth",
            "url": None,  # Not publicly available
            "size": "~2GB",
            "status": "not_available"
        }
    }
    
    # Save model info
    with open("models/model_info.json", "w") as f:
        json.dump(models_info, f, indent=2)
        
    logger.info("\n" + "="*60)
    logger.info("IMPORTANT: Model weights needed")
    logger.info("="*60)
    logger.info("\nDirect2.5 model weights are not publicly distributed.")
    logger.info("You need to:")
    logger.info("1. Check Apple's ml-direct2.5 repo for download instructions")
    logger.info("2. Place weights in: models/direct25_base.safetensors")
    logger.info("\nThe pipeline will use a fallback diffusion model if weights are not found.")
    

def test_installation():
    """Test the installation"""
    logger.info("\n" + "="*60)
    logger.info("Testing installation...")
    logger.info("="*60)
    
    try:
        # Test imports
        logger.info("\nTesting imports...")
        from src.models.text_encoder import CLIPTextEncoder
        from src.models.direct25 import Direct25Model
        from src.models.att3d import ATT3DAccelerator
        from src.utils.mesh_optimizer import MeshOptimizer
        from src.utils.memory_manager import MemoryManager
        from src.export.fbx_exporter import FBXExporter
        
        logger.info("✓ All modules can be imported")
        
        # Test CLIP
        logger.info("\nTesting CLIP encoder...")
        encoder = CLIPTextEncoder()
        test_embedding = encoder.encode("a test prompt")
        logger.info(f"✓ CLIP encoding works: {test_embedding.shape}")
        
        # Test memory manager
        logger.info("\nTesting memory manager...")
        mem_manager = MemoryManager()
        mem_info = mem_manager.get_memory_info()
        logger.info(f"✓ Memory manager works: {mem_info['ram']['total']:.1f} GB RAM")
        
        logger.info("\n" + "="*60)
        logger.info("✅ Installation test passed!")
        logger.info("="*60)
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ Installation test failed: {e}")
        return False


def main():
    """Main setup function"""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║          Text2FBX-3090 Pipeline Setup Script            ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    # Check requirements
    if not check_requirements():
        logger.error("\n❌ System requirements not met")
        return 1
        
    # Install dependencies
    install_dependencies()
    
    # Create directories
    create_directories()
    
    # Download models
    download_clip_models()
    setup_direct25()
    
    # Test installation
    if test_installation():
        print("""
    ╔══════════════════════════════════════════════════════════╗
    ║              ✅ Setup completed successfully!            ║
    ╚══════════════════════════════════════════════════════════╝
    
    Next steps:
    1. Download Direct2.5 model weights (if available)
    2. Place them in models/direct25_base.safetensors
    3. Run: python main.py "your prompt" to generate 3D models
    
    Note: The pipeline will work with fallback models if weights
    are not available, but quality may be reduced.
        """)
        return 0
    else:
        logger.error("\n❌ Setup completed with errors")
        return 1


if __name__ == "__main__":
    sys.exit(main())