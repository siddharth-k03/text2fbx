#!/bin/bash
# Setup script for medical 3D generation pipeline

echo "=========================================="
echo "Medical 3D Pipeline Setup"
echo "=========================================="

# 1. Check CUDA
echo -e "\n1. Checking CUDA..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    echo "✓ CUDA available"
else
    echo "✗ CUDA not found. Please install NVIDIA drivers."
    exit 1
fi

# 2. Install Python dependencies
echo -e "\n2. Installing Python packages..."
pip install --upgrade pip

# Core dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Diffusion and vision models
pip install diffusers transformers accelerate

# Image processing
pip install kornia einops Pillow opencv-python

# 3D processing
pip install trimesh pyrender scikit-image

# Medical imaging (optional)
pip install nibabel pydicom

echo "✓ Dependencies installed"

# 3. Download Zero123 model
echo -e "\n3. Downloading Zero123 model..."
if [ ! -d "models/zero123-xl" ]; then
    pip install huggingface_hub
    python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='cvlab/zero123-xl', local_dir='models/zero123-xl')"
    echo "✓ Zero123 model downloaded"
else
    echo "✓ Zero123 model already exists"
fi

# 4. Download test heart image
echo -e "\n4. Downloading test heart image..."
mkdir -p test_data
if [ ! -f "test_data/heart_test.jpg" ]; then
    curl -L "https://www.models.pix4d.com/download/object/samples/organs/heart/heart.jpg" -o test_data/heart_test.jpg 2>/dev/null || \
    curl -L "https://upload.wikimedia.org/wikipedia/commons/thumb/f/ff/Diagram_of_the_human_heart_%28cropped%29.svg/800px-Diagram_of_the_human_heart_%28cropped%29.svg.png" -o test_data/heart_test.jpg || \
    echo "⚠ Could not download test image. Please provide your own heart image."
else
    echo "✓ Test image already exists"
fi

# 5. Create __init__ files
echo -e "\n5. Creating package structure..."
touch src/__init__.py
touch src/models/__init__.py
touch src/core/__init__.py
touch src/validation/__init__.py
echo "✓ Package structure created"

echo -e "\n=========================================="
echo "✓ Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. If test image download failed, place a heart image at: test_data/heart_test.jpg"
echo "2. Run the test: python tests/test_heart_generation.py test_data/heart_test.jpg"
echo ""
