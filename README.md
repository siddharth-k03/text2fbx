Text2FBX — Medical 3D Generation Pipeline

A 3D reconstruction pipeline that generates meshes from text prompts using Zero123 multi-view generation and SDF fusion. The primary supported environment is Windows with NVIDIA CUDA (RTX 3090). A macOS quick test is included for basic validation without large model downloads.

Features

- Medical-oriented multi-view generation (Zero123-XL) and SDF fusion
- CLIP-based semantic validation of generated views
- GPU-accelerated marching cubes and mesh post-processing
- Configurable quality presets and benchmarking mode

System Requirements

- Hardware:
  - Windows + NVIDIA GPU (RTX 3090 recommended; 24 GB VRAM)
  - Disk: ~10 GB for models/outputs
  - RAM: 16 GB minimum (32 GB recommended)
- Software:
  - Python 3.9+
  - CUDA 11.8 drivers/toolkit for full pipeline on Windows/NVIDIA
  - macOS (Apple Silicon) supported for the quick test only

Quick Start

1) Install dependencies

- Windows/NVIDIA (CUDA):
  - Create and activate a virtual environment, then:
    - `pip install -r requirements.txt` (CUDA default), or
    - `pip install -r requirements-cuda.txt`

- macOS Apple Silicon or CPU-only (quick test only):
  - Follow PyTorch installation instructions for your platform (MPS/CPU), then:
    - `pip install -r requirements-cpu.txt`

2) Clone external dependency (Direct2.5):

```
mkdir -p external
cd external
git clone --depth 1 https://github.com/ashawkey/ml-direct2.5.git ml-direct2.5
cd ..
```

3) Download Zero123 model (~5 GB, one-time) for full pipeline:

```
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='cvlab/zero123-xl', local_dir='models/zero123-xl')"
```

4) Run a quick test (no large model required):

```
python tests/quick_test_macos.py
```

5) Run the full test (after model download):

```
python tests/test_heart_generation.py test_data/heart_diagram.png --views 8 --resolution 64
```

Usage

Basic usage (Windows/CUDA):

```
python main.py "a wooden chair"
python main.py "a sports car" --quality fast
python main.py "a medieval castle" --quality quality --seed 42
```

Quality presets:

| Preset   | Time | SDF Resolution | Mesh Vertices | Texture | Use Case       |
|----------|------|----------------|---------------|---------|----------------|
| fast     | ~2 s | 128^3          | ~10K          | 1024    | Quick previews |
| balanced | ~4 s | 160^3          | ~30K          | 2048    | Standard use   |
| quality  | ~6 s | 192^3          | ~50K          | 4096    | Final assets   |

Advanced:

- Interactive mode: `python main.py` (then enter prompts)
- Batch processing: `python main.py --batch prompts.txt` (one prompt per line)
- Benchmarking: `python main.py --benchmark`

Command line options:

```
python main.py [prompt] [options]

Options:
  --quality {fast,balanced,quality}  Quality preset (default: balanced)
  --seed SEED                        Random seed for reproducibility
  --config CONFIG                    Path to config file
  --no-cache                         Disable caching
  --benchmark                        Run benchmark mode
  --batch FILE                       Process multiple prompts from file
  --output-dir DIR                   Custom output directory
  --log-level {DEBUG,INFO,WARNING,ERROR}  Logging level
```

Architecture (High Level)

1. Text encoding (CLIP ViT-L/14)
2. Triplane generation (Direct2.5; 3 views XY/XZ/YZ)
3. SDF fusion (differentiable rasterization; Eikonal regularization)
4. Mesh extraction (GPU marching cubes; adaptive sampling)
5. Post-processing (smoothing, decimation, refinement, UV mapping)
6. Export (FBX/OBJ/GLTF/USD)

See `configs/config_3090.yaml` for tunables (precision, views, fusion, marching cubes, post-processing, export, caching, profiling).

Configuration

Edit `configs/config_3090.yaml` to customize device, presets, fusion, marching cubes, post-processing, optimization, export, and monitoring. The defaults target an RTX 3090 (24 GB VRAM).

Troubleshooting

- CUDA not available: ensure NVIDIA drivers and CUDA 11.8 are installed.
- CUDA out of memory: reduce preset (use `--quality fast`) or lower SDF resolution/views in the config.
- Missing models: run the model download command or `scripts/download_zero123.py`.

Notes on Platform Support

- Windows + NVIDIA CUDA: full pipeline supported (primary target).
- macOS Apple Silicon (MPS) and CPU-only: quick test script validates key components; full pipeline performance/features may be limited.

License

This project is released under the MIT License. See `LICENSE` for details.

