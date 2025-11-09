# Quick Start Guide

Get Running in 5 Minutes

Step 1: Check environment
```
python scripts/setup/check_environment_macos.py
```

Step 2: Quick test (no model download)
```
python tests/quick_test_macos.py
```
Expected:
- Device detection prints backend (MPS/CUDA/CPU)
- CLIP Validator runs and prints a score
- SDF Fusion runs a minimal pass and prints an SDF shape

Step 3: Download Zero123 model (one-time, ~10 min)
```
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='cvlab/zero123-xl', local_dir='models/zero123-xl')"
```

Step 4: Run full pipeline
```
# Minimal test (fast)
python tests/test_heart_generation.py test_data/heart_diagram.png --views 8 --resolution 64 --iterations 10

# Higher quality (slower)
python tests/test_heart_generation.py test_data/heart_diagram.png --views 32 --resolution 256 --iterations 100
```

What You Get

Outputs:
- `outputs/heart_test/views/` — Generated multi-view images
- `outputs/heart_test/heart_sdf.pt` — 3D SDF volume
- `outputs/heart_test/heart.obj` — Final 3D mesh

Troubleshooting

- "Zero123 model not found": run Step 3 to download the model
- "Image file not found": ensure `test_data/heart_diagram.png` exists
- "Out of memory": reduce resolution (`--resolution 64`) or views (`--views 8`)

Next Steps

- See `README.md` for complete documentation
- See `docs/MEDICAL_DATASETS.md` for medical data sources
- Run benchmarks with `tests/benchmark_all_phases.py`

