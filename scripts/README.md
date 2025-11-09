# Scripts Directory

Utility scripts for setup, model download, and experimentation.

Directory Structure

```
scripts/
  README.md                 # This file
  download_zero123.py       # Download Zero123 & related models
  run_all_tasks.py          # Run pipeline tasks
  setup/                    # Setup and installation scripts
  notebooks/                # Jupyter notebooks and experiments
```

Main Scripts

download_zero123.py
- Downloads required models from Hugging Face:
  - Zero123‑XL (~8 GB)
  - Stable Diffusion 2.1 (~5 GB)
  - CLIP ViT‑Base (~500 MB)
- Usage:
  - `python scripts/download_zero123.py`

run_all_tasks.py
- Runs pipeline tasks for testing.
- Usage:
  - `python scripts/run_all_tasks.py`

Setup Scripts (setup/)

- `bootstrap_models.py` — Bootstrap model initialization
- `setup_models.py` — Model setup and configuration
- `check_environment_macos.py` — Verify macOS environment
- `setup_medical_pipeline.sh` — Bash setup (Linux/macOS)
- `setup_windows.bat` — Windows setup script

Usage:
```
# macOS/Linux
bash scripts/setup/setup_medical_pipeline.sh

# Windows
scripts\setup\setup_windows.bat
```

Notebooks (notebooks/)

- `Samrudh_Zero123_Pipeline.ipynb` — Zero123 pipeline experiments
- `Samrudh_Metrics.ipynb` — Metrics analysis and evaluation
- `samrudh_zero123_pipeline.py` — Python version of pipeline code

Usage:
```
jupyter notebook scripts/notebooks/
```

Quick Commands

```
# Download models
python scripts/download_zero123.py

# Check environment (macOS)
python scripts/setup/check_environment_macos.py

# Run notebooks
cd scripts/notebooks
jupyter notebook
```

Notes

- Setup scripts should be run once during initial installation
- Download script must be run before first use (downloads ~14 GB)
- Notebooks are for experimentation and are not required for production use

