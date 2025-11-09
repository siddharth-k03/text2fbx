@echo off
echo ========================================
echo Text2FBX Setup for Windows (RTX 3090)
echo ========================================
echo.

REM Check for Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found. Please install Python 3.9 or higher.
    exit /b 1
)

REM Check for CUDA
nvcc --version >nul 2>&1
if errorlevel 1 (
    echo Warning: CUDA toolkit not found. Please ensure CUDA 11.8 is installed.
    echo Download from: https://developer.nvidia.com/cuda-11-8-0-download-archive
    pause
)

REM Check for GPU
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo Error: NVIDIA GPU not detected or drivers not installed.
    exit /b 1
)

echo Detected GPU:
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo.

REM Create virtual environment
echo Creating Python virtual environment...
python -m venv venv
if errorlevel 1 (
    echo Error: Failed to create virtual environment.
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install PyTorch with CUDA support
echo Installing PyTorch with CUDA 11.8 support...
pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 --index-url https://download.pytorch.org/whl/cu118

REM Install other requirements
echo Installing requirements...
pip install -r requirements.txt

REM Install xformers for memory efficiency (RTX 3090 specific)
echo Installing xformers for RTX 3090...
pip install xformers==0.0.22 --index-url https://download.pytorch.org/whl/cu118

REM Create necessary directories
echo Creating directories...
if not exist models mkdir models
if not exist outputs mkdir outputs
if not exist cache mkdir cache
if not exist logs mkdir logs
if not exist temp mkdir temp

REM Download models (optional - uncomment if you have model URLs)
REM echo Downloading models...
REM curl -L https://your-model-url/direct25_base.safetensors -o models\direct25_base.safetensors
REM curl -L https://your-model-url/att3d_amortized.pth -o models\att3d_amortized.pth

REM Verify installation
echo.
echo Verifying installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"Not available\"}')"

if errorlevel 1 (
    echo Error: Installation verification failed.
    exit /b 1
)

echo.
echo ========================================
echo Setup completed successfully!
echo ========================================
echo.
echo To run the pipeline:
echo   1. Activate the environment: venv\Scripts\activate.bat
echo   2. Run: python main.py "your text prompt"
echo.
echo For GUI mode:
echo   python gui.py
echo.
pause