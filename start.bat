@echo off
echo ============================================================
echo Image Denoising System - Quick Start
echo ============================================================
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo.

REM Install requirements
echo Installing/Updating dependencies...
pip install -r requirements.txt
echo.

REM Check if dataset exists
if not exist "dataset\noisy" (
    echo WARNING: Dataset not found!
    echo.
    echo You have two options:
    echo 1. Download dataset from Google Drive and extract to 'dataset' folder
    echo 2. Create sample dataset by running: python create_sample_dataset.py
    echo.
    set /p choice="Do you want to create a sample dataset now? (y/n): "
    if /i "%choice%"=="y" (
        python create_sample_dataset.py
        echo.
    )
)

REM Check if models are trained
if not exist "trained_models\dl_model.h5" (
    echo.
    echo WARNING: Trained models not found!
    echo.
    echo You can:
    echo 1. Use FFT model (no training required)
    echo 2. Train models now (recommended)
    echo 3. Train later via web interface
    echo.
    set /p train_choice="Do you want to train models now? (y/n): "
    if /i "%train_choice%"=="y" (
        python train_models.py
        echo.
    )
)

REM Start the application
echo.
echo ============================================================
echo Starting Web Application...
echo ============================================================
echo.
echo Open your browser to: http://localhost:5000
echo Press Ctrl+C to stop the server
echo.

python app.py

pause
