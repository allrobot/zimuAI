@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ================================================
echo   Subtitle Generator - Build Script
echo ================================================
echo.

set "SCRIPT_NAME=subtitle_generator_standalone.py"
set "EXE_NAME=subtitle_generator.exe"
set "DIST_DIR=dist"
set "LIBS_DIR=%DIST_DIR%\libs"
set "SPEC_FILE=subtitle_generator_standalone.spec"

REM Locate python313 interpreter by absolute path (conda activate is unreliable
REM when cmd is spawned from PowerShell due to DOSKEY hook errors). Hardcoded
REM conda env path is reliable on this machine.
set "PYTHON=C:\ProgramData\Anaconda3\envs\python313\python.exe"
if not exist "%PYTHON%" (
    REM Fallback: try python in PATH
    where python >nul 2>nul
    if !errorlevel! equ 0 (
        set "PYTHON=python"
    ) else (
        echo Error: python not found ^(tried %PYTHON% and PATH^)
        pause
        exit /b 1
    )
)
echo Using Python: %PYTHON%

echo [1/4] Checking required files...
if not exist "%SCRIPT_NAME%" (
    echo Error: Script file %SCRIPT_NAME% not found
    pause
    exit /b 1
)

echo [2/4] Building EXE with PyInstaller...
"%PYTHON%" -m PyInstaller "%SPEC_FILE%" --noconfirm
if !errorlevel! neq 0 (
    echo Error: PyInstaller build failed
    pause
    exit /b 1
)

echo [3/4] Creating libs directory and installing dependencies...
if not exist "%LIBS_DIR%" mkdir "%LIBS_DIR%"

echo Installing faster-whisper and dependencies to libs directory...
"%PYTHON%" -m pip install --target="%LIBS_DIR%" faster-whisper ctranslate2
if !errorlevel! neq 0 (
    echo Error: Failed to install dependencies
    pause
    exit /b 1
)

echo Installing NVIDIA CUDA runtime libraries (cuBLAS / cuDNN for CUDA 12)...
"%PYTHON%" -m pip install --target="%LIBS_DIR%" nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
if !errorlevel! neq 0 (
    echo Default index failed, retrying with official PyPI index...
    "%PYTHON%" -m pip install --target="%LIBS_DIR%" -i https://pypi.org/simple nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
)
if !errorlevel! neq 0 (
    echo Warning: Failed to install NVIDIA CUDA libraries
    echo GPU support will require system-installed CUDA 12.x toolkit
)

echo [4/4] Copying config file...
if exist "config.ini" (
    copy "config.ini" "%DIST_DIR%\" >nul
    echo Copied config.ini to output directory
)

echo.
echo ================================================
echo              Build Complete!
echo ================================================
echo.
echo Output directory: %DIST_DIR%
echo EXE file: %DIST_DIR%\%EXE_NAME%
echo Libs directory: %LIBS_DIR%
echo Config file: %DIST_DIR%\config.ini
echo.
echo Usage:
echo 1. Extract Whisper large-v3 model to any directory
echo 2. Edit %DIST_DIR%\config.ini with model path
echo 3. Ensure FFmpeg is installed on system
echo 4. Double-click %EXE_NAME% to run
echo.
pause
