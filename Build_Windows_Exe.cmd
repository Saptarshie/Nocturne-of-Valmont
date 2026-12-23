@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Nocturne of Valmont v112 - Standalone Windows .exe Builder
echo ============================================================
echo.

where node >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js is not installed. Install Node.js LTS from https://nodejs.org/
    pause
    exit /b 1
)

where cargo >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Rust toolchain is not installed. Install rustup from https://rustup.rs/
    pause
    exit /b 1
)

echo [1/3] Downloading quantized FLAN-T5 ONNX weights into src-tauri\resources\fast...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\fetch_t5_model.ps1"
if errorlevel 1 (
    echo [ERROR] Failed to download FLAN-T5 model files.
    pause
    exit /b 1
)

echo.
echo [2/3] Installing Tauri v2 CLI dependencies...
call npm install
if errorlevel 1 (
    echo [ERROR] npm install failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Compiling standalone Windows NSIS installer (.exe)...
call npx tauri build --bundles nsis
if errorlevel 1 (
    echo [ERROR] Tauri build failed. Ensure Visual Studio C++ Build Tools are installed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   BUILD COMPLETE!
echo   Installer location:
echo   src-tauri\target\release\bundle\nsis\
echo ============================================================
explorer "%~dp0src-tauri\target\release\bundle\nsis"
pause
