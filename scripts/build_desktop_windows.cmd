@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0.."
set "ROOT_DIR=%CD%"
set "TENDOU_VERSION=0.17.1-stable"
if exist "%ROOT_DIR%\VERSION.txt" (
    for /f "usebackq delims=" %%v in ("%ROOT_DIR%\VERSION.txt") do (
        if not "%%v"=="" set "TENDOU_VERSION=%%v"
    )
)

echo ============================================================================
echo   TENDOU STUDIO v%TENDOU_VERSION% — WINDOWS 11 TAURI v2 DESKTOP BUILD (WebView2)
echo ============================================================================
echo.

where npm >nul 2>&1 || (echo [ERROR] Node.js / npm not found in PATH. & exit /b 1)
where cargo >nul 2>&1
if errorlevel 1 (
    if exist "%USERPROFILE%\.cargo\bin\cargo.exe" set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
)
where cargo >nul 2>&1 || (echo [ERROR] Rust / cargo not found in PATH. Install via https://rustup.rs & exit /b 1)

where link.exe >nul 2>&1
if errorlevel 1 (
    set "VCVARS="
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS (
        set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
        if exist "!VSWHERE!" (
            for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
                if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
            )
        )
    )
    if not defined VCVARS (
        echo [ERROR] MSVC vcvars64.bat not found! Install "Desktop development with C++".
        exit /b 1
    )
    call "!VCVARS!" || exit /b 1
)

echo [1/3] Building Tendou Studio React+TS frontend (ui\dist)...
call npm --prefix ui install --no-audit --no-fund || exit /b 1
call npm --prefix ui run build || exit /b 1

echo [2/3] Building Windows Tauri v2 desktop application (WebView2)...
cargo tauri --version >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing tauri-cli via cargo...
    cargo install tauri-cli --version "^2" --locked || exit /b 1
)
pushd desktop\src-tauri
cargo tauri build --bundles msi,nsis
set "RC=%errorlevel%"
popd
if not "%RC%"=="0" exit /b %RC%

echo [3/3] Windows Tauri v2 Desktop build complete!
echo       Installers: desktop\src-tauri\target\release\bundle\msi\ and nsis\
exit /b 0
