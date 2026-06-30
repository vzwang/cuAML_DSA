@echo off
setlocal
cd /d "%~dp0"

set "OUT_DIR=build\bin"
set "BUILD_MODE=%~2"

echo ============================================================
echo  Building all 6 GPU variants
echo ============================================================

call "%~dp0cuda_build_env.bat" %~1
if errorlevel 1 goto :fail

if "%BUILD_MODE%"=="" set "BUILD_MODE=auto"

if /i "%BUILD_MODE%"=="auto" (
    if /i "%CUDA_ARCH%"=="sm_89" (
        set "BUILD_MODE=native"
    ) else (
        set "BUILD_MODE=native-fast"
    )
)

if /i "%BUILD_MODE%"=="native" (
    rem Native SASS build path. Keep this for RTX 4090D / Ada, e.g.:
    rem   build_all.bat sm_89
    set "ACTIVE_NVCC_FLAGS=%NVCC_FLAGS%"
) else if /i "%BUILD_MODE%"=="native-fast" (
    rem Native SASS build for smaller/local GPUs where full ptxas optimization can hang.
    rem This avoids PTX runtime JIT while keeping rebuilds practical on RTX 3050 Ti.
    rem Example:
    rem   build_all.bat sm_86 native-fast
    set "ACTIVE_NVCC_FLAGS=%NVCC_FLAGS% --Ofast-compile=max -diag-suppress=550"
) else if /i "%BUILD_MODE%"=="ptx" (
    rem PTX-only fallback for environments where ptxas hangs during native SASS assembly.
    rem Example:
    rem   build_all.bat sm_86 ptx
    set "ACTIVE_NVCC_FLAGS=%NVCC_OPT% -gencode=arch=compute_%CUDA_ARCH_NUM%,code=compute_%CUDA_ARCH_NUM% -DCUDA_TARGET_ARCH=%CUDA_ARCH_NUM% %NVCC_HOST_FLAGS% -Xcompiler /wd4819 -diag-suppress=177,546,550"
) else (
    echo Unknown build mode: %BUILD_MODE%
    echo Usage: build_all.bat [sm_86^|sm_89] [auto^|native^|native-fast^|ptx]
    goto :fail
)

echo Target arch: %CUDA_ARCH%
echo Build mode: %BUILD_MODE%
echo NVCC flags: %ACTIVE_NVCC_FLAGS%
echo Output dir: %~dp0%OUT_DIR%

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if errorlevel 1 goto :fail

echo [1/6] ML-DSA-44 ...
nvcc %ACTIVE_NVCC_FLAGS% -DALGORITHM=1 -DPARAM_MODE=2 main.cu -o "%OUT_DIR%\mldsa44.exe"
if errorlevel 1 goto :fail

echo [2/6] ML-DSA-65 ...
nvcc %ACTIVE_NVCC_FLAGS% -DALGORITHM=1 -DPARAM_MODE=3 main.cu -o "%OUT_DIR%\mldsa65.exe"
if errorlevel 1 goto :fail

echo [3/6] ML-DSA-87 ...
nvcc %ACTIVE_NVCC_FLAGS% -DALGORITHM=1 -DPARAM_MODE=5 main.cu -o "%OUT_DIR%\mldsa87.exe"
if errorlevel 1 goto :fail

echo [4/6] Aigis-sig1 ...
nvcc %ACTIVE_NVCC_FLAGS% -DALGORITHM=2 -DPARAM_MODE=1 main.cu -o "%OUT_DIR%\aigis1.exe"
if errorlevel 1 goto :fail

echo [5/6] Aigis-sig2 ...
nvcc %ACTIVE_NVCC_FLAGS% -DALGORITHM=2 -DPARAM_MODE=2 main.cu -o "%OUT_DIR%\aigis2.exe"
if errorlevel 1 goto :fail

echo [6/6] Aigis-sig3 ...
nvcc %ACTIVE_NVCC_FLAGS% -DALGORITHM=2 -DPARAM_MODE=3 main.cu -o "%OUT_DIR%\aigis3.exe"
if errorlevel 1 goto :fail

if not exist "%OUT_DIR%\mldsa44.exe" goto :missing_output
if not exist "%OUT_DIR%\mldsa65.exe" goto :missing_output
if not exist "%OUT_DIR%\mldsa87.exe" goto :missing_output
if not exist "%OUT_DIR%\aigis1.exe" goto :missing_output
if not exist "%OUT_DIR%\aigis2.exe" goto :missing_output
if not exist "%OUT_DIR%\aigis3.exe" goto :missing_output

echo.
echo All 6 variants built successfully in "%~dp0%OUT_DIR%".
exit /b 0

:missing_output
echo.
echo BUILD FAILED: one or more expected exe files were not generated.
exit /b 1

:fail
echo.
echo BUILD FAILED
exit /b 1
