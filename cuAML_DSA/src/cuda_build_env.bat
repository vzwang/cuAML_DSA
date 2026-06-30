@echo off
rem Common CUDA build settings.
rem Usage: call "%~dp0cuda_build_env.bat" [sm_86|sm_89]

if not "%~1"=="" (
    set "CUDA_ARCH=%~1"
)

if not defined CUDA_ARCH (
    for /f "tokens=1,2 delims=." %%A in ('nvidia-smi --query-gpu^=compute_cap "--format=csv,noheader" 2^>nul') do (
        if not defined CUDA_ARCH set "CUDA_ARCH=sm_%%A%%B"
    )
)

if not defined CUDA_ARCH (
    set "CUDA_ARCH=sm_89"
)

if /i "%CUDA_ARCH%"=="sm_39" (
    echo [WARN] RTX 4090/Ada is sm_89, not sm_39. Using sm_89.
    set "CUDA_ARCH=sm_89"
)

set "CUDA_ARCH_NUM=%CUDA_ARCH:sm_=%"
set "CUDA_ARCH_NUM=%CUDA_ARCH_NUM:compute_=%"

if not defined NVCC_OPT set "NVCC_OPT=-O2"
if not defined NVCC_HOST_FLAGS set "NVCC_HOST_FLAGS="
set "NVCC_FLAGS=%NVCC_OPT% -arch=%CUDA_ARCH% -DCUDA_TARGET_ARCH=%CUDA_ARCH_NUM% %NVCC_HOST_FLAGS% -Xcompiler /wd4819 -diag-suppress=177,546"
if "%NVCC_VERBOSE%"=="1" set "NVCC_FLAGS=%NVCC_FLAGS% --ptxas-options=-v"

where cl.exe >nul 2>nul
if errorlevel 1 call :try_vsdev

where cl.exe >nul 2>nul
if errorlevel 1 (
    echo [WARN] cl.exe was not found in PATH. Install Visual Studio Build Tools with the C++ workload,
    echo [WARN] or run this from an x64 Native Tools Prompt before invoking nvcc.
)

exit /b 0

:try_vsdev
set "VSINSTALL="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
if not defined VSINSTALL if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools"
if not defined VSINSTALL if exist "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools"
if not defined VSINSTALL if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles%\Microsoft Visual Studio\2022\Community"
if not defined VSINSTALL if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles%\Microsoft Visual Studio\2022\Professional"
if not defined VSINSTALL if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise"
if not defined VSINSTALL if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" set "VSINSTALL=%ProgramFiles(x86)%\Microsoft Visual Studio\2019\Community"
if not defined VSINSTALL if exist "%VSWHERE%" (
    for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VSINSTALL=%%I"
    )
)

if defined VSINSTALL call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
exit /b 0
