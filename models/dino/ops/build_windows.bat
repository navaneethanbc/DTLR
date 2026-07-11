@echo off
REM Build MultiScaleDeformableAttention on Windows (VS 2022 + CUDA 12.4)
setlocal

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
    echo ERROR: VS 2022 Build Tools not found. Install "Desktop development with C++".
    exit /b 1
)

set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set TORCH_CUDA_ARCH_LIST=8.6
set DISTUTILS_USE_SDK=1

where cl
where nvcc
if errorlevel 1 (
    echo ERROR: cl.exe or nvcc.exe not on PATH.
    exit /b 1
)

cd /d "%~dp0"
call "D:\FYP\FYP\APP\.venv\Scripts\activate.bat"
pip install ninja
pip install -e . --no-build-isolation
if errorlevel 1 exit /b 1

python test.py
echo.
echo Build OK. You can run the APP with run.bat
