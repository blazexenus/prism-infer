@echo off
setlocal
cd /d "%~dp0.."
if not exist target\hal mkdir target\hal
if errorlevel 1 exit /b 1
if not defined VSCMD_VER (
  for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
)
if not defined VSCMD_VER call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
pushd target\hal
set "SRC=..\..\crates\hal\csrc"
cl /nologo /utf-8 /O2 /MT /LD /std:c11 /DPRISM_VULKAN_BUILD_PLUGIN=1 /I%SRC% %SRC%\vulkan\prism_hal_vulkan.c %SRC%\prism_exec_runtime.c /Fe:prism_hal_vulkan.dll
if errorlevel 1 exit /b 1
if /i "%~1"=="" goto done
set "CUDA_OUT="
if /i "%~1"=="cuda13" set "CUDA_OUT=prism_hal_cuda13.dll"
if /i "%~1"=="cuda12" set "CUDA_OUT=prism_hal_cuda12.dll"
if /i "%~1"=="cuda-legacy" set "CUDA_OUT=prism_hal_cuda.dll"
if /i "%~1"=="cuda" (
  nvcc --version >nul 2>&1
  if errorlevel 1 (
    popd
    exit /b 1
  )
  for /f "tokens=5 delims=, " %%v in ('nvcc --version ^| findstr /i "release"') do (
    for /f "tokens=1 delims=." %%m in ("%%v") do (
      if "%%m"=="13" set "CUDA_OUT=prism_hal_cuda13.dll"
      if "%%m"=="12" set "CUDA_OUT=prism_hal_cuda12.dll"
    )
  )
  if not defined CUDA_OUT set "CUDA_OUT=prism_hal_cuda.dll"
)
if not defined CUDA_OUT (
  echo Usage: %~nx0 [cuda^|cuda13^|cuda12^|cuda-legacy] >&2
  popd
  exit /b 2
)
nvcc -std=c++17 -O3 -shared --cudart static -Xcompiler "/utf-8" -I%SRC% -I%SRC%\cuda ^
  -gencode arch=compute_75,code=sm_75 ^
  -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 ^
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 ^
  -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 ^
  -gencode arch=compute_120a,code=sm_120a %SRC%\prism_hal_cuda_plugin.cu -o %CUDA_OUT%
if errorlevel 1 (
  popd
  exit /b 1
)
:done
popd
