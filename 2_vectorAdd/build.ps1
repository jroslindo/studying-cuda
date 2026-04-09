$ErrorActionPreference = "Stop"

$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if (-not $nvcc) {
    throw "nvcc was not found in PATH. Open a shell with the CUDA Toolkit configured first."
}

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe was not found. Visual Studio appears to be missing or installed in an unexpected way."
}

$vsInstall = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) {
    throw "No Visual Studio installation with C++ tools was found."
}

$vsDevCmd = Join-Path $vsInstall "Common7\Tools\VsDevCmd.bat"
if (-not (Test-Path $vsDevCmd)) {
    throw "VsDevCmd.bat was not found at $vsDevCmd."
}

$clCandidates = Get-ChildItem (Join-Path $vsInstall "VC\Tools\MSVC") -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending |
    ForEach-Object { Join-Path $_.FullName "bin\Hostx64\x64\cl.exe" } |
    Where-Object { Test-Path $_ }

$clPath = $clCandidates | Select-Object -First 1
if (-not $clPath) {
    throw "Could not find the x64 MSVC compiler under $vsInstall."
}

$nvccPath = $nvcc.Source
$compileCommand = "`"$vsDevCmd`" -arch=amd64 -host_arch=amd64 && `"$nvccPath`" -ccbin `"$clPath`" -o hello_cuda.exe main.cu"

cmd /c $compileCommand
if ($LASTEXITCODE -ne 0) {
    throw "nvcc build failed with exit code $LASTEXITCODE."
}
