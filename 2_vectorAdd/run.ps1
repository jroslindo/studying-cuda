$ErrorActionPreference = "Stop"

if (-not (Test-Path .\hello_cuda.exe)) {
    Write-Host "Executable not found. Building first..."
    .\build.ps1
}

if (-not (Test-Path .\hello_cuda.exe)) {
    throw "Build did not produce hello_cuda.exe."
}

.\hello_cuda.exe
