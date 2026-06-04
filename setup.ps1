# sEMG Fatigue Classification - Environment Setup Script
# Run in PowerShell: .\setup.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Creating virtual environment..."
python -m venv .venv

Write-Host "Activating and installing dependencies..."
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host ""
Write-Host "Setup complete! Activate with:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Quick start:"
Write-Host "  python preprocess.py"
Write-Host "  python train.py"
Write-Host "  python test.py --explain"
