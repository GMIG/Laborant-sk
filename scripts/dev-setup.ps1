Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
$workspaceRoot = Split-Path -Parent $projectRoot
$labCoreRoot = Join-Path $workspaceRoot "lab-core"
$toyMathRoot = Join-Path $workspaceRoot "toy-math-domain"
$venvRoot = Join-Path $projectRoot ".venv-labrat"

if (-not (Test-Path (Join-Path $projectRoot "pyproject.toml"))) {
    throw "Could not find labrat-sk pyproject.toml at '$projectRoot'."
}

if (-not (Test-Path (Join-Path $labCoreRoot "pyproject.toml"))) {
    throw "Could not find sibling lab-core project at '$labCoreRoot'."
}

if (-not (Test-Path (Join-Path $toyMathRoot "pyproject.toml"))) {
    throw "Could not find sibling toy-math-domain project at '$toyMathRoot'."
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv was not found on PATH. Install uv before running this setup script."
}

if (-not (Test-Path $venvRoot)) {
    Write-Host "Creating labrat-sk virtual environment at '$venvRoot'..." -ForegroundColor Cyan
    & uv venv $venvRoot
}

$env:UV_PROJECT_ENVIRONMENT = $venvRoot

Push-Location $projectRoot
try {
    Write-Host "Syncing labrat-sk with uv and dev extras..." -ForegroundColor Cyan
    & uv sync --extra dev

    $venvPython = Join-Path $venvRoot "Scripts\python.exe"
    Write-Host "Using Python from '$venvPython'..." -ForegroundColor Cyan
    & $venvPython -c "import sys; print(sys.executable)"

    Write-Host "Done. labrat-sk and sibling packages are installed through uv." -ForegroundColor Green
}
finally {
    Pop-Location
    Remove-Item Env:UV_PROJECT_ENVIRONMENT -ErrorAction SilentlyContinue
}
