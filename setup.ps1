# Run from PowerShell. All settings are process-local, including the cache paths.
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:UV_CACHE_DIR = "$PSScriptRoot\.cache\uv"
    $env:UV_PYTHON_INSTALL_DIR = "$PSScriptRoot\.cache\python"
    $env:PIP_CACHE_DIR = "$PSScriptRoot\.cache\pip"
    $env:NUMBA_CACHE_DIR = "$PSScriptRoot\.cache\numba"
    $env:TEMP = "$PSScriptRoot\.cache\tmp"
    $env:TMP = $env:TEMP
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:AUTOSTITCH_PORTABLE = "1"
    $env:PYTHONUTF8 = "1"
    $env:UV_LINK_MODE = "copy"
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

    $python = "$PSScriptRoot\.venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python)) {
        if (Test-Path -LiteralPath .venv) {
            throw "Incomplete .venv. Move it aside before installing."
        }
        # exFAT cannot create uv's minor-version link. Verify the actual
        # interpreter by path before proceeding, even if linking failed.
        if (-not (Test-Path -Path "$env:UV_PYTHON_INSTALL_DIR\cpython-3.11.*\python.exe")) {
            uv python install 3.11 --no-bin --no-registry
        }
        $base = uv python find --system --no-python-downloads --managed-python 3.11
        if ($LASTEXITCODE -ne 0) { throw "CPython 3.11 unavailable" }
        uv venv --no-python-downloads --python $base .venv
        if ($LASTEXITCODE -ne 0) { throw "Cannot create .venv" }
    }
    & $python -c "import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 11)"
    if ($LASTEXITCODE -ne 0) { throw "Use a Python 3.11 virtual environment" }
    uv pip install --python $python -r requirements.lock
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw "Dependency check failed" }
    & $python -m pytest -q tests/test_portable.py
    if ($LASTEXITCODE -ne 0) { throw "Portable smoke test failed" }
}
finally {
    Pop-Location
}
