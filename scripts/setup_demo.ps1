$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path '.venv-demo\Scripts\python.exe')) { python -m venv .venv-demo }
$py = '.\.venv-demo\Scripts\python.exe'
& $py -m pip install -U pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
& $py -m pip install -e . -r requirements-demo.txt
if ($LASTEXITCODE -ne 0) { throw 'demo installation failed' }
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'tests failed' }
