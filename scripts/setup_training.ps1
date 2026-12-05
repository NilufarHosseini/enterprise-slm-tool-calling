$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path '.venv-training\Scripts\python.exe')) { python -m venv .venv-training }
$py = '.\.venv-training\Scripts\python.exe'
& $py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
# Current Unsloth Windows guide uses the cu130 PyTorch wheel. Verify its
# availability and your driver compatibility before executing on another PC.
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed; see README' }
& $py -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported()"
if ($LASTEXITCODE -ne 0) { throw 'CUDA/BF16 check failed' }
& $py -m pip install -e . -r requirements-training.txt
if ($LASTEXITCODE -ne 0) { throw 'training dependencies failed; see Unsloth Windows guide' }
& $py -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency conflicts; inspect pip output' }
& $py -m pip freeze | Out-File -Encoding utf8 outputs\training-environment.txt
