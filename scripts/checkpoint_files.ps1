# No downloading or policy bypass. List the local files and open the official repo.
$Path = Join-Path $HOME 'foundry-local-demo\models\unsloth\Qwen3.5-2B'
if (-not (Test-Path $Path)) { New-Item -ItemType Directory -Force $Path | Out-Null }
Get-ChildItem $Path
Write-Host 'Download missing configuration and tokenizer files via your approved method from https://huggingface.co/unsloth/Qwen3.5-2B/tree/main'
