param(
    [string]$ModelDirectory = 'D:\AI\Models\MiniMax-H3',
    [string]$ControlDirectory = 'D:\AI\Models\MiniMax-H3-Fun-Controlnet-Union-2.0',
    [string]$RuntimePython = 'D:\AI\VFXH3Runtime\Scripts\python.exe',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $ModelDirectory,$ControlDirectory,'D:\AI\Cache\huggingface','D:\AI\Temp' -Force | Out-Null
$env:PATH = (Split-Path -Parent $RuntimePython) + ';' + $env:PATH
$env:HF_HOME = 'D:\AI\Cache\huggingface'
$env:TEMP = 'D:\AI\Temp'
$env:TMP = 'D:\AI\Temp'
Write-Output 'Native BF16 H3 files require substantially more disk/RAM than the Comfy quantized recipe. Model license: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE'
$checker = Join-Path $PSScriptRoot 'src\models\minimax_h3\download_check.py'
if (-not (Test-Path -LiteralPath $checker)) { $checker = Join-Path $PSScriptRoot '_internal\src\models\minimax_h3\download_check.py' }
& $RuntimePython $checker --model-dir $ModelDirectory --control-dir $ControlDirectory --report 'D:\AI\Logs\h3-storage-plan.json'
if ($LASTEXITCODE -ne 0) { throw 'H3 storage check failed. No weight download was started.' }
if ($CheckOnly) { return }
& huggingface-cli download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir $ModelDirectory --include 'model_index.json' 'modular_model_index.json' 'transformer_ref/*' 'vae/*' 'audio_vae/*' 'text_encoder/*' 'tokenizer/*' 'processor/*' 'scheduler/*' 'audio_scheduler/*' 'LICENSE'
if ($LASTEXITCODE -ne 0) { throw 'H3 download failed. Rerun to resume.' }
& huggingface-cli download alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0 --revision 7d2c95de2e351ed6a0b360af45f62daa04c26f88 --local-dir $ControlDirectory --include 'MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors' 'README.md' 'LICENSE'
if ($LASTEXITCODE -ne 0) { throw 'H3 ControlNet download failed. Rerun to resume.' }
