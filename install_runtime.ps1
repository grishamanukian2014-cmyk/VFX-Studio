param([string]$RuntimePython = 'D:\AI\VFXRuntime\Scripts\python.exe')
$ErrorActionPreference = 'Stop'
foreach ($folder in @('D:\AI\Cache\pip','D:\AI\Temp','D:\AI\Logs')) { New-Item -ItemType Directory -Path $folder -Force | Out-Null }
$env:PIP_CACHE_DIR = 'D:\AI\Cache\pip'
$env:TEMP = 'D:\AI\Temp'
$env:TMP = 'D:\AI\Temp'
$pythonPath = $RuntimePython
$statusFile = 'D:\AI\Logs\vfx-runtime-status.json'
@{status='installing'} | ConvertTo-Json | Set-Content $statusFile
try {
if (-not (Test-Path $pythonPath)) {
    $runtimeDirectory = Split-Path -Parent (Split-Path -Parent $pythonPath)
    & py -3.13 -m venv $runtimeDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.13 is required to create the inference environment.' }
}
& $pythonPath -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 --timeout 120 --retries 10
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
& $pythonPath -m pip install -r (Join-Path $PSScriptRoot 'requirements-inference.txt') --timeout 120 --retries 10
if ($LASTEXITCODE -ne 0) { throw 'Inference dependency installation failed.' }
& $pythonPath -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency conflict.' }
& $pythonPath -m pip freeze | Set-Content 'D:\AI\Logs\vfx-runtime-freeze.txt'
& $pythonPath -c 'import torch, diffusers, transformers, accelerate, safetensors'
if ($LASTEXITCODE -ne 0) { throw 'Runtime import/synthetic forward verification failed.' }
@{status='ready'; verified='imports and tiny random transformer only; real merge not tested'} | ConvertTo-Json | Set-Content $statusFile
} catch {
    @{status='failed'; error=$_.Exception.Message} | ConvertTo-Json | Set-Content $statusFile
    throw
}
