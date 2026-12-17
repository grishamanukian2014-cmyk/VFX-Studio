param(
    [string]$RuntimePython = 'D:\AI\VFXH3Runtime\Scripts\python.exe',
    [string]$SourceDirectory = 'D:\AI\VFXH3Code'
)
$ErrorActionPreference = 'Stop'
$revision = 'ad03d884958b70cb53c0cbb8b5aa227955930db8'
New-Item -ItemType Directory -Path 'D:\AI\Cache\pip','D:\AI\Temp','D:\AI\Logs' -Force | Out-Null
$env:PIP_CACHE_DIR = 'D:\AI\Cache\pip'
$env:TEMP = 'D:\AI\Temp'
$env:TMP = 'D:\AI\Temp'
if (-not (Test-Path -LiteralPath $RuntimePython)) {
    $runtimeDirectory = Split-Path -Parent (Split-Path -Parent $RuntimePython)
    & py -3.13 -m venv $runtimeDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.13 with the py launcher.' }
}
if (-not (Test-Path -LiteralPath (Join-Path $SourceDirectory '.git'))) {
    & git clone --filter=blob:none --no-checkout https://github.com/aigc-apps/VideoX-Fun.git $SourceDirectory
    if ($LASTEXITCODE -ne 0) { throw 'VideoX-Fun download failed. Git is required.' }
}
& git -C $SourceDirectory sparse-checkout set videox_fun
if ($LASTEXITCODE -ne 0) { throw 'VideoX-Fun sparse checkout failed.' }
& git -C $SourceDirectory checkout --detach $revision
if ($LASTEXITCODE -ne 0) { throw 'Could not select the verified native runtime revision.' }
& $RuntimePython -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'H3 PyTorch installation failed.' }
& $RuntimePython -m pip install -r (Join-Path $PSScriptRoot 'requirements-h3.txt')
if ($LASTEXITCODE -ne 0) { throw 'H3 dependency installation failed.' }
$pathSetup = @'
import pathlib,site,sys
pathlib.Path(site.getsitepackages()[0], 'vfx-h3-upstream.pth').write_text(sys.argv[1]+'\n',encoding='utf-8')
'@
$pathSetup | & $RuntimePython - $SourceDirectory
if ($LASTEXITCODE -ne 0) { throw 'Native module path setup failed.' }
& $RuntimePython -c 'from videox_fun.models import MiniMaxH3ControlTransformer3DModel; from videox_fun.pipeline import MiniMaxH3ControlPipeline'
if ($LASTEXITCODE -ne 0) { throw 'H3 native import failed; model weights were not loaded.' }
& $RuntimePython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'H3 dependency conflict.' }
$runtimeDirectory = Split-Path -Parent (Split-Path -Parent $RuntimePython)
@{revision=$revision; source=$SourceDirectory} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtimeDirectory 'vfx-h3-runtime.json') -Encoding UTF8
