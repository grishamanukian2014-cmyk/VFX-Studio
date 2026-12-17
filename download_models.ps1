param(
    [string]$CheckpointDirectory = 'D:\AI\Models\VACE_Skyreels_V3_R2V_Merge',
    [string]$ComponentsDirectory = 'D:\AI\Models\Wan2.1-VACE-14B-Diffusers',
    [string]$RuntimePython = 'D:\AI\VFXRuntime\Scripts\python.exe'
)
$ErrorActionPreference = 'Stop'
foreach ($folder in @('D:\AI\Cache\huggingface','D:\AI\Temp','D:\AI\Logs',$CheckpointDirectory,$ComponentsDirectory)) {
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
}
$env:PATH = (Split-Path -Parent $RuntimePython) + ';' + $env:PATH
$env:HF_HOME = 'D:\AI\Cache\huggingface'
$env:HF_HUB_CACHE = 'D:\AI\Cache\huggingface\hub'
$env:HF_XET_CACHE = 'D:\AI\Cache\huggingface\xet'
$env:TEMP = 'D:\AI\Temp'
$env:TMP = 'D:\AI\Temp'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
$env:HF_HUB_ETAG_TIMEOUT = '60'
$env:HF_HUB_DISABLE_XET = '1'
$statusFile = 'D:\AI\Logs\vfx-model-download-status.json'
try {
    @{status='running'; stage='merge'; started=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content $statusFile
    huggingface-cli download Inner-Reflections/VACE_Skyreels_V3_R2V_Merge --local-dir $CheckpointDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Merge download failed; rerun this script to resume.' }
    @{status='running'; stage='components'} | ConvertTo-Json | Set-Content $statusFile
    huggingface-cli download Wan-AI/Wan2.1-VACE-14B-Diffusers --local-dir $ComponentsDirectory --include 'model_index.json' 'transformer/config.json' 'vae/*' 'text_encoder/*' 'tokenizer/*' 'scheduler/*'
    if ($LASTEXITCODE -ne 0) { throw 'Component download failed; rerun this script to resume.' }
    & $RuntimePython -c 'import sys; from safetensors import safe_open; f=safe_open(sys.argv[1],framework=sys.argv[2],device=sys.argv[3]); assert len(f.keys()) > 0' (Join-Path $CheckpointDirectory 'wan-14B_vace_skyreels_v3_R2V_fp16_v1.safetensors') pt cpu
    if ($LASTEXITCODE -ne 0) { throw 'Checkpoint header verification failed.' }
    @{status='completed'; finished=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content $statusFile
} catch {
    @{status='failed'; error=$_.Exception.Message} | ConvertTo-Json | Set-Content $statusFile
    throw
}
