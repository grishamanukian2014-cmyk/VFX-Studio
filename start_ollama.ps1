param(
    [string]$OllamaPath = 'D:\AI\Ollama\ollama.exe',
    [string]$ModelsRoot = 'D:\AI\Models\Ollama',
    [string]$LogRoot = '',
    [string]$ProfileRoot = '',
    [string]$TempRoot = '',
    [string]$Model = ''
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $OllamaPath -PathType Leaf)) {
    throw 'Ollama CLI not found. Install/extract official Ollama first, then pass its ollama.exe path with -OllamaPath. No download was attempted.'
}
if ($Model -and $Model -notmatch '^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,255}$') {
    throw 'Invalid model name.'
}
$alreadyRunning = $false
try { $null = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2; $alreadyRunning = $true } catch {}
if ($alreadyRunning) {
    throw 'Ollama is already running. Stop your existing Ollama instance before using this launcher, so the server can inherit the selected D: model directory. No process was stopped.'
}
$binary = [IO.Path]::GetFullPath($OllamaPath)
$runtimeFolder = Split-Path -Parent $binary
$modelsFolder = [IO.Path]::GetFullPath($ModelsRoot)
$logsFolder = if ($LogRoot) { [IO.Path]::GetFullPath($LogRoot) } else { Join-Path $runtimeFolder 'logs' }
$profileFolder = if ($ProfileRoot) { [IO.Path]::GetFullPath($ProfileRoot) } else { Join-Path $runtimeFolder 'home' }
$temporaryFolder = if ($TempRoot) { [IO.Path]::GetFullPath($TempRoot) } else { Join-Path $runtimeFolder 'temp' }
$localData = Join-Path $profileFolder 'AppData\Local'
$roamingData = Join-Path $profileFolder 'AppData\Roaming'
$cudaCache = Join-Path $temporaryFolder 'cuda-cache'
New-Item -ItemType Directory -Force -Path $modelsFolder,$logsFolder,$profileFolder,$temporaryFolder,$localData,$roamingData,$cudaCache | Out-Null
# These settings affect only the CLI/server child processes, never the user's
# registry environment, system PATH or PowerShell's automatic $HOME variable.
$environment = @{
    OLLAMA_MODELS=$modelsFolder; OLLAMA_HOST='127.0.0.1:11434'; OLLAMA_NO_CLOUD='1';
    OLLAMA_MAX_LOADED_MODELS='1'; OLLAMA_NUM_PARALLEL='1';
    USERPROFILE=$profileFolder; HOME=$profileFolder; LOCALAPPDATA=$localData; APPDATA=$roamingData;
    TEMP=$temporaryFolder; TMP=$temporaryFolder; CUDA_CACHE_PATH=$cudaCache
}
$names = @($environment.Keys)
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name,'Process') }
try {
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,[string]$environment[$name],'Process') }
    $ollamaServer = Start-Process -FilePath $binary -ArgumentList @('serve') -WindowStyle Hidden -PassThru `
        -WorkingDirectory $runtimeFolder `
        -RedirectStandardOutput (Join-Path $logsFolder 'server.out.log') -RedirectStandardError (Join-Path $logsFolder 'server.err.log')
    $ready = $false
    for ($attempt=0; $attempt -lt 60; $attempt++) {
        if ($ollamaServer.HasExited) { throw 'Ollama exited; inspect its log files.' }
        try { $null = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 1; $ready = $true; break } catch {}
        Start-Sleep -Milliseconds 250
    }
    if (-not $ready) { throw 'Ollama readiness timeout; inspect its log files. No model download was started.' }
    @{pid=$ollamaServer.Id;runtime=$runtimeFolder;runtime_exe=$binary;environment=$environment;
      started_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json -Depth 5 |
        Set-Content -LiteralPath (Join-Path $runtimeFolder 'daemon-metadata.json') -Encoding utf8
    $ollamaServer.Id | Set-Content -LiteralPath (Join-Path $runtimeFolder 'server.pid') -Encoding ascii
    Write-Output "Ollama PID: $($ollamaServer.Id); models: $modelsFolder; home: $profileFolder; temp: $temporaryFolder"
    if ($Model) {
        # Only an explicitly supplied -Model starts a weight download.
        & $binary pull $Model
        if ($LASTEXITCODE -ne 0) { throw 'Ollama model pull failed.' }
    }
    Write-Output 'Open VFX Studio AI -> Director -> Refresh Ollama and select an installed model.'
} finally {
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,$saved[$name],'Process') }
}
