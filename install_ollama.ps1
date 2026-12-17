param(
    [string]$RuntimeRoot = 'D:\AI\Ollama',
    [string]$ModelsRoot = 'D:\AI\Models\Ollama',
    [string]$DownloadRoot = 'D:\AI\Downloads\Ollama',
    [string]$ReleaseTag = '',
    [string]$Model = '',
    [switch]$NoStart
)
$ErrorActionPreference = 'Stop'
# Official standalone Windows CLI; no installer, administrator rights, PATH
# registration or startup task. Model download requires an explicit -Model.
# Sources: https://docs.ollama.com/windows
#          https://api.github.com/repos/ollama/ollama/releases/latest
if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) {
    throw 'This installer targets 64-bit Windows.'
}
if ($ReleaseTag -and $ReleaseTag -notmatch '^v[0-9]+\.[0-9]+\.[0-9]+(?:[-.][a-zA-Z0-9.-]+)?$') {
    throw 'Invalid official release tag.'
}
if ($Model -and $Model -notmatch '^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,255}$') { throw 'Invalid model name.' }
if ($NoStart -and $Model) { throw '-Model requires starting the daemon; omit -NoStart.' }
$runtimeFolder = [IO.Path]::GetFullPath($RuntimeRoot)
$modelsFolder = [IO.Path]::GetFullPath($ModelsRoot)
$downloadsFolder = [IO.Path]::GetFullPath($DownloadRoot)
$binary = Join-Path $runtimeFolder 'ollama.exe'
if (Test-Path -LiteralPath $binary) {
    throw "Ollama already exists at $binary. This first-install script does not overwrite a running or existing runtime. Use start_ollama.ps1 to launch it."
}
if ((Test-Path -LiteralPath $runtimeFolder) -and @(Get-ChildItem -LiteralPath $runtimeFolder -Force).Count) {
    throw "The runtime folder is not empty: $runtimeFolder. Choose an empty runtime directory; no files were removed."
}
$alreadyRunning = $false
try { $null = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2; $alreadyRunning=$true } catch {}
if ($alreadyRunning) {
    throw 'A local Ollama daemon is already responding. Its model directory is unknown to this installer. Stop your own existing instance first; no process was stopped.'
}
$launcher = Join-Path $PSScriptRoot 'start_ollama.ps1'
if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) { throw 'Keep start_ollama.ps1 beside this installer.' }
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$headers = @{ 'User-Agent'='VFX-Studio-AI-Ollama-Installer'; 'Accept'='application/vnd.github+json' }
$endpoint = if ($ReleaseTag) {
    'https://api.github.com/repos/ollama/ollama/releases/tags/'+$ReleaseTag
} else { 'https://api.github.com/repos/ollama/ollama/releases/latest' }
$release = Invoke-RestMethod -Uri $endpoint -Headers $headers -TimeoutSec 30
$asset = @($release.assets | Where-Object { $_.name -eq 'ollama-windows-amd64.zip' })
if ($asset.Count -ne 1) { throw 'The official release has no unique Windows AMD64 standalone archive.' }
$asset = $asset[0]
if ([string]$asset.digest -notmatch '^sha256:([0-9a-fA-F]{64})$') {
    throw 'The official GitHub asset has no SHA256 digest. Installation stopped before download; no unverified archive will be extracted.'
}
$expectedHash = $Matches[1].ToLowerInvariant()
$archiveUri = [Uri]$asset.browser_download_url
if ($archiveUri.Scheme -ne 'https' -or $archiveUri.Host -ne 'github.com' -or
    $archiveUri.AbsolutePath -notlike '/ollama/ollama/releases/download/*/ollama-windows-amd64.zip') {
    throw 'Unexpected official archive URL.'
}
New-Item -ItemType Directory -Force -Path $downloadsFolder | Out-Null
$archive = Join-Path $downloadsFolder ('ollama-'+[string]$release.tag_name+'-windows-amd64.zip')
$ready = $false
if (Test-Path -LiteralPath $archive -PathType Leaf) {
    $ready = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -eq $expectedHash
    if (-not $ready) { throw "An existing archive has the wrong SHA256: $archive. Remove only that file or choose another DownloadRoot; no existing file was overwritten." }
}
if (-not $ready) {
    # Admission headroom for archive + extraction, not a hardware requirement.
    $downloadDrive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($downloadsFolder))
    if ($downloadDrive.AvailableFreeSpace -lt ([long]$asset.size*4+1GB)) {
        throw 'Insufficient staging space on the selected download drive.'
    }
    Write-Output "Downloading official $($release.tag_name) portable runtime to $archive"
    Invoke-WebRequest -Uri $archiveUri.AbsoluteUri -OutFile $archive -UseBasicParsing -TimeoutSec 3600
    $actualHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) { throw 'Official archive SHA256 verification failed; nothing was extracted.' }
}
New-Item -ItemType Directory -Force -Path $runtimeFolder,$modelsFolder | Out-Null
Expand-Archive -LiteralPath $archive -DestinationPath $runtimeFolder
if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) { throw 'The verified archive did not contain the expected root ollama.exe.' }
$profileFolder = Join-Path $runtimeFolder 'home'
$temporaryFolder = Join-Path $runtimeFolder 'temp'
$logsFolder = Join-Path $runtimeFolder 'logs'
$settings = @{ OllamaPath=$binary;ModelsRoot=$modelsFolder;ProfileRoot=$profileFolder;TempRoot=$temporaryFolder;LogRoot=$logsFolder }
$settings | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtimeFolder 'launch-settings.json') -Encoding utf8
Copy-Item -LiteralPath $launcher -Destination (Join-Path $runtimeFolder 'start_ollama.ps1')
$launchHelper = @'
$ErrorActionPreference = 'Stop'
$value = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'launch-settings.json') -Raw | ConvertFrom-Json
$launch = @{}
foreach ($field in $value.PSObject.Properties) { $launch[$field.Name] = [string]$field.Value }
& (Join-Path $PSScriptRoot 'start_ollama.ps1') @launch
'@
$launchHelper | Set-Content -LiteralPath (Join-Path $runtimeFolder 'start-local.ps1') -Encoding utf8
@{version=[string]$release.tag_name;source=$endpoint;archive_url=$archiveUri.AbsoluteUri;archive=$archive;
  archive_sha256=$expectedHash;sha256_source='Official GitHub release asset digest';runtime=$runtimeFolder;
  models=$modelsFolder;home=$profileFolder;temp=$temporaryFolder;installed_utc=[DateTime]::UtcNow.ToString('o')} |
    ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $runtimeFolder 'install-metadata.json') -Encoding utf8
Write-Output "Installed verified portable Ollama at $binary. No system PATH or startup setting was changed."
if (-not $NoStart) {
    if ($Model) { $settings['Model']=$Model }
    & $launcher @settings
}
