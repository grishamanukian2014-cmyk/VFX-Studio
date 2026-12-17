$configPath = if ($env:VFX_CONFIG) { $env:VFX_CONFIG } else { Join-Path $PSScriptRoot 'config\desktop.json' }
$engineConfig = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
foreach ($entry in $engineConfig.environment.PSObject.Properties) {
    [Environment]::SetEnvironmentVariable($entry.Name, [string]$entry.Value, 'Process')
}
& $engineConfig.python (Join-Path $PSScriptRoot 'src\vfx.py') --config $configPath @args
exit $LASTEXITCODE
