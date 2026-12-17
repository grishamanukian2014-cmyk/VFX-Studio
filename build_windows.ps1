param([string]$Python = 'python', [switch]$SingleFile)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & $Python "$PSScriptRoot\blender_addon\package.py"
    if ($LASTEXITCODE -ne 0) { throw 'Blender add-on packaging failed' }
    $layout = @('--onedir', '--name', 'VFX Studio')
    if ($SingleFile) {
        $layout = @('--onefile', '--name', 'VFX Studio')
        $layout += @('--add-data', "$PSScriptRoot\config\desktop.json;config")
        $layout += @('--add-data', "$PSScriptRoot\dist\VFX_Studio_AI_Blender_Addon.zip;dist")
        foreach ($file in @('install_runtime.ps1', 'download_models.ps1', 'requirements-inference.txt',
            'install_h3_runtime.ps1', 'download_h3_models.ps1', 'requirements-h3.txt')) {
            $layout += @('--add-data', "$PSScriptRoot\${file};.")
        }
    }
    & $Python -m PyInstaller --noconfirm --clean @layout --windowed `
        --icon "$PSScriptRoot\web\assets\vfx-studio-ai.ico" `
        --version-file "$PSScriptRoot\app_version.txt" `
        --distpath "$PSScriptRoot\dist" --workpath "$PSScriptRoot\build\work" --specpath "$PSScriptRoot\build" `
        --paths "$PSScriptRoot\src" --add-data "$PSScriptRoot\web;web" --add-data "$PSScriptRoot\src;src" `
        --collect-all webview --collect-all pythonnet --collect-all clr_loader --collect-all imageio_ffmpeg `
        --hidden-import uvicorn.logging --hidden-import uvicorn.loops.auto --hidden-import uvicorn.protocols.http.auto `
        --hidden-import uvicorn.protocols.websockets.auto --hidden-import uvicorn.lifespan.on `
        --exclude-module torch --exclude-module diffusers --exclude-module transformers `
        --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide6 --exclude-module PySide2 `
        "$PSScriptRoot\studio_app.py"
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }
    if ($SingleFile) { return }
    $destination = Join-Path $PSScriptRoot 'dist\VFX Studio'
    New-Item -ItemType Directory -Force -Path (Join-Path $destination 'config') | Out-Null
    Copy-Item -LiteralPath "$PSScriptRoot\config\desktop.json" -Destination (Join-Path $destination 'config\desktop.json')
    Copy-Item -LiteralPath "$PSScriptRoot\docs\windows-readme.md" -Destination (Join-Path $destination 'README.md')
    Copy-Item -LiteralPath "$PSScriptRoot\docs" -Destination (Join-Path $destination 'docs') -Recurse -Force
    Copy-Item -LiteralPath "$PSScriptRoot\dist\VFX_Studio_AI_Blender_Addon.zip" -Destination (Join-Path $destination 'VFX_Studio_AI_Blender_Addon.zip')
    foreach ($file in @('install_runtime.ps1','download_models.ps1','requirements-inference.txt',
        'install_h3_runtime.ps1','download_h3_models.ps1','requirements-h3.txt')) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination (Join-Path $destination $file)
    }
} finally { Pop-Location }
