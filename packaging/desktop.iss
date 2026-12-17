[Setup]
AppId=VFXStudioDesktop
AppName=VFX Studio
AppVersion=0.10.0
DefaultDirName={localappdata}\Programs\VFX Studio
DefaultGroupName=VFX Studio
PrivilegesRequired=lowest
OutputDir=..\dist\desktop-release-0.10
OutputBaseFilename=VFX-Studio-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\VFX Studio.exe
[Files]
Source: "..\dist\VFX Studio.exe"; DestDir: "{app}"; Flags: ignoreversion
[Icons]
Name: "{group}\VFX Studio"; Filename: "{app}\VFX Studio.exe"
Name: "{autodesktop}\VFX Studio"; Filename: "{app}\VFX Studio.exe"
[Run]
Filename: "{app}\VFX Studio.exe"; Description: "Launch VFX Studio"; Flags: nowait postinstall skipifsilent
