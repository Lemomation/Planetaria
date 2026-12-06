[Setup]
AppId={{8D6E4A29-9F42-4B7E-A71C-3E5B9A1D4E02}
AppName=Planetaria
AppVersion=0.12.0
AppPublisher=Lemomation
AppPublisherURL=https://github.com/Lemomation/Planetaria
DefaultDirName={autopf}\Planetaria
DefaultGroupName=Planetaria
SetupIconFile=..\assets\planetaria.ico
UninstallDisplayIcon={app}\Planetaria.exe
PrivilegesRequired=lowest
CloseApplications=yes
RestartApplications=yes
OutputDir=..\dist
OutputBaseFilename=Planetaria-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\Planetaria.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Planetaria"; Filename: "{app}\Planetaria.exe"
Name: "{autodesktop}\Planetaria"; Filename: "{app}\Planetaria.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Planetaria.exe"; Description: "{cm:LaunchProgram,Planetaria}"; Flags: nowait postinstall skipifsilent
