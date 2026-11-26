[Setup]
AppId={{786F0AE6-EAE3-44F5-90D3-B98D89A7A84E}
AppName=LMem
AppVersion={#AppVersion}
AppPublisher=LMem
DefaultDirName={localappdata}\Programs\LMem
DefaultGroupName=LMem
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\LMem.exe
SetupIconFile={#AppIcon}
OutputBaseFilename={#OutputName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
#ifdef WebRuntimeDir
UsePreviousSetupType=no
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
#ifdef ChineseMessages
Name: "simplifiedchinese"; MessagesFile: "{#ChineseMessages}"
#endif

[CustomMessages]
english.EnvironmentHeading=Dependencies and connectivity
english.EnvironmentSubtitle=Review what Setup includes and when an internet connection is needed.
english.CoreEnvironment=LMem bundles Python, MCP and the libraries for desktop, command line and REST. Setup and the offline memory trial need no internet connection.
english.WebViewAvailable=Microsoft Edge WebView2 is present for the native desktop window.
english.WebViewUnavailable=The native desktop window uses Microsoft Edge WebView2. Without it, LMem can open in the system browser. Setup does not download WebView2.
english.ModelEnvironment=Cloud models need a configured account and network access. Local model services and weights are set up separately.
english.CoreType=Core only
english.OptionalType=Core and optional browser UI
english.CustomType=Custom selection
english.CoreComponent=LMem core (desktop, CLI, MCP and REST)
english.WebComponent=Optional Gradio browser UI and separate Python environment (offline install)
english.WebEnvironment=You can select the optional Gradio browser UI. It includes its own Python and dependencies, needs no download and uses the same memory store. Leaving it unchecked keeps any existing Web UI installation.
#ifdef ChineseMessages
simplifiedchinese.EnvironmentHeading=所需环境与联网范围
simplifiedchinese.EnvironmentSubtitle=查看本安装包包含的依赖，以及需要联网的情况。
simplifiedchinese.CoreEnvironment=核心已内置 Python、MCP 和桌面、命令行、REST 接口的运行依赖。安装与离线记忆试用都无需联网。
simplifiedchinese.WebViewAvailable=已检测到 Microsoft Edge WebView2，可用于原生桌面窗口。
simplifiedchinese.WebViewUnavailable=原生桌面窗口使用 Microsoft Edge WebView2。缺少时可使用系统浏览器，安装向导不会下载 WebView2。
simplifiedchinese.ModelEnvironment=云模型需另行配置账号并联网。本地模型服务和模型文件也需另行准备。
simplifiedchinese.CoreType=仅安装核心
simplifiedchinese.OptionalType=安装核心和可选网页界面
simplifiedchinese.CustomType=自定义选择
simplifiedchinese.CoreComponent=LMem 核心（桌面、命令行、MCP 和 REST）
simplifiedchinese.WebComponent=可选 Gradio 网页界面及独立 Python 环境（离线安装）
simplifiedchinese.WebEnvironment=可勾选 Gradio 网页界面。它包含独立的 Python 和依赖，安装无需下载，与核心共用记忆库。不勾选时会保留已安装的网页环境。
#endif

#ifdef WebRuntimeDir
[Types]
Name: "core"; Description: "{cm:CoreType}"
Name: "coreandweb"; Description: "{cm:OptionalType}"
Name: "custom"; Description: "{cm:CustomType}"; Flags: iscustom

[Components]
Name: "core"; Description: "{cm:CoreComponent}"; Types: core coreandweb custom; Flags: fixed
Name: "webui"; Description: "{cm:WebComponent}"; Types: coreandweb; Flags: disablenouninstallwarning
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
#ifdef WebRuntimeDir
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Components: core
Source: "{#WebRuntimeDir}\*"; DestDir: "{app}\web-runtime"; Flags: ignoreversion recursesubdirs createallsubdirs; Components: webui
Source: "{#WebLauncher}"; DestDir: "{app}"; Flags: ignoreversion; Components: webui
#else
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
#endif

[Icons]
Name: "{group}\LMem"; Filename: "{app}\LMem.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\LMem"; Filename: "{app}\LMem.exe"; WorkingDir: "{app}"; Tasks: desktopicon
#ifdef WebRuntimeDir
Name: "{group}\LMem Web UI"; Filename: "{app}\lmem-web.cmd"; WorkingDir: "{app}"; Components: webui
#endif

[Run]
Filename: "{app}\LMem.exe"; Description: "{cm:LaunchProgram,LMem}"; Flags: nowait postinstall skipifsilent

[Code]
function WebView2Present: Boolean;
var
  Version: String;
  Client: String;
begin
  Client := 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  Result := RegQueryStringValue(HKLM32, Client, 'pv', Version) and
            (Version <> '') and (Version <> '0.0.0.0');
  if not Result then
    Result := RegQueryStringValue(HKCU, Client, 'pv', Version) and
              (Version <> '') and (Version <> '0.0.0.0');
end;

procedure InitializeWizard;
var
  Body: String;
begin
  Body := ExpandConstant('{cm:CoreEnvironment}') + #13#10#13#10;
  if WebView2Present then
    Body := Body + ExpandConstant('{cm:WebViewAvailable}')
  else
    Body := Body + ExpandConstant('{cm:WebViewUnavailable}');
#ifdef WebRuntimeDir
  Body := Body + #13#10#13#10 + ExpandConstant('{cm:WebEnvironment}');
#endif
  Body := Body + #13#10#13#10 + ExpandConstant('{cm:ModelEnvironment}');
  CreateOutputMsgPage(wpWelcome, ExpandConstant('{cm:EnvironmentHeading}'),
                      ExpandConstant('{cm:EnvironmentSubtitle}'), Body);
end;
