; =============================================================================
; MIDI AI Studio 标准 Windows 图形向导安装包（Inno Setup 6）
;
; 用法（推荐经构建脚本调用）：
;   pwsh -File build\build_installer.ps1
;
; 手动编译：
;   ISCC.exe build\installer.iss
;
; 注意：本文件含中文字面量，必须以 UTF-8 with BOM 保存后编译；
;       build_installer.ps1 会在调用 ISCC 前自动补齐 BOM。
;
; 安装流程：双击 -> 许可 -> 下一步 -> 选择目录 -> 自动检测显卡并预选档位
;           -> 安装 -> 自动执行 bootstrap\setup.ps1 拉取匹配依赖
;           -> 勾选“立即运行 MIDI AI Studio” -> 完成。
; =============================================================================

#define MyAppName "omip"
#define MyAppVersion "1.0.1"
#define MyAppPublisher "omip"
; ISPP 会把单花括号当作常量引用展开，字面花括号必须双写
#define AppGuid "{{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}}"
; 暂存目录（相对本脚本所在目录，由 build_installer.ps1 生成）
#define StageDir "_installer_stage"

[Setup]
; 固定 AppId：保证同一版本的卸载/升级能正确关联
AppId={#AppGuid}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL=
DefaultDirName={localappdata}\Programs\omip
UsePreviousAppDir=yes
DefaultGroupName={#MyAppName}
UsePreviousGroup=yes
DirExistsWarning=no
DisableDirPage=no
; 不预置程序组页（开始菜单快捷方式在 [Icons] 中显式声明）
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
SetupIconFile=..\src\midi_ai\resources\icons\app_icon.ico
UninstallDisplayIcon={app}\omip.exe
OutputDir=..\dist_installer
OutputBaseFilename=omip_Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; 仅当前用户安装，无需管理员权限，安装路径可由向导自由修改
PrivilegesRequired=lowest
ShowLanguageDialog=no
; 单实例互斥量：必须与 src\midi_ai\single_instance.py 的 APP_MUTEX_NAME 完全一致。
; 安装 / 卸载 / 覆盖安装前据此判定软件是否还在运行：仍在运行则明确弹窗要求先关闭，
; 并由 CloseApplications 负责结束进程——避免 .venv 被 pythonw.exe 占用时
; [UninstallDelete] 的 filesandordirs 静默跳过、卸载却提示「已完成」。
AppMutex=Global\MIDI_AI_Studio_App_Running
CloseApplications=yes
; 关闭范围：持有互斥量的进程及其加载的全部文件（含 .venv）都要释放
CloseApplicationsFilter=all
; 不自动拉起刚被关闭的旧实例：[Run] 的「立即运行」已负责启动新版本
RestartApplications=no

[Languages]
; Inno Setup 官方安装包自带简体中文语言文件
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[CustomMessages]
RunSetupEnv=配置运行环境（按所选显卡档位下载并安装依赖）
RunAppNow=立即运行 omip
GpuPageTitle=硬件与下载源
GpuPageDesc=向导已通过 WMI 读取本机显卡并自动预选 PyTorch 运行档位，您可以手动调整。
GpuInfoCaption=检测到的显示适配器：
MirrorCaption=依赖下载源：
GpuChoiceCaption=PyTorch 运行档位：

[Files]
; Tauri 2 原生宿主程序（WebView2 + Job Object + 三锁保护，替代旧版 launcher.cs）
Source: "{#StageDir}\omip.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\WebView2Loader.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
; 启动脚本与许可合规文件（不附带面向开发者的 README.md）
Source: "{#StageDir}\main.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\THIRD_PARTY_LICENSES.md"; DestDir: "{app}"; Flags: ignoreversion
; 内置独立 uv（用于离线创建 .venv 与增量安装，缺失时由 setup.ps1 回退系统 uv）
Source: "{#StageDir}\bin\uv.exe"; DestDir: "{app}\bin"; Flags: ignoreversion skipifsourcedoesntexist
; 环境自检与安装脚本
Source: "{#StageDir}\bootstrap\*"; DestDir: "{app}\bootstrap"; Flags: recursesubdirs createallsubdirs ignoreversion; Excludes: "*.pyc;*.pyo"
; 程序源码与资源：严格排除旧 PySide6 GUI、__pycache__、模型权重、开发用音色库
Source: "{#StageDir}\src\*"; DestDir: "{app}\src"; Flags: recursesubdirs createallsubdirs ignoreversion; Excludes: "__pycache__;*.pyc;*.pyo;*.pt;*.pth;*.onnx;*.th;*.ckpt;*.safetensors;TimGM6mb.sf2;*.log;*.wav;*.mid;*.midi;*\gui;*\gui\*"

[Icons]
; 桌面图标
Name: "{userdesktop}\omip"; Filename: "{app}\omip.exe"; WorkingDir: "{app}"; Comment: "启动 omip"
; 开始菜单
Name: "{group}\omip"; Filename: "{app}\omip.exe"; WorkingDir: "{app}"; Comment: "启动 omip"
Name: "{group}\切换显卡或修复环境"; Filename: "powershell.exe"; Parameters: "-ExecutionPolicy Bypass -NoProfile -File ""{app}\bootstrap\setup.ps1"" -Reconfigure"; WorkingDir: "{app}"; Comment: "重新选择显卡档位并修复/补装运行环境"
Name: "{group}\卸载 omip"; Filename: "{uninstallexe}"; Comment: "卸载 omip"

[Run]
; 1. 首次全新安装：按向导选择配置全新 .venv 运行环境
Filename: "{cmd}"; Parameters: "/c powershell.exe -NoLogo -ExecutionPolicy Bypass -NoProfile -File ""{app}\bootstrap\setup.ps1"" -GpuProfile {code:GetGpuProfile} -Mirror {code:GetMirror} -InstallOnly"; Description: "{cm:RunSetupEnv}"; StatusMsg: "{cm:RunSetupEnv}"; Flags: waituntilterminated skipifsilent; Check: IsFreshInstall
; 2. 无损覆盖安装 / 静默更新（/UPDATE=1）：保留已有 .venv 与 PyTorch，先跑 check_env.py --quiet，仅缺新增包时增量补装；若断网失败下次启动 omip.exe 自动续跑
Filename: "{cmd}"; Parameters: "/c """"{app}\.venv\Scripts\python.exe"""" """"{app}\bootstrap\check_env.py"""" --quiet || powershell.exe -NoLogo -ExecutionPolicy Bypass -NoProfile -File """"{app}\bootstrap\setup.ps1"""" -IncrementalUpdate -InstallOnly"; StatusMsg: "正在检查并增量同步新增依赖..."; Flags: waituntilterminated runhidden; Check: IsUpgradeInstall
; 3. 常规图形安装完成后默认勾选“立即运行”
Filename: "{app}\omip.exe"; Description: "{cm:RunAppNow}"; Flags: postinstall nowait skipifsilent
; 4. 软件内一键静默更新（/SILENT /UPDATE=1）收尾自动重拉新版 omip.exe（沙盒验收可通过 /SKIPRELAUNCH=1 跳过拉窗）
Filename: "{app}\omip.exe"; Description: "{cm:RunAppNow}"; Flags: nowait; Check: ShouldAutoRelaunchAfterSilentUpdate

[UninstallDelete]
; 卸载时一并清理随包生成的运行环境与运行数据。全部使用 {app} 相对路径，因此无论安装到哪个目录都能完整删空
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.uv_python"
Type: filesandordirs; Name: "{app}\.uv_cache"
Type: filesandordirs; Name: "{app}\.cache"
Type: filesandordirs; Name: "{app}\.user_data"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\bootstrap"
Type: filesandordirs; Name: "{app}\src"
; 任务队列与可再生的中间音频缓存（分离分轨、试听渲染 WAV）随卸载一并清理；
; output 目录本身仅在为空时删除，若用户导出的 MIDI 作品仍在其中则保留，避免误删。
Type: filesandordirs; Name: "{app}\tasks"
Type: filesandordirs; Name: "{app}\output\stems"
Type: files; Name: "{app}\output\*_preview*.wav"
Type: dirifempty; Name: "{app}\output"
; 上述目录清空后再删空壳目录本身；目录非空则保留，避免误删用户放进来的文件
Type: dirifempty; Name: "{app}"
; 清理 setup.ps1 探针在系统临时目录留下的目录
Type: filesandordirs; Name: "{%TEMP|{localappdata}\Temp}\MIDI AI Studio"
; 说明：本安装包通过 {app}\.venv\Scripts\pythonw.exe 运行（非 PyInstaller frozen），
; 缓存、日志、已下载的模型权重（.cache\models）及用户设置（.user_data）均位于 {app} 内，
; 卸载时一并彻底清空，不留残留；用户导出的 MIDI 作品若仍在 {app}\output 中则予以保留。

[Code]
var
  GpuPage: TWizardPage;
  GpuInfoLabel: TNewStaticText;
  GpuSubLabel: TNewStaticText;
  GpuPanel: TPanel;
  MirrorPanel: TPanel;
  GpuChoiceLabel: TNewStaticText;
  MirrorLabel: TNewStaticText;
  BottomHint: TNewStaticText;
  rCu128: TNewRadioButton;
  rCu124: TNewRadioButton;
  rCpu: TNewRadioButton;
  rCn: TNewRadioButton;
  rOfficial: TNewRadioButton;
  DetectedExisting: Boolean;
  DetectedDir: string;
  DetectedVersion: string;
  IsSameVersionInstall: Boolean;
  DirDetectNotice: TNewStaticText;

function IsUpgradeInstall: Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\.venv\Scripts\python.exe'));
end;

function IsFreshInstall: Boolean;
begin
  Result := not IsUpgradeInstall;
end;

function IsSilentUpdate: Boolean;
begin
  Result := ExpandConstant('{param:UPDATE|0}') = '1';
end;

function ShouldAutoRelaunchAfterSilentUpdate: Boolean;
begin
  Result := IsSilentUpdate and (ExpandConstant('{param:SKIPRELAUNCH|0}') <> '1');
end;

function HasExplicitDirParam: Boolean;
var
  I: Integer;
  Arg: string;
begin
  Result := False;
  for I := 1 to ParamCount do
  begin
    Arg := UpperCase(Trim(ParamStr(I)));
    if Pos('/DIR=', Arg) = 1 then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

function FormatVersionLabel(const Ver: string): string;
var
  V: string;
begin
  V := Trim(Ver);
  if V = '' then
    Result := '旧版本'
  else if (Pos('v', V) = 1) or (Pos('V', V) = 1) then
    Result := V
  else
    Result := 'v' + V;
end;

function IsValidOmipDir(const Dir: string): Boolean;
var
  Base: string;
begin
  Result := False;
  if (Dir = '') or (not DirExists(Dir)) then
    Exit;
  Base := AddBackslash(Dir);
  Result :=
    FileExists(Base + 'omip.exe') or
    FileExists(Base + 'main.py') or
    FileExists(Base + '.venv\Scripts\python.exe') or
    FileExists(Base + 'src\midi_ai\__init__.py');
end;

function ReadVersionFromInitPy(const AppDir: string): string;
var
  InitPath: string;
  Lines: TArrayOfString;
  I: Integer;
  Line: string;
  QPos1, QPos2: Integer;
  QuoteChar: string;
begin
  Result := '';
  InitPath := AddBackslash(AppDir) + 'src\midi_ai\__init__.py';
  if not FileExists(InitPath) then
    Exit;
  if not LoadStringsFromFile(InitPath, Lines) then
    Exit;
  for I := 0 to GetArrayLength(Lines) - 1 do
  begin
    Line := Trim(Lines[I]);
    if Pos('__version__', Line) = 1 then
    begin
      QuoteChar := '"';
      QPos1 := Pos('"', Line);
      if QPos1 = 0 then
      begin
        QuoteChar := '''';
        QPos1 := Pos('''', Line);
      end;
      if QPos1 > 0 then
      begin
        Delete(Line, 1, QPos1);
        QPos2 := Pos(QuoteChar, Line);
        if QPos2 > 1 then
        begin
          Result := Trim(Copy(Line, 1, QPos2 - 1));
          Exit;
        end;
      end;
    end;
  end;
end;

function TryReadInstallFromReg(const RootKey: Integer; const SubKey: string; var OutDir: string; var OutVersion: string): Boolean;
var
  RawDir: string;
  CandidateDir: string;
  RegVer: string;
begin
  Result := False;
  RawDir := '';
  if not RegQueryStringValue(RootKey, SubKey, 'Inno Setup: App Path', RawDir) then
    RawDir := '';
  if Trim(RawDir) = '' then
  begin
    if not RegQueryStringValue(RootKey, SubKey, 'InstallLocation', RawDir) then
      RawDir := '';
  end;
  CandidateDir := RemoveBackslashUnlessRoot(Trim(RawDir));
  if not IsValidOmipDir(CandidateDir) then
    Exit;

  RegVer := '';
  if not RegQueryStringValue(RootKey, SubKey, 'DisplayVersion', RegVer) then
    RegVer := '';
  RegVer := Trim(RegVer);
  if RegVer = '' then
    RegVer := ReadVersionFromInitPy(CandidateDir);

  OutDir := CandidateDir;
  OutVersion := RegVer;
  Result := True;
end;

function DetectExistingInstall(var OutDir: string; var OutVersion: string): Boolean;
begin
  OutDir := '';
  OutVersion := '';
  Result :=
    TryReadInstallFromReg(HKEY_CURRENT_USER, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}}_is1', OutDir, OutVersion) or
    TryReadInstallFromReg(HKEY_CURRENT_USER, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}_is1', OutDir, OutVersion) or
    TryReadInstallFromReg(HKEY_LOCAL_MACHINE, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}}_is1', OutDir, OutVersion) or
    TryReadInstallFromReg(HKEY_LOCAL_MACHINE, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}_is1', OutDir, OutVersion);
end;

function IsWebView2Installed: Boolean;
var
  Ver: string;
begin
  Ver := '';
  Result :=
    (RegQueryStringValue(HKEY_LOCAL_MACHINE, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and (Ver <> '') and (Ver <> '0.0.0.0')) or
    (RegQueryStringValue(HKEY_LOCAL_MACHINE, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and (Ver <> '') and (Ver <> '0.0.0.0')) or
    (RegQueryStringValue(HKEY_CURRENT_USER, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and (Ver <> '') and (Ver <> '0.0.0.0'));
end;

function InitializeSetup: Boolean;
begin
  Result := True;
  DetectedExisting := False;
  DetectedDir := '';
  DetectedVersion := '';
  IsSameVersionInstall := False;

  DetectedExisting := DetectExistingInstall(DetectedDir, DetectedVersion);
  IsSameVersionInstall := DetectedExisting and (DetectedVersion <> '') and (CompareText(Trim(DetectedVersion), '{#MyAppVersion}') = 0);

  if IsSameVersionInstall and (not WizardSilent) and (not IsSilentUpdate) and (not HasExplicitDirParam) then
  begin
    if MsgBox('已检测到本机已安装相同版本 omip ' + FormatVersionLabel(DetectedVersion) + '（位于：' + DetectedDir + '）。'#13#10#13#10'是否重新安装？'#13#10'（重新安装仅覆盖程序文件，不会清除您的用户数据、设置、已下载模型与 CUDA 运行环境）', mbConfirmation, MB_YESNO) = IDNO then
    begin
      Result := False;
      Exit;
    end;
  end;

  if (not IsWebView2Installed) and (not WizardSilent) then
  begin
    if MsgBox('未检测到 Microsoft Edge WebView2 运行时（Win10 老版本需补装后才能显示 Tauri 界面）。'#13#10#13#10'是否仍继续安装？（omip 启动时也将再次尝试引导补装）', mbConfirmation, MB_YESNO) = IDNO then
      Result := False;
  end;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
  if Assigned(GpuPage) and (PageID = GpuPage.ID) and IsUpgradeInstall then
    Result := True;
end;

// --- WMI 读取本机显卡名称 -------------------------------------------------
function GetVideoControllerNames: string;
var
  Locator: Variant;
  Services: Variant;
  ResultSet: Variant;
  Item: Variant;
  I: Integer;
begin
  Result := '';
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Services := Locator.ConnectServer('.', 'root\cimv2');
    ResultSet := Services.ExecQuery('SELECT Name FROM Win32_VideoController');
    for I := 0 to ResultSet.Count - 1 do
    begin
      Item := ResultSet.ItemIndex(I);
      if not (VarIsNull(Item.Name) or VarIsEmpty(Item.Name)) then
      begin
        if Result <> '' then
          Result := Result + ' / ';
        // Pascal Script 无 VarToStr：Variant 字符串直接拼接即可（已判空）。
        Result := Result + Item.Name;
      end;
    end;
  except
    Result := '';
  end;
end;

// --- 依据显卡名称判定档位 -------------------------------------------------
// RTX 50 系 -> cu128；其他 NVIDIA（GTX 10/16、RTX 20~40、Quadro/TITAN）-> cu124；
// AMD / Intel / 未识别 -> cpu。
function DetectProfile(const Names: string): string;
var
  U: string;
begin
  Result := 'cpu';
  U := UpperCase(Names);
  if (Pos('RTX 50', U) > 0) or (Pos('GEFORCE RTX 50', U) > 0) then
    Result := 'cu128'
  else if (Pos('NVIDIA', U) > 0) or (Pos('GEFORCE', U) > 0)
       or (Pos('QUADRO', U) > 0) or (Pos('TITAN', U) > 0)
       or (Pos('GTX', U) > 0) or (Pos('RTX', U) > 0) then
    Result := 'cu124';
end;

function GetGpuProfile(const Param: string): string;
begin
  if rCu128.Checked then
    Result := 'cu128'
  else if rCu124.Checked then
    Result := 'cu124'
  else
    Result := 'cpu';
end;

function GetMirror(const Param: string): string;
begin
  if rOfficial.Checked then
    Result := 'official'
  else
    Result := 'cn';
end;

// --- 自定义向导页 ---------------------------------------------------------
// 关键：两组单选必须放进各自独立的容器（TPanel）。Inno 的 TNewRadioButton
// 只在同一个父容器内互斥——原先 5 个单选全部直接挂在 GpuPage.Surface 上，
// 于是勾选「国内镜像」会把预选的 CUDA 档位顶掉。容器隔离后两组互不干扰，
// 进入页面时「CUDA 12.8」与「国内加速镜像」可以同时处于选中状态。
procedure InitializeWizard();
var
  Names: string;
  Profile: string;
  Info: string;
  DetectMsg: string;
  NoticeTop: Integer;
  NoticeHeight: Integer;
  W: Integer;
  RadioH: Integer;
  LabelH: Integer;
begin
  if not HasExplicitDirParam then
  begin
    if DetectedExisting then
    begin
      WizardForm.DirEdit.Text := DetectedDir;
      if IsSameVersionInstall then
        DetectMsg := '已检测到同版本 omip ' + FormatVersionLabel(DetectedVersion) + ' 位于：' + DetectedDir + #13#10'已自动将安装路径修改为该位置（重新安装不会清除您的用户数据、已下载模型与 CUDA 环境）。'
      else
        DetectMsg := '已检测到 omip ' + FormatVersionLabel(DetectedVersion) + ' 位于：' + DetectedDir + #13#10'已自动将安装路径修改为该位置（覆盖安装不会清除您的用户数据、已下载模型与 CUDA 环境）。';

      WizardForm.WelcomeLabel2.Caption := WizardForm.WelcomeLabel2.Caption + #13#10#13#10 + DetectMsg;

      NoticeTop := WizardForm.DirEdit.Top + WizardForm.DirEdit.Height + ScaleY(12);
      NoticeHeight := WizardForm.DiskSpaceLabel.Top - NoticeTop - ScaleY(8);
      if NoticeHeight < ScaleY(44) then
        NoticeHeight := ScaleY(44);

      DirDetectNotice := TNewStaticText.Create(WizardForm);
      DirDetectNotice.Parent := WizardForm.DirEdit.Parent;
      DirDetectNotice.Left := WizardForm.DirEdit.Left;
      DirDetectNotice.Top := NoticeTop;
      DirDetectNotice.Width := WizardForm.SelectDirPage.Width - WizardForm.DirEdit.Left - ScaleX(12);
      DirDetectNotice.Height := NoticeHeight;
      DirDetectNotice.WordWrap := True;
      DirDetectNotice.Font.Style := [fsBold];
      DirDetectNotice.Font.Color := $00B85C00;
      DirDetectNotice.Caption := DetectMsg;
    end
    else
    begin
      WizardForm.DirEdit.Text := ExpandConstant('{localappdata}\Programs\omip');
    end;
  end;

  Names := GetVideoControllerNames();
  Profile := DetectProfile(Names);

  GpuPage := CreateCustomPage(wpSelectDir, ExpandConstant('{cm:GpuPageTitle}'), ExpandConstant('{cm:GpuPageDesc}'));
  W := GpuPage.Surface.Width;
  // 高 DPI 下按缩放后的像素给足控件高度，避免顶部重叠与底部文字被裁切
  RadioH := ScaleY(24);
  LabelH := ScaleY(20);

  if Names <> '' then
    Info := '检测到的显示适配器：' + Names + '。'
  else
    Info := '未能通过 WMI 读取显卡信息，已默认推荐纯 CPU 版本，您也可以手动切换。';

  GpuInfoLabel := TNewStaticText.Create(GpuPage);
  GpuInfoLabel.Parent := GpuPage.Surface;
  GpuInfoLabel.Left := ScaleX(12);
  GpuInfoLabel.Top := ScaleY(10);
  GpuInfoLabel.Width := W - ScaleX(24);
  GpuInfoLabel.Height := ScaleY(30);
  GpuInfoLabel.Caption := Info;
  GpuInfoLabel.WordWrap := True;

  GpuSubLabel := TNewStaticText.Create(GpuPage);
  GpuSubLabel.Parent := GpuPage.Surface;
  GpuSubLabel.Left := ScaleX(12);
  GpuSubLabel.Top := ScaleY(44);
  GpuSubLabel.Width := W - ScaleX(24);
  GpuSubLabel.Height := ScaleY(24);
  GpuSubLabel.WordWrap := True;
  if Profile = 'cu128' then
    GpuSubLabel.Caption := '检测到 NVIDIA RTX 50 系列显卡，已预选 cu128（CUDA 12.8）。'
  else if Profile = 'cu124' then
    GpuSubLabel.Caption := '检测到 NVIDIA GTX 10/16 或 RTX 20~40 系显卡，已预选 cu124（CUDA 12.4，兼容 sm_61）。'
  else
    GpuSubLabel.Caption := '未识别到受支持的 NVIDIA 独显，已预选纯 CPU 版本；若装有 NVIDIA 独显可手动切换。';

  // ---- 容器 1：PyTorch 运行档位（3 个单选，组内互斥） ----
  GpuPanel := TPanel.Create(GpuPage);
  GpuPanel.Parent := GpuPage.Surface;
  GpuPanel.Left := ScaleX(12);
  GpuPanel.Top := ScaleY(72);
  GpuPanel.Width := W - ScaleX(24);
  GpuPanel.Height := ScaleY(122);
  GpuPanel.BevelOuter := bvNone;
  GpuPanel.Caption := '';

  GpuChoiceLabel := TNewStaticText.Create(GpuPage);
  GpuChoiceLabel.Parent := GpuPanel;
  GpuChoiceLabel.Left := ScaleX(10);
  GpuChoiceLabel.Top := ScaleY(8);
  GpuChoiceLabel.Width := GpuPanel.Width - ScaleX(20);
  GpuChoiceLabel.Height := LabelH;
  GpuChoiceLabel.Caption := ExpandConstant('{cm:GpuChoiceCaption}');
  GpuChoiceLabel.Font.Style := [fsBold];

  rCu128 := TNewRadioButton.Create(GpuPage);
  rCu128.Parent := GpuPanel;
  rCu128.Left := ScaleX(22);
  rCu128.Top := ScaleY(32);
  rCu128.Width := GpuPanel.Width - ScaleX(44);
  rCu128.Height := RadioH;
  rCu128.Caption := 'CUDA 12.8（GeForce RTX 50 系，Blackwell 及更新架构）';
  rCu128.Checked := Profile = 'cu128';

  rCu124 := TNewRadioButton.Create(GpuPage);
  rCu124.Parent := GpuPanel;
  rCu124.Left := ScaleX(22);
  rCu124.Top := ScaleY(58);
  rCu124.Width := GpuPanel.Width - ScaleX(44);
  rCu124.Height := RadioH;
  rCu124.Caption := 'CUDA 12.4（GeForce GTX 10/16、RTX 20~40 系及 Quadro/TITAN，兼容 Pascal）';
  rCu124.Checked := Profile = 'cu124';

  rCpu := TNewRadioButton.Create(GpuPage);
  rCpu.Parent := GpuPanel;
  rCpu.Left := ScaleX(22);
  rCpu.Top := ScaleY(84);
  rCpu.Width := GpuPanel.Width - ScaleX(44);
  rCpu.Height := RadioH;
  rCpu.Caption := '纯 CPU（AMD / Intel 核显 / 无独显，兼容性最好）';
  rCpu.Checked := Profile = 'cpu';

  // ---- 容器 2：依赖下载源（2 个单选，组内互斥，与容器 1 完全隔离） ----
  MirrorPanel := TPanel.Create(GpuPage);
  MirrorPanel.Parent := GpuPage.Surface;
  MirrorPanel.Left := ScaleX(12);
  MirrorPanel.Top := ScaleY(202);
  MirrorPanel.Width := W - ScaleX(24);
  MirrorPanel.Height := ScaleY(92);
  MirrorPanel.BevelOuter := bvNone;
  MirrorPanel.Caption := '';

  MirrorLabel := TNewStaticText.Create(GpuPage);
  MirrorLabel.Parent := MirrorPanel;
  MirrorLabel.Left := ScaleX(10);
  MirrorLabel.Top := ScaleY(8);
  MirrorLabel.Width := MirrorPanel.Width - ScaleX(20);
  MirrorLabel.Height := LabelH;
  MirrorLabel.Caption := ExpandConstant('{cm:MirrorCaption}');
  MirrorLabel.Font.Style := [fsBold];

  rCn := TNewRadioButton.Create(GpuPage);
  rCn.Parent := MirrorPanel;
  rCn.Left := ScaleX(22);
  rCn.Top := ScaleY(32);
  rCn.Width := MirrorPanel.Width - ScaleX(44);
  rCn.Height := RadioH;
  rCn.Caption := '国内加速镜像（推荐，阿里云/清华多源容灾 + 南京大学 PyTorch Wheels）';
  rCn.Checked := True;

  rOfficial := TNewRadioButton.Create(GpuPage);
  rOfficial.Parent := MirrorPanel;
  rOfficial.Left := ScaleX(22);
  rOfficial.Top := ScaleY(58);
  rOfficial.Width := MirrorPanel.Width - ScaleX(44);
  rOfficial.Height := RadioH;
  rOfficial.Caption := '官方源（pypi.org / download.pytorch.org）';

  // 底部提示：收尾阶段会弹出可见控制台窗口，避免用户误以为卡死
  BottomHint := TNewStaticText.Create(GpuPage);
  BottomHint.Parent := GpuPage.Surface;
  BottomHint.Left := ScaleX(12);
  BottomHint.Top := ScaleY(300);
  BottomHint.Width := W - ScaleX(24);
  BottomHint.Height := ScaleY(20);
  BottomHint.WordWrap := True;
  BottomHint.Caption := '安装收尾时会弹出可见的控制台窗口，按上方选择自动下载并安装匹配的运行环境，请勿关闭该窗口。';
end;
