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
#define MyAppVersion "0.1.0"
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
DefaultGroupName={#MyAppName}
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
; 轻量启动器（负责启动前依赖自检，无黑框）
Source: "{#StageDir}\omip.exe"; DestDir: "{app}"; Flags: ignoreversion
; 启动脚本与许可合规文件（不附带面向开发者的 README.md）
Source: "{#StageDir}\main.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\THIRD_PARTY_LICENSES.md"; DestDir: "{app}"; Flags: ignoreversion
; 内置独立 uv（用于离线创建 .venv 与增量安装）
Source: "{#StageDir}\bin\uv.exe"; DestDir: "{app}\bin"; Flags: ignoreversion
; 环境自检与安装脚本（launcher.cs 已编译为根目录 omip.exe，不随包分发）
Source: "{#StageDir}\bootstrap\*"; DestDir: "{app}\bootstrap"; Flags: recursesubdirs createallsubdirs ignoreversion; Excludes: "*.pyc;*.pyo"
; 程序源码与资源：严格排除 __pycache__、模型权重、开发用音色库
Source: "{#StageDir}\src\*"; DestDir: "{app}\src"; Flags: recursesubdirs createallsubdirs ignoreversion; Excludes: "__pycache__;*.pyc;*.pyo;*.pt;*.pth;*.onnx;*.th;*.ckpt;*.safetensors;TimGM6mb.sf2;*.log;*.wav;*.mid;*.midi"

[Icons]
; 桌面图标
Name: "{userdesktop}\omip"; Filename: "{app}\omip.exe"; WorkingDir: "{app}"; Comment: "启动 omip"
; 开始菜单
Name: "{group}\omip"; Filename: "{app}\omip.exe"; WorkingDir: "{app}"; Comment: "启动 omip"
Name: "{group}\切换显卡或修复环境"; Filename: "powershell.exe"; Parameters: "-ExecutionPolicy Bypass -NoProfile -File ""{app}\bootstrap\setup.ps1"" -Reconfigure"; WorkingDir: "{app}"; Comment: "重新选择显卡档位并修复/补装运行环境"
Name: "{group}\卸载 omip"; Filename: "{uninstallexe}"; Comment: "卸载 omip"

[Run]
; 安装收尾：按向导选择自动配置运行环境（增量安装缺失依赖）。
; 经 cmd.exe /c 启动可确保弹出可见控制台窗口，用户能实时看到下载/安装进度；
; 不加 runhidden（Inno 默认即显示），并用 waituntilterminated 等脚本结束。
Filename: "{cmd}"; Parameters: "/c powershell.exe -NoLogo -ExecutionPolicy Bypass -NoProfile -File ""{app}\bootstrap\setup.ps1"" -GpuProfile {code:GetGpuProfile} -Mirror {code:GetMirror} -InstallOnly"; Description: "{cm:RunSetupEnv}"; StatusMsg: "{cm:RunSetupEnv}"; Flags: waituntilterminated skipifsilent
; 完成后默认勾选“立即运行”
Filename: "{app}\omip.exe"; Description: "{cm:RunAppNow}"; Flags: postinstall nowait skipifsilent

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
  W: Integer;
  RadioH: Integer;
  LabelH: Integer;
begin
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
  rCn.Caption := '国内加速镜像（推荐，清华 PyPI + 南京大学 PyTorch Wheels）';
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
