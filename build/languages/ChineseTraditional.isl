; *** Inno Setup 6 Chinese Traditional messages for omip ***

[LangOptions]
LanguageName=繁體中文
LanguageID=$0404
LanguageCodePage=950

[Messages]

; *** Application titles
SetupAppTitle=安裝
SetupWindowTitle=安裝 - %1
UninstallAppTitle=解除安裝
UninstallAppFullTitle=%1 解除安裝

; *** Misc. common
InformationTitle=資訊
ConfirmTitle=確認
ErrorTitle=錯誤

; *** SetupLdr messages
SetupLdrStartupMessage=現在將安裝 %1。您要繼續嗎？
LdrCannotCreateTemp=無法建立暫存檔案，安裝程式已中止
LdrCannotExecTemp=無法執行暫存資料夾中的檔案，安裝程式已中止
HelpTextNote=

; *** Startup error messages
LastErrorMessage=%1。%n%n錯誤 %2: %3
SetupFileMissing=安裝資料夾中缺少檔案 %1。請修正這個問題或取得新的安裝程式副本。
SetupFileCorrupt=安裝檔案已損毀，請取得新的安裝程式副本。
SetupFileCorruptOrWrongVer=安裝檔案已損毀，或與此安裝程式版本不相容。請修正問題或取得新的副本。
InvalidParameter=無效的命令列參數：%n%n%1
SetupAlreadyRunning=安裝程式已在執行中。
WindowsVersionNotSupported=此程式不支援目前電腦執行的 Windows 版本。
WindowsServicePackRequired=此程式需要 %1 Service Pack %2 或更新版本。
NotOnThisPlatform=此程式無法在 %1 上執行。
OnlyOnThisPlatform=此程式只能在 %1 上執行。
OnlyOnTheseArchitectures=此程式僅能安裝在下列處理器架構的 Windows 版本上：%n%n%1
WinVersionTooLowError=此程式需要 %1 版本 %2 或更新版本。
WinVersionTooHighError=此程式無法安裝於 %1 版本 %2 或更新版本。
AdminPrivilegesRequired=安裝此程式時您必須以系統管理員身分登入。
PowerUserPrivilegesRequired=安裝此程式時您必須以系統管理員或 Power Users 群組身分登入。
SetupAppRunningError=安裝程式偵測到 %1 目前正在執行中。%n%n請先關閉正在執行的程式，然後按「確定」繼續，或按「取消」離開。
UninstallAppRunningError=解除安裝程式偵測到 %1 目前正在執行中。%n%n請先關閉正在執行的程式，然後按「確定」繼續，或按「取消」離開。

; *** Startup questions
PrivilegesRequiredOverrideTitle=選擇安裝模式
PrivilegesRequiredOverrideInstruction=選擇安裝模式
PrivilegesRequiredOverrideText1=%1 可以為所有使用者安裝（需要系統管理員權限），或僅為您安裝。
PrivilegesRequiredOverrideText2=%1 可以僅為您安裝，或為所有使用者安裝（需要系統管理員權限）。
PrivilegesRequiredOverrideAllUsers=為所有使用者安裝(&A)
PrivilegesRequiredOverrideAllUsersRecommended=為所有使用者安裝(&A)（建議）
PrivilegesRequiredOverrideCurrentUser=僅為目前使用者安裝(&M)
PrivilegesRequiredOverrideCurrentUserRecommended=僅為目前使用者安裝(&M)（建議）

; *** Misc. errors
ErrorCreatingDir=安裝程式無法建立資料夾「%1」
ErrorTooManyFilesInDir=無法在資料夾「%1」中建立檔案，因為裡面包含過多檔案。

; *** Setup common messages
ExitSetupTitle=離開安裝程式
ExitSetupMessage=安裝尚未完成。若現在離開，將不會安裝該程式。%n%n您稍後可再次執行安裝程式以完成安裝。%n%n確定要現在離開嗎？
AboutSetupMenuItem=關於安裝程式(&A)...
AboutSetupTitle=關於安裝程式
AboutSetupMessage=%1 版本 %2%n%3%n%n%1 首頁：%n%4
AboutSetupNote=
TranslatorNote=繁體中文語言檔案由 omip 專案維護

; *** Buttons
ButtonBack=< 上一步(&B)
ButtonNext=下一步(&N) >
ButtonInstall=安裝(&I)
ButtonOK=確定
ButtonCancel=取消
ButtonYes=是(&Y)
ButtonYesToAll=全部皆是(&A)
ButtonNo=否(&N)
ButtonNoToAll=全部皆否(&O)
ButtonFinish=完成(&F)
ButtonBrowse=瀏覽(&B)...
ButtonWizardBrowse=瀏覽(&R)...
ButtonNewFolder=新增資料夾(&M)

; *** "Select Language" dialog messages
SelectLanguageTitle=選擇安裝語言
SelectLanguageLabel=請選擇安裝時使用的語言。

; *** Common wizard text
ClickNext=按「下一步」繼續，或按「取消」離開安裝程式。
BeveledLabel=
BrowseDialogTitle=瀏覽資料夾
BrowseDialogLabel=在下方清單中選擇一個資料夾，然後按「確定」。
NewFolderName=新增資料夾

; *** "Welcome" wizard page
WelcomeLabel1=歡迎使用 [name] 安裝精靈
WelcomeLabel2=即將在您的電腦上安裝 [name/ver]。%n%n建議您在繼續安裝前關閉所有其他應用程式。

; *** "Password" wizard page
WizardPassword=密碼
PasswordLabel1=此安裝程式需要密碼驗證。
PasswordLabel3=請輸入密碼，然後按「下一步」繼續。密碼區分大小寫。
PasswordEditLabel=密碼(&P)：
IncorrectPassword=您輸入的密碼不正確，請重新輸入。

; *** "License Agreement" wizard page
WizardLicense=授權合約
LicenseLabel=請在繼續安裝前閱讀以下重要資訊。
LicenseLabel3=請閱讀下列授權合約。繼續安裝前您必須同意這些條款。
LicenseAccepted=我同意此合約(&A)
LicenseNotAccepted=我不同意此合約(&D)

; *** "Information" wizard pages
WizardInfoBefore=資訊
InfoBeforeLabel=請在繼續安裝前閱讀以下重要資訊。
InfoBeforeClickLabel=準備好繼續安裝時，請按「下一步」。
WizardInfoAfter=資訊
InfoAfterLabel=請在繼續安裝前閱讀以下重要資訊。
InfoAfterClickLabel=準備好繼續安裝時，請按「下一步」。

; *** "User Information" wizard page
WizardUserInfo=使用者資訊
UserInfoDesc=請輸入您的資訊。
UserInfoName=使用者名稱(&U)：
UserInfoOrg=組織(&O)：
UserInfoSerial=序號(&S)：
UserInfoNameRequired=請輸入使用者名稱。

; *** "Select Destination Location" wizard page
WizardSelectDir=選擇安裝位置
SelectDirDesc=您想要將 [name] 安裝在何處？
SelectDirLabel3=安裝程式將安裝 [name] 至下列資料夾。
SelectDirBrowseLabel=按「下一步」繼續。若想選擇其他資料夾，請按「瀏覽」。
DiskSpaceGBLabel=至少需要 [gb] GB 可用磁碟空間。
DiskSpaceMBLabel=至少需要 [mb] MB 可用磁碟空間。
CannotInstallToNetworkDrive=安裝程式無法安裝到網路磁碟機。
CannotInstallToUNCPath=安裝程式無法安裝到 UNC 路徑。
InvalidPath=您必須輸入包含磁碟機代號的完整路徑，例如：%n%nC:\App%n%n或 UNC 路徑：%n%n\\server\share
InvalidDrive=您選擇的磁碟機或 UNC 共用路徑不存在或無法存取，請選擇其他位置。
DiskSpaceWarningTitle=磁碟空間不足
DiskSpaceWarning=安裝程式至少需要 %1 KB 可用空間，但選取的磁碟機僅剩 %2 KB 可用空間。%n%n確定仍要繼續嗎？
DirNameTooLong=資料夾名稱或路徑過長。
InvalidDirName=資料夾名稱無效。
BadDirName32=資料夾名稱不可包含下列任何字元：%n%n%1
DirExistsTitle=資料夾已存在
DirExists=資料夾：%n%n%1%n%n已經存在。確定要安裝到此資料夾嗎？
DirDoesntExistTitle=資料夾不存在
DirDoesntExist=資料夾：%n%n%1%n%n不存在。要建立此資料夾嗎？

; *** "Select Components" wizard page
WizardSelectComponents=選擇元件
SelectComponentsDesc=您想安裝哪些程式元件？
SelectComponentsLabel2=勾選您想安裝的元件；取消勾選不想安裝的元件。然後按「下一步」繼續。
FullInstallation=完整安裝
CompactInstallation=精簡安裝
CustomInstallation=自訂安裝
NoUninstallWarningTitle=元件已存在
NoUninstallWarning=安裝程式偵測到下列元件已安裝在您的電腦上：%n%n%1%n%n取消勾選這些元件並不會將其解除安裝。%n%n確定要繼續嗎？
ComponentSize1=%1 KB
ComponentSize2=%1 MB
ComponentsDiskSpaceGBLabel=目前選取的元件至少需要 [gb] GB 磁碟空間。
ComponentsDiskSpaceMBLabel=目前選取的元件至少需要 [mb] MB 磁碟空間。

; *** "Select Additional Tasks" wizard page
WizardSelectTasks=選擇其他工作
SelectTasksDesc=您想讓安裝程式執行哪些額外工作？
SelectTasksLabel2=選擇安裝 [name] 時要執行的其他工作，然後按「下一步」。

; *** "Select Start Menu Folder" wizard page
WizardSelectProgramGroup=選擇開始功能表資料夾
SelectStartMenuFolderDesc=安裝程式應將捷徑建立在何處？
SelectStartMenuFolderLabel3=安裝程式將在下列「開始」功能表資料夾建立捷徑。
SelectStartMenuFolderBrowseLabel=按「下一步」繼續。若想選擇其他資料夾，請按「瀏覽」。
MustEnterGroupName=請輸入資料夾名稱。
GroupNameTooLong=資料夾名稱或路徑過長。
InvalidGroupName=資料夾名稱無效。
BadGroupName=資料夾名稱不可包含下列任何字元：%n%n%1
NoProgramGroupCheck2=不建立開始功能表資料夾(&D)

; *** "Ready to Install" wizard page
WizardReady=準備安裝
ReadyLabel1=安裝程式已準備就緒，現在可以開始將 [name] 安裝至您的電腦。
ReadyLabel2a=按「安裝」開始安裝；若想檢視或修改設定，請按「上一步」。
ReadyLabel2b=按「安裝」開始安裝。
ReadyMemoUserInfo=使用者資訊：
ReadyMemoDir=目標位置：
ReadyMemoType=安裝類型：
ReadyMemoComponents=已選取元件：
ReadyMemoGroup=開始功能表資料夾：
ReadyMemoTasks=其他工作：

; *** TDownloadWizardPage wizard page and DownloadTemporaryFile
DownloadingLabel2=正在下載檔案...
ButtonStopDownload=停止下載(&S)
StopDownload=確定要停止下載嗎？
ErrorDownloadAborted=下載已中止。
ErrorDownloadFailed=下載失敗：%1 %2。
ErrorDownloadSizeFailed=取得檔案大小失敗：%1 %2。
ErrorProgress=無效的進度：%1 / %2。
ErrorFileSize=檔案大小錯誤：預期 %1，實際 %2。

; *** TExtractionWizardPage wizard page and ExtractArchive
ExtractingLabel=正在解壓縮檔案...
ButtonStopExtraction=停止解壓縮(&S)
StopExtraction=確定要停止解壓縮嗎？
ErrorExtractionAborted=解壓縮已中止。
ErrorExtractionFailed=解壓縮失敗：%1

; *** Archive extraction failure details
ArchiveIncorrectPassword=密碼不正確。
ArchiveIsCorrupted=壓縮檔已損毀。
ArchiveUnsupportedFormat=不支援的壓縮檔格式。

; *** "Preparing to Install" wizard page
WizardPreparing=正在準備安裝
PreparingDesc=安裝程式正在準備將 [name] 安裝至您的電腦。
PreviousInstallNotCompleted=先前的安裝或解除安裝尚未完成，需要重新啟動電腦才能繼續。%n%n重新啟動後，請再次執行安裝程式以完成 [name] 的安裝。
CannotContinue=安裝程式無法繼續，請按「取消」離開。
ApplicationsFound=下列應用程式正在使用安裝程式需要更新的檔案，建議您允許安裝程式自動關閉這些程式。
ApplicationsFound2=下列應用程式正在使用安裝程式需要更新的檔案，建議允許自動關閉；安裝完成後會嘗試重新啟動它們。
CloseApplications=自動關閉應用程式(&A)
DontCloseApplications=不要關閉應用程式(&D)
ErrorCloseApplications=無法自動關閉所有應用程式，建議在繼續前先手動關閉佔用檔案的程式。
PrepareToInstallNeedsRestart=安裝程式必須重新啟動您的電腦。重啟後請再次執行安裝程式完成 [name] 的安裝。%n%n要立即重新啟動嗎？

; *** "Installing" wizard page
WizardInstalling=正在安裝
InstallingLabel=正在將 [name] 安裝至您的電腦，請稍候。

; *** "Setup Completed" wizard page
FinishedHeadingLabel=完成 [name] 安裝精靈
FinishedLabelNoIcons=已成功將 [name] 安裝至您的電腦。
FinishedLabel=已成功將 [name] 安裝至您的電腦。您可透過桌面或開始功能表捷徑啟動此應用程式。
ClickFinish=按「完成」離開安裝精靈。
FinishedRestartLabel=必須重新啟動電腦才能完成 [name] 的安裝，要立即重新啟動嗎？
FinishedRestartMessage=必須重新啟動電腦才能完成 [name] 的安裝。%n%n要立即重新啟動嗎？
ShowReadmeCheck=是，我要檢視讀我檔案
YesRadio=是，立即重新啟動電腦(&Y)
NoRadio=否，稍後再重新啟動(&N)
RunEntryExec=執行 %1
RunEntryShellExec=檢視 %1

; *** "Setup Needs the Next Disk" stuff
ChangeDiskTitle=需要下一張磁碟
SelectDiskLabel2=請插入磁碟 %1 並按「確定」。%n%n若檔案位於其他資料夾，請輸入正確路徑或按「瀏覽」。
PathLabel=路徑(&P)：
FileNotInDir2=在「%2」中找不到檔案「%1」，請插入正確磁碟或選擇其他資料夾。
SelectDirectoryLabel=請指定下一張磁碟的位置。

; *** Installation phase messages
SetupAborted=安裝未完成。%n%n請修正問題後重新執行安裝程式。
AbortRetryIgnoreSelectAction=選擇操作
AbortRetryIgnoreRetry=重試(&T)
AbortRetryIgnoreIgnore=略過錯誤並繼續(&I)
AbortRetryIgnoreCancel=取消安裝
RetryCancelSelectAction=選擇操作
RetryCancelRetry=重試(&T)
RetryCancelCancel=取消

; *** Installation status messages
StatusClosingApplications=正在關閉應用程式...
StatusCreateDirs=正在建立資料夾...
StatusExtractFiles=正在解壓縮檔案...
StatusDownloadFiles=正在下載檔案...
StatusCreateIcons=正在建立捷徑...
StatusCreateIniEntries=正在建立 INI 設定...
StatusCreateRegistryEntries=正在寫入登錄檔...
StatusRegisterFiles=正在註冊檔案...
StatusSavingUninstall=正在儲存解除安裝資訊...
StatusRunProgram=正在完成安裝...
StatusRestartingApplications=正在重新啟動應用程式...
StatusRollback=正在還原變更...

; *** Misc. errors
ErrorInternal2=內部錯誤：%1。
ErrorFunctionFailedNoCode=%1 失敗。
ErrorFunctionFailed=%1 失敗；錯誤碼 %2。
ErrorFunctionFailedWithMessage=%1 失敗；錯誤碼 %2。%n%3
ErrorExecutingProgram=無法執行檔案：%n%1

; *** Registry errors
ErrorRegOpenKey=開啟登錄機碼時發生錯誤：%n%1\%2
ErrorRegCreateKey=建立登錄機碼時發生錯誤：%n%1\%2
ErrorRegWriteKey=寫入登錄機碼時發生錯誤：%n%1\%2

; *** INI errors
ErrorIniEntry=在檔案「%1」中寫入 INI 項目時發生錯誤。

; *** File copying errors
FileAbortRetryIgnoreSkipNotRecommended=略過此檔案(&S)（不建議）
FileAbortRetryIgnoreIgnoreNotRecommended=略過錯誤並繼續(&I)（不建議）
SourceIsCorrupted=來源檔案已損毀。
SourceDoesntExist=來源檔案「%1」不存在。
SourceVerificationFailed=來源檔案驗證失敗：%1
VerificationSignatureDoesntExist=簽章檔案「%1」不存在。
VerificationSignatureInvalid=簽章檔案「%1」無效。
VerificationKeyNotFound=簽章檔案「%1」使用了未知的金鑰。
VerificationFileNameIncorrect=檔案名稱不正確。
VerificationFileTagIncorrect=檔案標籤不正確。
VerificationFileSizeIncorrect=檔案大小不正確。
VerificationFileHashIncorrect=檔案雜湊值不正確。
ExistingFileReadOnly2=無法取代唯讀的現有檔案。
ExistingFileReadOnlyRetry=移除唯讀屬性並重試(&R)
ExistingFileReadOnlyKeepExisting=保留現有檔案(&K)
ErrorReadingExistingDest=讀取現有檔案時發生錯誤：
FileExistsSelectAction=選擇操作
FileExists2=檔案已經存在。
FileExistsOverwriteExisting=覆蓋現有檔案(&O)
FileExistsKeepExisting=保留現有檔案(&K)
FileExistsOverwriteOrKeepAll=後續衝突檔案皆套用此動作(&D)
ExistingFileNewerSelectAction=選擇操作
ExistingFileNewer2=現有檔案比安裝程式準備寫入的版本更新。
ExistingFileNewerOverwriteExisting=覆蓋現有檔案(&O)
ExistingFileNewerKeepExisting=保留現有檔案(&K)（建議）
ExistingFileNewerOverwriteOrKeepAll=後續衝突檔案皆套用此動作(&D)
ErrorChangingAttr=變更現有檔案屬性時發生錯誤：
ErrorCreatingTemp=在目標資料夾建立檔案時發生錯誤：
ErrorReadingSource=讀取來源檔案時發生錯誤：
ErrorCopying=複製檔案時發生錯誤：
ErrorDownloading=下載檔案時發生錯誤：
ErrorExtracting=解壓縮壓縮檔時發生錯誤：
ErrorReplacingExistingFile=取代現有檔案時發生錯誤：
ErrorRestartReplace=重開機並取代失敗：
ErrorRenamingTemp=重新命名目標資料夾檔案時發生錯誤：
ErrorRegisterServer=無法註冊 DLL/OCX：%1
ErrorRegSvr32Failed=RegSvr32 失敗；結束碼 %1。
ErrorRegisterTypeLib=無法註冊型別程式庫：%1

; *** Uninstall display name markings
UninstallDisplayNameMark=%1 (%2)
UninstallDisplayNameMarks=%1 (%2, %3)
UninstallDisplayNameMark32Bit=32 位元
UninstallDisplayNameMark64Bit=64 位元
UninstallDisplayNameMarkAllUsers=所有使用者
UninstallDisplayNameMarkCurrentUser=目前使用者

; *** Post-installation errors
ErrorOpeningReadme=開啟讀我檔案時發生錯誤。
ErrorRestartingComputer=無法重新啟動電腦，請手動重啟。

; *** Uninstaller messages
UninstallNotFound=檔案「%1」不存在，無法解除安裝。
UninstallOpenError=無法開啟檔案「%1」，無法解除安裝。
UninstallUnsupportedVer=此解除安裝程式無法辨識記錄檔「%1」的格式。
UninstallUnknownEntry=解除安裝記錄中遇到未知項目（%1）。
ConfirmUninstall=確定要完整移除 %1 及其所有元件嗎？
UninstallOnlyOnWin64=僅可在 64 位元 Windows 中解除安裝此程式。
OnlyAdminCanUninstall=僅具備系統管理員權限的使用者才能執行此解除安裝。
UninstallStatusLabel=正在從電腦移除 %1，請稍候。
UninstalledAll=已順利從您的電腦移除 %1。
UninstalledMost=%1 解除安裝完成。%n%n仍有部分內容未能移除，您可手動刪除。
UninstalledAndNeedsRestart=必須重新啟動電腦才能完成 %1 的移除。%n%n要立即重新啟動嗎？
UninstallDataCorrupted=檔案「%1」已損毀，無法解除安裝。

; *** Uninstallation phase messages
ConfirmDeleteSharedFileTitle=刪除共用檔案？
ConfirmDeleteSharedFile2=系統指出下列共用檔案已無任何程式使用，要將其刪除嗎？%n%n若仍有程式使用該檔案，刪除可能導致異常。若不確定請選擇「否」，保留檔案不會造成損害。
SharedFileNameLabel=檔案名稱：
SharedFileLocationLabel=位置：
WizardUninstalling=解除安裝狀態
StatusUninstalling=正在解除安裝 %1...

; *** Shutdown block reasons
ShutdownBlockReasonInstallingApp=正在安裝 %1。
ShutdownBlockReasonUninstallingApp=正在解除安裝 %1。

[CustomMessages]
NameAndVersion=%1 版本 %2
AdditionalIcons=額外捷徑：
CreateDesktopIcon=建立桌面捷徑(&D)
CreateQuickLaunchIcon=建立快速啟動列捷徑(&Q)
ProgramOnTheWeb=%1 網站
UninstallProgram=解除安裝 %1
LaunchProgram=執行 %1
AssocFileExtension=將 %2 副檔名與 %1 建立關聯(&A)
AssocingFileExtension=正在將 %2 副檔名與 %1 建立關聯...
AutoStartProgramGroupDescription=啟動：
AutoStartProgram=自動啟動 %1
AddonHostProgramNotFound=在選取的資料夾中找不到 %1。%n%n確定要繼續嗎？
