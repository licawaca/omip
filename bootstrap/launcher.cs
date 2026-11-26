// ============================================================================
// MIDI AI Studio 轻量原生启动器（约 15 KB，无黑框、零额外运行时依赖）
//
// 编译（由 build/build_installer.ps1 自动执行）：
//   C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /
//       target:winexe /nologo /out:"MIDI AI Studio.exe" /
//       win32icon:src\midi_ai\resources\icons\app_icon.ico /
//       reference:System.Windows.Forms.dll bootstrap\launcher.cs
//
// 启动逻辑：
//   1. 定位自身所在目录，检查 .venv\Scripts\pythonw.exe 与 python.exe；
//   2. 静默运行 python.exe bootstrap\check_env.py --quiet 检查依赖；
//   3. 退出码 0 → 静默启动 pythonw.exe main.py（透传参数）后退出；
//   4. 环境不完整 → 中文提示「是否立即自动补装」，确认后拉起
//      powershell -ExecutionPolicy Bypass -File bootstrap\setup.ps1。
//
// 并发保护（避免用户反复双击导致 .venv 冲突报「退出码 1」）：
//   * 启动器自身单实例互斥：Global\MIDI AI Studio Launcher Lock；
//   * 补装互斥探测：Global\MIDI AI Studio Setup Lock + bootstrap\install.lock。
//     setup.ps1 运行期间持有同一把 Setup Lock 并写 install.lock（内容为自身
//     $PID），因此无论是安装向导收尾、启动器自动补装还是用户手工执行，
//     第二份 setup.ps1 都会主动退出，启动器再次双击只会收到温和提示。
//     启动器读到 install.lock 后会用 Process.GetProcessById 校验该 PID 是否
//     仍存活：进程已退出（正常结束 / 异常 / 用户关掉窗口）就立即删除过期锁
//     文件并继续补装，绝不锁死。
//
// 可见进度：补装时以「可见控制台窗口」运行 setup.ps1（CreateNoWindow = false），
// 用户能实时看到下载与安装进度，不会误以为卡死。
// ============================================================================

using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace MidiAiLauncher
{
    internal static class Program
    {
        private const string AppTitle = "omip";
        private const string LauncherMutexName = "Global\\MIDI AI Studio Launcher Lock";
        private const string SetupMutexName = "Global\\MIDI AI Studio Setup Lock";
        private const string InstallLockFileName = "install.lock";
        private const int LogTailLines = 12;

        private static int Main(string[] args)
        {
            bool launcherLockOwned = false;
            Mutex launcherMutex = null;
            try
            {
                // --- 启动器单实例 ---
                launcherMutex = new Mutex(false, LauncherMutexName);
                try
                {
                    launcherLockOwned = launcherMutex.WaitOne(0);
                }
                catch (AbandonedMutexException)
                {
                    launcherLockOwned = true;
                }
                if (!launcherLockOwned)
                {
                    MessageBox.Show(
                        "omip 已有一个实例正在启动，请稍候。",
                        AppTitle, MessageBoxButtons.OK, MessageBoxIcon.Information);
                    return 0;
                }

                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                if (!baseDir.EndsWith(Path.DirectorySeparatorChar.ToString()))
                {
                    baseDir += Path.DirectorySeparatorChar;
                }

                string venvDir = Path.Combine(baseDir, ".venv");
                string pythonw = Path.Combine(venvDir, "Scripts", "pythonw.exe");
                string python = Path.Combine(venvDir, "Scripts", "python.exe");
                string bootstrapDir = Path.Combine(baseDir, "bootstrap");
                string checkScript = Path.Combine(bootstrapDir, "check_env.py");

                bool ready = File.Exists(pythonw) && File.Exists(python);
                int checkCode = -1;
                if (ready)
                {
                    ready = RunSilent(python, Quote(checkScript) + " --quiet",
                                      baseDir, out checkCode)
                             && checkCode == 0;
                }
                else
                {
                    // pythonw / python 缺失：一定需要补装，避免误报为其他原因。
                    ready = false;
                }

                if (!ready)
                {
                    DialogResult answer = MessageBox.Show(
                        "检测到运行环境尚未就绪或缺少依赖组件。\n\n" +
                        "是否立即自动补装？\n" +
                        "（将创建独立 Python 环境并按显卡档位安装匹配依赖，" +
                        "全程无需手动准备 Python。）",
                        AppTitle,
                        MessageBoxButtons.YesNo,
                        MessageBoxIcon.Question,
                        MessageBoxDefaultButton.Button1);
                    if (answer != DialogResult.Yes)
                    {
                        return 1;
                    }

                    // 补装前再确认没有别的安装流程在跑（安装向导收尾 / 手工执行）
                    if (IsSetupRunning(bootstrapDir))
                    {
                        MessageBox.Show(
                            "正在后台安装运行环境，请等待当前安装窗口完成后再启动。\n\n" +
                            "（另一个 setup.ps1 正在进行依赖下载与安装，" +
                            "重复运行会导致虚拟环境冲突。）",
                            AppTitle, MessageBoxButtons.OK, MessageBoxIcon.Information);
                        return 0;
                    }

                    string setupScript = Path.Combine(bootstrapDir, "setup.ps1");
                    if (!File.Exists(setupScript))
                    {
                        MessageBox.Show(
                            "未找到环境安装脚本 bootstrap\\setup.ps1。\n" +
                            "请重新运行安装包，或手动执行该脚本。",
                            AppTitle, MessageBoxButtons.OK, MessageBoxIcon.Error);
                        return 1;
                    }

                    // 不指定 -InstallOnly：补装完成后由脚本顺手拉起主程序。
                    string setupArgs =
                        "-ExecutionPolicy Bypass -NoProfile -File "
                        + Quote(setupScript)
                        + " -GpuProfile auto -Mirror cn";
                    int setupCode = -1;
                    bool fixedEnv = RunProcess(
                        "powershell.exe", setupArgs, baseDir,
                        false, out setupCode);
                    if (!fixedEnv || setupCode != 0)
                    {
                        string logPath = Path.Combine(bootstrapDir, "setup.log");
                        string tail = ReadLogTail(logPath, LogTailLines);
                        string msg =
                            "自动补装未完成（退出码 " + setupCode + "）。\n" +
                            "日志文件：" + logPath + "\n";
                        if (tail.Length > 0)
                        {
                            msg += "\n日志末尾关键内容：\n" + tail + "\n";
                        }
                        msg += "\n可稍后重新双击本程序重试，或在安装目录手工执行：\n" +
                               "powershell -ExecutionPolicy Bypass -File bootstrap\\setup.ps1";
                        MessageBox.Show(
                            msg, AppTitle, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        return 1;
                    }

                    // 补装完成后复验一次，确认真的就绪再拉起主程序
                    int recheckCode = -1;
                    bool rechecked = RunSilent(python, Quote(checkScript) + " --quiet",
                                               baseDir, out recheckCode)
                                     && recheckCode == 0;
                    if (!rechecked)
                    {
                        MessageBox.Show(
                            "依赖安装流程已结束，但环境自检仍未通过（退出码 "
                            + recheckCode + "）。\n" +
                            "日志文件：" + Path.Combine(bootstrapDir, "setup.log") + "\n\n" +
                            "可稍后重新双击本程序重试。",
                            AppTitle, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                        return 1;
                    }
                }

                StartApp(pythonw, baseDir, args);
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "启动 omip 时出现问题：\n" + ex.Message,
                    AppTitle, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
            finally
            {
                if (launcherLockOwned && launcherMutex != null)
                {
                    try { launcherMutex.ReleaseMutex(); } catch { }
                }
            }
        }

        /// <summary>启动 pythonw.exe main.py 并透传命令行参数，然后退出启动器。</summary>
        private static void StartApp(string pythonw, string baseDir, string[] args)
        {
            var psi = new ProcessStartInfo
            {
                FileName = pythonw,
                WorkingDirectory = baseDir,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            psi.Arguments = BuildArguments(new[] { "main.py" }, args);

            Process.Start(psi);
        }

        /// <summary>静默执行并等待，返回是否成功启动及退出码。</summary>
        private static bool RunSilent(string fileName, string arguments,
                                      string workDir, out int exitCode)
        {
            return RunProcess(fileName, arguments, workDir, true, out exitCode);
        }

        /// <summary>
        /// 执行并等待。createNoWindow 为 false 时保留可见控制台窗口，
        /// 供用户观察下载 / 安装进度。
        /// </summary>
        private static bool RunProcess(string fileName, string arguments,
                                       string workDir, bool createNoWindow,
                                       out int exitCode)
        {
            exitCode = -1;
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = fileName,
                    Arguments = arguments,
                    WorkingDirectory = workDir,
                    UseShellExecute = false,
                    CreateNoWindow = createNoWindow,
                };
                if (createNoWindow)
                {
                    psi.RedirectStandardOutput = true;
                    psi.RedirectStandardError = true;
                }
                using (Process p = Process.Start(psi))
                {
                    if (p == null)
                    {
                        return false;
                    }
                    if (createNoWindow)
                    {
                        p.OutputDataReceived += (s, e) => { };
                        p.ErrorDataReceived += (s, e) => { };
                        p.BeginOutputReadLine();
                        p.BeginErrorReadLine();
                    }
                    p.WaitForExit();
                    exitCode = p.ExitCode;
                }
                return true;
            }
            catch (Exception)
            {
                return false;
            }
        }

        /// <summary>
        /// 探测是否已有 setup.ps1 在运行：先试全局互斥锁，再退回 install.lock。
        /// 锁文件里记录的是 setup.ps1 的 $PID，用 Process.GetProcessById 校验
        /// 进程是否真实存活；进程不在了就立刻删掉过期锁并返回 false，
        /// 让启动器继续补装，不会因为用户上次误关窗口而被锁死。
        /// </summary>
        private static bool IsSetupRunning(string bootstrapDir)
        {
            try
            {
                using (var probe = new Mutex(false, SetupMutexName))
                {
                    bool acquired = false;
                    try
                    {
                        acquired = probe.WaitOne(0);
                        if (!acquired)
                        {
                            return true;
                        }
                    }
                    catch (AbandonedMutexException)
                    {
                        // 持锁进程已退出，此时当前线程已获得所有权，需释放后视为未在运行
                        acquired = true;
                    }
                    finally
                    {
                        if (acquired)
                        {
                            try { probe.ReleaseMutex(); } catch { }
                        }
                    }
                }
            }
            catch
            {
                // 互斥锁不可用时退回锁文件判断
            }

            string lockFile = Path.Combine(bootstrapDir, InstallLockFileName);
            try
            {
                if (!File.Exists(lockFile))
                {
                    return false;
                }

                int pid = ReadLockPid(lockFile);
                if (pid > 0)
                {
                    try
                    {
                        using (Process proc = Process.GetProcessById(pid))
                        {
                            if (proc != null)
                            {
                                return true;
                            }
                        }
                    }
                    catch (ArgumentException)
                    {
                        // PID 不存在：过期锁
                    }
                    catch (InvalidOperationException)
                    {
                        // 进程已退出：过期锁
                    }
                }

                // PID 缺失、无法解析或进程已死：静默清理过期锁，继续补装
                TryDelete(lockFile);
            }
            catch
            {
            }
            return false;
        }

        /// <summary>读取 install.lock 中记录的 setup.ps1 进程号；失败返回 -1。</summary>
        private static int ReadLockPid(string path)
        {
            try
            {
                string text = File.ReadAllText(path, Encoding.UTF8).Trim();
                int pid;
                if (int.TryParse(text, out pid))
                {
                    return pid;
                }
            }
            catch
            {
            }
            return -1;
        }

        private static void TryDelete(string path)
        {
            try
            {
                if (File.Exists(path))
                {
                    File.Delete(path);
                }
            }
            catch
            {
            }
        }

        /// <summary>
        /// 读取日志文件末尾若干行，用于在失败弹窗中给出关键报错。
        /// 日志有两种形态：
        ///   * 正常收尾：setup.ps1 把 Start-Transcript 的 UTF-16LE 内容转写为
        ///     UTF-8（无 BOM）；
        ///   * 脚本被强杀 / 崩溃：只有 Start-Transcript 直写的 UTF-16LE（带 BOM）。
        /// 因此这里显式用 StreamReader 打开并开启 BOM 探测
        /// （detectEncodingFromByteOrderMarks: true），两种编码都能正确读出中文；
        /// 读到空文件 / 只有 BOM 时返回空串，绝不把乱码塞进弹窗。
        /// </summary>
        private static string ReadLogTail(string path, int maxLines)
        {
            try
            {
                if (!File.Exists(path))
                {
                    return string.Empty;
                }

                string[] lines;
                using (var reader = new StreamReader(
                    path, Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
                {
                    var collected = new System.Collections.Generic.List<string>();
                    string line;
                    while ((line = reader.ReadLine()) != null)
                    {
                        collected.Add(line);
                    }
                    lines = collected.ToArray();
                }

                if (lines.Length == 0)
                {
                    return string.Empty;
                }

                int start = lines.Length - maxLines;
                if (start < 0) { start = 0; }
                var sb = new StringBuilder();
                for (int i = start; i < lines.Length; i++)
                {
                    if (sb.Length > 0) { sb.Append('\n'); }
                    sb.Append(lines[i]);
                }
                return sb.ToString();
            }
            catch (Exception ex)
            {
                return "(读取日志失败: " + ex.Message + ")";
            }
        }

        /// <summary>拼接命令行参数并做 Windows 引号转义。</summary>
        private static string BuildArguments(string[] head, string[] tail)
        {
            var sb = new StringBuilder();
            foreach (string part in head)
            {
                if (sb.Length > 0) sb.Append(' ');
                sb.Append(Quote(part));
            }
            // Main 的 args 已不含启动器自身路径，直接透传。
            foreach (string part in tail)
            {
                if (sb.Length > 0) sb.Append(' ');
                sb.Append(Quote(part));
            }
            return sb.ToString();
        }

        private static string Quote(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return "\"\"";
            }
            if (value.IndexOf(' ') >= 0 || value.IndexOf('"') >= 0
                || value.IndexOf('\t') >= 0)
            {
                return "\"" + value.Replace("\"", "\\\"") + "\"";
            }
            return value;
        }
    }
}
