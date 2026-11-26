"""顺序跑全量测试并汇总结果（offscreen）。

每个测试都有硬超时：Qt 多媒体后端在 offscreen 下偶发挂起（见过
test_p0_playback 卡 700s+ 且 CPU 增量为 0），没有超时时整个套件会被
一个挂起的子进程拖死，还会被误判成代码回归。超时按「失败」计并打印
tail，方便区分「真失败」与「后端挂起」。
"""
from __future__ import annotations
import os, subprocess, sys, pathlib, time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = pathlib.Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
TESTS = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))

# Windows 控制台默认 GBK，测试输出含 ▶/⏸ 与中文，统一按 UTF-8 输出避免
# print 阶段抛 UnicodeEncodeError 把真实的 FAIL 结果盖掉。
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# 正常耗时：最慢的 test_p0_playback ≈ 45s、test_pipeline ≈ 23s。
# 机器负载波动会让真实播放用例整体变慢（见上方 docstring 的挂起记录），
# 给足余量，既兜住偶发挂起，也不误杀慢机器上的正常用例。
TIMEOUT_S = float(os.environ.get("TEST_TIMEOUT", "300"))
# Qt 多媒体后端在 offscreen 下存在「进程卡死、CPU 增量为 0」的已知抖动；
# 对超时用例自动重试一次，连续两次超时才判失败（真失败会立刻退出，不受影响）。
MAX_ATTEMPTS = max(1, int(os.environ.get("TEST_ATTEMPTS", "2")))

results = []
for name in TESTS:
    attempt = 0
    while True:
        attempt += 1
        t0 = time.time()
        timed_out = False
        proc = None
        try:
            proc = subprocess.run([PY, str(ROOT / "tests" / name)],
                                  capture_output=True, text=True,
                                  encoding="utf-8", errors="replace",
                                  cwd=str(ROOT), timeout=TIMEOUT_S)
            code = proc.returncode
            tail_src = proc.stderr or proc.stdout or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            code = -9
            tail_src = (exc.stderr or exc.stdout or "")
            if isinstance(tail_src, bytes):
                tail_src = tail_src.decode("utf-8", "replace")
        dt = time.time() - t0
        ok = code == 0 and not timed_out
        if ok or not timed_out or attempt >= MAX_ATTEMPTS:
            break
        print(f"RETRY {name}（{MAX_ATTEMPTS - attempt} 次剩余）"
              f"上次 {dt:.0f}s 无响应，疑似多媒体后端挂起", flush=True)
    results.append((name, ok, code, dt, timed_out))
    flag = "PASS" if ok else ("TIMEOUT" if timed_out else "FAIL")
    suffix = f"（第 {attempt} 次尝试）" if attempt > 1 else ""
    print(f"{flag} {name} exit={code} {dt:.1f}s{suffix}", flush=True)
    if not ok:
        # 测试自身的 PASS/FAIL 行与断言文本在 stdout，Qt/ffmpeg 噪声在 stderr；
        # 两段都打，避免只看 stderr 尾部时丢失真正的失败点。
        out_tail = ((proc.stdout if proc is not None else "") or "")[-1500:]
        err_tail = ((proc.stderr if proc is not None else "") or "")[-600:]
        if not out_tail and not err_tail:
            out_tail = tail_src[-1500:]
        print("---- stdout tail ----\n" + out_tail, flush=True)
        print("---- stderr tail ----\n" + err_tail, flush=True)

print("SUMMARY", sum(1 for r in results if r[1]), "/", len(results))
for name, ok, code, dt, timed_out in results:
    flag = "PASS" if ok else ("TIMEOUT" if timed_out else "FAIL")
    print(f"  {flag} {name} exit={code} {dt:.1f}s")
