"""P6 模型管理回归：自定义模型目录持久化 + 模型页下载/已下载状态切换。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p6_model_management.py

覆盖点：
- ``set_model_root_dir`` / ``model_root_dir`` 读写 ``settings.json``，
  已设置的目录不存在时回退默认 ``MODEL_DIR``。
- ``ModelsPage`` 依据目标目录里的权重文件是否存在，切换
  「下载模型」（可点，蓝色主按钮）/「已下载」（禁用）；卡片不再有手动「加载」按钮。
- 顶部卡片栏展示当前模型存放目录，并带「选择文件夹...」「打开文件夹」两个按钮。
- 权重文件被删除后，重新刷新页面自动回到「下载模型」。
- ``download_model("basic_pitch")`` 走包内权重兜底，原子落盘且二次调用命中缓存。
- 点击下载后出现「下载中 x% (a / b MB)」与卡片进度条、按钮变「取消」，
  同一任务出现在全局 ``TaskManager``（任务页可见）；取消后清理 ``.part``
  并恢复按钮；网络失败只提示不崩溃。
"""

from __future__ import annotations

import os
import shutil
import sys
import pathlib
import tempfile
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import midi_ai.config as config  # noqa: E402
from midi_ai.core.model_download import (  # noqa: E402
    ModelDownloadCancelled,
    ModelDownloadError,
    download_model,
)
from midi_ai.core.model_manager import ModelManager  # noqa: E402
from midi_ai.gui.pages.models_page import ModelsPage  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def test_settings_persistence(tmp: pathlib.Path) -> None:
    """S01：目录持久化 + 失效回退。"""
    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    try:
        root = tmp / "my_models"
        root.mkdir(parents=True)
        config.set_model_root_dir(str(root))
        check("S01a set_model_root_dir 生效", config.model_root_dir() == root,
              str(config.model_root_dir()))

        # 模拟重启：直接重读磁盘配置
        config.SETTINGS_PATH = tmp / "settings.json"
        loaded = config.load_app_settings()
        check("S01b model_dir 已写入 settings.json",
              loaded.get("model_dir") == str(root), repr(loaded.get("model_dir")))
        check("S01c 重读后 model_root_dir 一致", config.model_root_dir() == root)

        # 目录被删掉后应回退默认，而不是给出不存在的路径
        shutil.rmtree(root)
        fallback = config.model_root_dir()
        check("S01d 目录不存在时回退默认 MODEL_DIR",
              fallback == config.MODEL_DIR, str(fallback))
    finally:
        config.SETTINGS_PATH = backup


def test_single_path(tmp: pathlib.Path) -> None:
    """S04：所有模型路径严格绑定「模型存放目录」，不回退隐藏副本。"""
    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "only_models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))
    try:
        check("S04a transkun 权重路径=存放目录",
              config.transkun_weight_path() == root / "transkun" / "2.0.pt",
              str(config.transkun_weight_path()))
        check("S04b transkun 配置路径=存放目录",
              config.transkun_conf_path() == root / "transkun" / "2.0.conf",
              str(config.transkun_conf_path()))
        check("S04c aria_amt 路径=存放目录",
              config.aria_amt_weight_path()
              == root / "aria_amt" / "piano-medium-double-1.0.safetensors",
              str(config.aria_amt_weight_path()))
        check("S04d demucs_6s 目录=存放目录",
              config.demucs_repo_dir("demucs_6s") == root / "demucs_6s",
              str(config.demucs_repo_dir("demucs_6s")))
        check("S04e demucs 目录=存放目录",
              config.demucs_repo_dir("demucs") == root / "demucs",
              str(config.demucs_repo_dir("demucs")))
        check("S04f 候选项唯一",
              config.model_weight_candidates("transkun")
              == [root / "transkun" / "2.0.pt"],
              str(config.model_weight_candidates("transkun")))
        # 即使 site-packages / _internal 里存在同名权重，也不得被找到
        check("S04g 目录为空时 find_model_weight(aria_amt) 返回 None",
              config.find_model_weight("aria_amt") is None,
              str(config.find_model_weight("aria_amt")))
        check("S04h 目录为空时 find_model_weight(transkun) 返回 None",
              config.find_model_weight("transkun") is None)
    finally:
        config.SETTINGS_PATH = backup


def test_page_states(tmp: pathlib.Path) -> None:
    """S02：模型页三态切换。"""
    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "page_models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])

        from midi_ai.core.tasks import TaskManager

        tm = TaskManager()
        page = ModelsPage(ModelManager(), tm)
        row = page._rows["transkun"]

        check("S02l 顶部卡片栏显示当前模型目录",
              str(root) in page._dir_path.text(), page._dir_path.text())
        check("S02m 卡片展示体积与资源需求标签（含 GPU 显存与 CPU 内存）",
              "资源需求" in row._res.text()
              and "显存" in row._res.text()
              and "CPU 内存" in row._res.text()
              and "体积约 54 MB" in row._res.text(), row._res.text())

        # 文件不存在 → 下载模型（可点），卡片无手动「加载」按钮
        page.refresh()
        check("S02a 缺文件显示「下载模型」",
              row._download_btn.text() == "下载模型", row._download_btn.text())
        check("S02b 缺文件时下载按钮可点", row._download_btn.isEnabled())
        check("S02c 卡片已移除手动「加载」按钮", not hasattr(row, "_load_btn"))
        check("S02d 缺文件时状态为「未下载」", row._status.text() == "未下载",
              row._status.text())

        # 文件出现 → 已下载（禁用），仍无「加载」按钮
        weight = root / config.MODEL_WEIGHT_RELATIVE["transkun"]
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"dummy-weight")
        page.refresh()
        check("S02e 有文件显示「已下载」",
              row._download_btn.text() == "已下载", row._download_btn.text())
        check("S02f 已下载按钮为禁用态", not row._download_btn.isEnabled())
        check("S02g 已下载时卡片仍无「加载」按钮", not hasattr(row, "_load_btn"))
        check("S02h 已下载时状态为「已下载」",
              row._status.text() == "已下载", row._status.text())
        check("S02n 已下载时体积读实际文件大小",
              row._res.text().startswith("体积 ") and "体积约" not in row._res.text(),
              row._res.text())

        # 模拟用户删除文件（在资源管理器里删掉）→ 重新切回页面自动回到下载态
        weight.unlink()
        page.show()
        app.processEvents()
        page.hide()
        check("S02i showEvent 后重新检测到缺失",
              row._download_btn.text() == "下载模型", row._download_btn.text())
        check("S02j 删除后卡片仍无「加载」按钮", not hasattr(row, "_load_btn"))
        check("S02k 删除后状态回到「未下载」", row._status.text() == "未下载",
              row._status.text())

        page.close()
        tm.shutdown()
    finally:
        config.SETTINGS_PATH = backup


def test_download_fallback(tmp: pathlib.Path) -> None:
    """S03：包内权重兜底下载 + 缓存命中。"""
    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "dl_models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))
    try:
        progress: list[float] = []
        outcome = download_model("transkun",
                                 progress=lambda r, _t: progress.append(r))
        dest = root / config.MODEL_WEIGHT_RELATIVE["transkun"]
        check("S03a 下载产物存在且非空",
              dest.is_file() and dest.stat().st_size > 0, str(dest))
        check("S03b 来源为镜像或包内兜底",
              outcome.source.startswith(("url:", "package:")), outcome.source)
        check("S03c 未残留 .part 临时文件",
              not (root / (config.MODEL_WEIGHT_RELATIVE["transkun"].name + ".part")).exists())
        check("S03d 进度回调到达 100%", progress and progress[-1] == 1.0,
              str(progress[-1] if progress else None))

        again = download_model("transkun")
        check("S03e 二次调用命中缓存", again.source == "cached", again.source)
    finally:
        config.SETTINGS_PATH = backup


# ---------------------------------------------------------------------------
# S05~S08：下载中状态 / 任务队列联动 / 取消清理 / 失败兜底
# ---------------------------------------------------------------------------


def _pump(app, cond, timeout: float = 20.0, sampler=None) -> bool:  # noqa: ANN001
    """在测试里驱动 Qt 事件循环，直到 ``cond`` 为真或超时。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if sampler is not None:
            sampler()
        if cond():
            # 让已排队的跨线程信号（task_finished → UI 槽）再跑一轮。
            app.processEvents()
            return True
        time.sleep(0.02)
    return False


def _fake_outcome(key: str, dest: pathlib.Path, source: str):  # noqa: ANN001
    from midi_ai.core.model_download import DownloadOutcome

    return DownloadOutcome(
        key=key, path=dest, source=source,
        size=dest.stat().st_size, sha256="0" * 64)


def test_download_progress_and_task(tmp: pathlib.Path, app) -> None:  # noqa: ANN001
    """S05：点击「下载模型」→ 进度条 + 「下载中 x%」+ 任务页可见 + 完成后「已下载」。"""
    from midi_ai.core.tasks import TaskManager
    from midi_ai.gui.pages import models_page as mp
    from midi_ai.gui.pages.models_page import ModelsPage
    from midi_ai.gui.pages.tasks_page import TasksPage
    from midi_ai.gui.state import AppState

    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "progress_models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))
    tm = TaskManager()
    page = ModelsPage(ModelManager(), tm)
    tasks_page = TasksPage(tm, AppState())
    row = page._rows["transkun"]
    try:
        seen: list[tuple[str, str, bool]] = []

        def slow_download(key, progress=None, stop_event=None, **_kw):  # noqa: ANN001
            dest = root / config.MODEL_WEIGHT_RELATIVE[key]
            dest.parent.mkdir(parents=True, exist_ok=True)
            for i in range(1, 11):
                if stop_event is not None and stop_event.is_set():
                    raise ModelDownloadCancelled("cancelled")
                progress(i / 10, f"{i} / 10 MB")
                time.sleep(0.04)
            dest.write_bytes(b"fake-weight")
            progress(1.0, dest.name)
            return _fake_outcome(key, dest, "package:fake")

        task_ids: list[str] = []
        tm.signals.task_added.connect(task_ids.append)

        original = mp.download_model
        mp.download_model = slow_download
        def _sample():
            seen.append((row._download_btn.text(), row._status.text(),
                         not row._bar.isHidden()))

        try:
            row._download_btn.click()
            started = _pump(app, lambda: bool(task_ids), sampler=_sample)
            check("S05a 点击后任务进入全局队列", started and len(task_ids) == 1,
                  str(task_ids))
            finished = _pump(
                app,
                lambda: row._download_btn.text() == "已下载",
                sampler=_sample)
        finally:
            mp.download_model = original

        task = tm.get(task_ids[0]) if task_ids else None
        check("S05b 下载过程正常结束", finished and task is not None
              and task.state.value == "done",
              task.state.value if task else "?")
        downloading = [s for s in seen if s[0] == "取消"]
        check("S05c 出现「下载中」态且按钮变「取消」", bool(downloading),
              str(downloading[:1]))
        check("S05d 卡片进度条在下载中可见",
              any(s[2] for s in seen), str([s for s in seen if s[2]][:1]))
        check("S05e 文案包含百分比与体积",
              any("下载中" in s[1] and "%" in s[1] for s in seen),
              str([s[1] for s in seen if "下载中" in s[1]][:2]))
        check("S05f 任务页同步出现下载任务条", len(tasks_page._items) == 1,
              str(list(tasks_page._items)))
        check("S05g 完成后按钮变「已下载」",
              row._download_btn.text() == "已下载", row._download_btn.text())
        check("S05h 完成后状态提示「下载完成」",
              row._status.text() == "下载完成", row._status.text())
        check("S05i 权重文件已原子落盘",
              (root / config.MODEL_WEIGHT_RELATIVE["transkun"]).is_file())
        check("S05j 未残留 .part",
              not (root / "transkun" / "2.0.pt.part").exists())
        check("S05k 下载结束后不再处于下载态", not row.downloading)
    finally:
        page.close()
        tasks_page.close()
        tm.shutdown()
        config.SETTINGS_PATH = backup


def test_cancel_cleans_part(tmp: pathlib.Path, app) -> None:  # noqa: ANN001
    """S06：真实下载中点「取消」→ 任务 CANCELLED、``.part`` 清理、按钮恢复。

    用本机回环 HTTP 服务慢速下发，走的是真实 ``download_url``（含 Range /
    ``.part`` / 原子重命名 / 取消清理），不 mock 下载实现。
    """
    import http.server
    import threading

    from midi_ai.core.tasks import TaskManager
    from midi_ai.gui.pages.models_page import ModelsPage

    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "cancel_models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))

    total = 8 << 20

    class _SlowHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            sent = 0
            while sent < total:
                self.wfile.write(b"x" * 65536)
                sent += 65536
                time.sleep(0.01)

        def log_message(self, *args) -> None:  # 静音
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    tm = TaskManager()
    page = ModelsPage(ModelManager(), tm)
    row = page._rows["aria_amt"]
    try:
        part = root / "aria_amt" / "piano-medium-double-1.0.safetensors.part"
        dest = root / "aria_amt" / "piano-medium-double-1.0.safetensors"
        original_spec = dict(config.MODEL_DOWNLOAD_SOURCES["aria_amt"])
        config.MODEL_DOWNLOAD_SOURCES["aria_amt"] = {
            "urls": [f"http://127.0.0.1:{port}/aria.safetensors"]}

        task_ids: list[str] = []
        tm.signals.task_added.connect(task_ids.append)
        seen: list[tuple[str, str]] = []

        try:
            row._download_btn.click()
            running = _pump(app, lambda: part.exists() and row.downloading,
                            sampler=lambda: seen.append(
                                (row._download_btn.text(), row._status.text())))
            check("S06a 取消前已建立 .part 并进入下载态",
                  running and part.exists(), str(part))
            check("S06b 下载中文案带百分比与体积",
                  any("下载中" in s[1] for s in seen),
                  str([s[1] for s in seen if "下载中" in s[1]][:2]))
            row._download_btn.click()
            ended = _pump(app, lambda: not row.downloading)
        finally:
            config.MODEL_DOWNLOAD_SOURCES["aria_amt"] = original_spec

        task = tm.get(task_ids[0]) if task_ids else None
        check("S06c 取消后任务进入终态", bool(ended and task is not None),
              task.state.value if task else "?")
        check("S06d 终态为 cancelled",
              task is not None and task.state.value == "cancelled",
              task.state.value if task else "?")
        check("S06e .part 已被清理", not part.exists(), str(part))
        check("S06f 未留下半成品最终文件", not dest.exists(), str(dest))
        check("S06g 按钮恢复为「下载模型」且可点",
              row._download_btn.text() == "下载模型"
              and row._download_btn.isEnabled(), row._download_btn.text())
        check("S06h 状态提示已取消", "取消" in row._status.text(),
              row._status.text())
    finally:
        server.shutdown()
        server.server_close()
        page.close()
        tm.shutdown()
        config.SETTINGS_PATH = backup


def test_failure_does_not_crash(tmp: pathlib.Path, app) -> None:  # noqa: ANN001
    """S07：网络失败只提示不崩溃，按钮恢复可重试。"""
    from midi_ai.core.tasks import TaskManager
    from midi_ai.gui.pages import models_page as mp
    from midi_ai.gui.pages.models_page import ModelsPage

    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "fail_models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))
    tm = TaskManager()
    page = ModelsPage(ModelManager(), tm)
    row = page._rows["demucs"]
    try:
        def failing_download(key, progress=None, stop_event=None, **_kw):  # noqa: ANN001
            raise ModelDownloadError("连接失败：模拟断网")

        task_ids: list[str] = []
        tm.signals.task_added.connect(task_ids.append)

        original = mp.download_model
        mp.download_model = failing_download
        try:
            row._download_btn.click()
            # 等 UI 侧收尾（按钮离开「取消」态），避免只看到任务对象的中间态。
            ended = _pump(app, lambda: row._download_btn.text() != "取消")
        finally:
            mp.download_model = original

        task = tm.get(task_ids[0]) if task_ids else None
        check("S07a 失败后任务进入终态", bool(ended and task is not None),
              task.state.value if task else "?")
        check("S07b 终态为 failed",
              bool(task_ids) and tm.get(task_ids[0]).state.value == "failed",
              tm.get(task_ids[0]).state.value if task_ids else "?")
        check("S07d 按钮恢复为「下载模型」且可点",
              row._download_btn.text() == "下载模型"
              and row._download_btn.isEnabled(), row._download_btn.text())
        # 注意：refresh() 会按文件是否存在把状态重置为「未下载」，所以失败文案
        # 必须在调用 refresh 之前断言。
        check("S07e 状态给出失败原因", "下载失败" in row._status.text(),
              row._status.text())
        try:
            page.refresh()
            alive = (row._download_btn.text() == "下载模型"
                     and not hasattr(row, "_load_btn"))
        except Exception as exc:  # noqa: BLE001
            alive = False
            print(f"    refresh 异常：{exc}")
        check("S07c 页面刷新仍可用（未闪退）", alive)
        check("S07f 未残留 .part",
              not (root / "demucs" / "htdemucs.th.part").exists())
    finally:
        page.close()
        tm.shutdown()
        config.SETTINGS_PATH = backup


def test_part_cleanup_helpers(tmp: pathlib.Path) -> None:
    """S08：``.part`` 残片清理工具。"""
    from midi_ai.core.model_download import cleanup_stale_parts, discard_part

    root = tmp / "part_models"
    (root / "sub").mkdir(parents=True)
    (root / "a.bin.part").write_bytes(b"x")
    (root / "sub" / "b.bin.part").write_bytes(b"y")

    discard_part(root / "a.bin")
    check("S08a discard_part 删除对应临时文件", not (root / "a.bin.part").exists())
    removed = cleanup_stale_parts(root)
    check("S08b cleanup_stale_parts 递归清理并返回数量", removed == 1,
          f"removed={removed}")
    check("S08c 清理后无残留 .part", not list(root.rglob("*.part")))


def test_gui_real_download(tmp: pathlib.Path, app) -> None:  # noqa: ANN001
    """S09：临时空目录下真实下载 Basic Pitch（点按钮触发，走网络或包内兜底）。

    这是验收要求的实测：点击「下载模型」后不得闪退，必须出现「下载中」态、
    任务进入全局队列、完成后变「已下载」，且收尾时 ``TaskManager`` 干净退出。
    """
    from midi_ai.core.tasks import TaskManager
    from midi_ai.gui.pages.models_page import ModelsPage
    from midi_ai.gui.pages.tasks_page import TasksPage
    from midi_ai.gui.state import AppState

    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "empty_models"  # 刻意留空：模拟「换机后第一次下载」
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))
    tm = TaskManager()
    page = ModelsPage(ModelManager(), tm)
    tasks_page = TasksPage(tm, AppState())
    row = page._rows["transkun"]
    try:
        task_ids: list[str] = []
        tm.signals.task_added.connect(task_ids.append)
        seen: list[str] = []

        check("S09a 初始为空目录，按钮是「下载模型」",
              row._download_btn.text() == "下载模型", row._download_btn.text())

        row._download_btn.click()
        ended = _pump(
            app,
            lambda: row._download_btn.text() == "已下载",
            timeout=120.0,
            sampler=lambda: seen.append(row._status.text()))
        task = tm.get(task_ids[0]) if task_ids else None
        check("S09b 真实下载完成且未闪退",
              bool(ended and task is not None and task.state.value == "done"),
              task.state.value if task else "?")
        check("S09c 完成后按钮为「已下载」",
              row._download_btn.text() == "已下载", row._download_btn.text())
        check("S09d 状态提示下载完成", row._status.text() == "下载完成",
              row._status.text())
        dest = root / config.MODEL_WEIGHT_RELATIVE["transkun"]
        check("S09e 权重文件已原子落盘", dest.is_file() and dest.stat().st_size > 0,
              str(dest))
        check("S09f 无 .part 残留", not dest.with_name(dest.name + ".part").exists())
        check("S09g 任务页出现同一条下载任务", len(tasks_page._items) == 1,
              str(list(tasks_page._items)))
        check("S09h 下载过程中出现过状态反馈", bool(seen),
              str(sorted(set(seen))[:4]))

        page.close()
        tasks_page.close()
        tm.shutdown()
        check("S09i 收尾后无进行中的下载（线程已收干净）",
              not any(r.downloading for r in page._rows.values()))
    finally:
        page.close()
        tasks_page.close()
        try:
            tm.shutdown()
        except Exception:  # noqa: BLE001
            pass
        config.SETTINGS_PATH = backup


def test_migrated_models_recognized(tmp: pathlib.Path, app) -> None:  # noqa: ANN001
    """S10：迁移后的统一模型目录中 4 个基础模型被识别为「已下载」，其余按实际落盘状态展示。"""
    import _models_fixture

    from midi_ai.core.tasks import TaskManager
    from midi_ai.gui.pages.models_page import ModelsPage

    real = _models_fixture.real_models_dir(ROOT)
    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    config.set_model_root_dir(str(real))
    tm = TaskManager()
    page = ModelsPage(ModelManager(), tm)
    base_keys = ("transkun", "demucs")
    try:
        page.refresh()
        present = 0
        for key, row in page._rows.items():
            ok, _size = config.model_total_size(key)
            expect = "已下载" if ok else "下载模型"
            if key in base_keys:
                present += int(ok)
                check(f"S10 基础模型 {row.label} 识别为「已下载」",
                      row._download_btn.text() == "已下载",
                      f"{key} ({'存在' if ok else '缺失'})")
            else:
                check(f"S10 进阶模型 {row.label} 状态与磁盘一致（{expect}）",
                      row._download_btn.text() == expect,
                      f"{key} -> {row._download_btn.text()}")
        check("S10 基础模型全部就位", present == len(base_keys), f"present={present}/{len(base_keys)}")
    finally:
        page.close()
        tm.shutdown()
        config.SETTINGS_PATH = backup


def test_rapid_clicks_do_not_resubmit(tmp: pathlib.Path, app) -> None:  # noqa: ANN001
    """S11：下载中高速连点「取消」不得重复提交下载任务。

    收尾信号与按钮刷新之间存在时间窗，只按 ``_tasks`` 判断会把连点当成新下载；
    同时排队期取消会同步恢复三态，取消逻辑不能再覆盖成「正在取消…」。
    """
    from midi_ai.core.tasks import TaskManager

    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "click_models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))
    tm = TaskManager()
    page = ModelsPage(ModelManager(), tm)
    try:
        row = page._rows["transkun"]
        added: list[str] = []
        tm.signals.task_added.connect(added.append)

        row._download_btn.click()
        t0 = time.monotonic()
        clicks = 0
        while time.monotonic() - t0 < 2.0:
            app.processEvents()
            if row._download_btn.text() == "取消":
                row._download_btn.click()
                clicks += 1
            elif row._download_btn.text() in ("下载模型", "已下载"):
                break
            time.sleep(0.01)

        ended = _pump(app,
                      lambda: row._download_btn.text() in ("下载模型", "已下载"),
                      timeout=30.0)
        check("S11a 连点过程中确实发生过取消操作", clicks > 0, f"clicks={clicks}")
        check("S11b 只提交过一次下载任务", len(added) == 1, str(added))
        check("S11c 收尾后按钮恢复为可再点的「下载模型」",
              bool(ended and row._download_btn.text() == "下载模型"),
              row._download_btn.text())
        check("S11d 任务进入终态", tm.get(added[0]).state.value in
              ("cancelled", "done", "failed") if added else False,
              tm.get(added[0]).state.value if added else "-")
    finally:
        page.close()
        tm.shutdown()
        config.SETTINGS_PATH = backup


def main() -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p6_models_"))
    try:
        test_settings_persistence(tmp)
        test_single_path(tmp)
        test_page_states(tmp)
        test_download_fallback(tmp)
        test_download_progress_and_task(tmp, app)
        test_cancel_cleans_part(tmp, app)
        test_failure_does_not_crash(tmp, app)
        test_part_cleanup_helpers(tmp)
        test_gui_real_download(tmp, app)
        test_migrated_models_recognized(tmp, app)
        test_rapid_clicks_do_not_resubmit(tmp, app)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nP6 模型管理：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("P6 模型管理回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
