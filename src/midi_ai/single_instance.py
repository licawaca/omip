"""应用级单实例守卫。

问题背景：``bootstrap\\launcher.cs`` 用命名互斥量保证「同一时刻只有一个启动器」，
但它拉起 ``pythonw.exe main.py`` 后立刻退出并在 ``finally`` 里释放互斥量，于是用户
再次双击桌面图标时会再起一个进程，出现两个主窗口。

本模块在 Python 侧补齐真正的应用级单实例：

* 首个实例用命名互斥量 ``APP_MUTEX_NAME`` 裁定归属——该互斥量同时供安装器 /
  卸载器判断「软件是否正在运行」（与 ``build\\installer.iss`` 的 ``AppMutex``
  同名），并由本进程一直持有到退出；
* 首个实例 ``QLocalServer.listen(SERVER_NAME)`` 收唤起请求，收到 ``ACTIVATE``
  后回执 ``ACTIVATED``，再执行「取消最小化 + raise + activateWindow」；
* 后续实例用客户端连上既有服务、投递 ``ACTIVATE`` 并等回执，然后立即静默退出，
  不创建任何窗口；
* 互斥量在但没有任何进程应答（崩溃残留）时 ``removeServer`` 清场后接管，
  保证软件一定打得开。

互斥量是本模块的主仲裁依据：Windows 允许同名命名管道存在多个监听者，
单靠 ``QLocalServer.listen`` 无法区分先后，因此不能只依赖它。
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable

from PySide6.QtCore import (
    QEventLoop,
    QIODevice,
    QObject,
    QTimer,
    Signal,
)
from PySide6.QtNetwork import QLocalServer, QLocalSocket

#: QLocalServer 固定服务名（改名即等于放弃旧版本的进程间识别）
SERVER_NAME = "MIDI_AI_Studio_SingleInstance_v1"

#: 供安装器 / 卸载器判定「软件是否正在运行」的命名互斥量
APP_MUTEX_NAME = r"Global\MIDI_AI_Studio_App_Running"

#: 第二实例发给首个实例的唤起指令
ACTIVATE_TOKEN = b"ACTIVATE"

#: 首个实例收到唤起后回执，用于区分「活着的实例」与「崩溃残留的僵死管道」
ACK_TOKEN = b"ACTIVATED"

_CONNECT_TIMEOUT_MS = 1200
_WRITE_TIMEOUT_MS = 600

_ERROR_ALREADY_EXISTS = 183  # winerror.ERROR_ALREADY_EXISTS

# use_last_error=True 必须显式指定：否则 CreateMutexW 的 GetLastError 语义
# 拿不到，无法区分「我新建了互斥量」与「别人已经持有同名互斥量」。
if sys.platform == "win32":
    from ctypes import wintypes as _wintypes  # noqa: PLC0415

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, _wintypes.BOOL, _wintypes.LPCWSTR]
    _kernel32.CreateMutexW.restype = ctypes.c_void_p
    _kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    _kernel32.CloseHandle.restype = _wintypes.BOOL
else:
    _kernel32 = None


# ----------------------------------------------------------------------
# 命名互斥量（句柄生命周期 = 进程生命周期，故意不关闭）
# ----------------------------------------------------------------------
def create_named_mutex(name: str) -> int | None:
    """创建命名互斥量，返回句柄；已存在时同样返回句柄。"""
    if sys.platform != "win32" or not name or _kernel32 is None:
        return None
    try:
        handle = _kernel32.CreateMutexW(None, False, name)
    except Exception:  # noqa: BLE001 - 不能因互斥量失败而拒绝启动
        return None
    return int(handle) if handle else None


def probe_mutex(name: str) -> tuple[str, int | None]:
    """探测并持有命名互斥量。

    返回 ``(status, handle)``：

    * ``("free", handle)``：名字此前无人持有，本进程已成为持有者；
    * ``("taken", None)``：已被别的进程持有（探测句柄已关闭，不泄漏）；
    * ``("unsupported", None)``：非 Windows 等无法使用互斥量的平台。

    句柄在 ``free`` 时故意不关闭——互斥量必须活到进程结束，否则安装器 /
    卸载器会误判「软件没在运行」，从而在文件被锁时静默跳过删除。
    """
    if sys.platform != "win32":
        return "unsupported", None
    assert _kernel32 is not None
    ctypes.set_last_error(0)
    try:
        handle = _kernel32.CreateMutexW(None, False, name)
        error = ctypes.get_last_error()
        if not handle:
            return "unsupported", None
        if error == _ERROR_ALREADY_EXISTS:
            _kernel32.CloseHandle(handle)
            return "taken", None
        return "free", int(handle)
    except Exception:  # noqa: BLE001 - 权限受限等情况退化为仅用套接字
        return "unsupported", None


def close_named_mutex(handle: int | None) -> None:
    """测试 / 显式回收用；正常退出由操作系统回收。"""
    if not handle or sys.platform != "win32" or _kernel32 is None:
        return
    try:
        _kernel32.CloseHandle(int(handle))
    except Exception:  # noqa: BLE001
        pass


class SingleInstanceGuard(QObject):
    """在本进程内裁定「是否首个实例」，并负责把唤起请求转交给既有窗口。"""

    #: 收到第二实例的 ACTIVATE 指令（由调用方接到窗口的置顶方法上）
    activated = Signal()

    def __init__(
        self,
        server_name: str = SERVER_NAME,
        on_activate: Callable[[], None] | None = None,
        *,
        mutex_name: str | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._server_name = server_name
        self._mutex_name = mutex_name if mutex_name is not None else APP_MUTEX_NAME
        self._server: QLocalServer | None = None
        self._mutex_handle: int | None = None
        self.is_first_instance = False
        if on_activate is not None:
            self.activated.connect(on_activate)

    # ------------------------------------------------------------------
    @property
    def server_name(self) -> str:
        return self._server_name

    @property
    def mutex_name(self) -> str:
        return self._mutex_name

    @property
    def mutex_handle(self) -> int | None:
        return self._mutex_handle

    # ------------------------------------------------------------------
    def start(self) -> bool:
        """裁定归属；返回 ``True`` 表示本进程是首个（唯一）实例。"""
        status, handle = probe_mutex(self._mutex_name)
        if status == "free":
            self._mutex_handle = handle
            if not self._listen_recovered():
                log.warning("单实例服务监听失败（service=%s）", self._server_name)
            self.is_first_instance = True
            return True

        if status == "taken":
            # 已有持有者：区分「明确无管道服务端（崩溃残留）」与「活实例初始化中/繁忙超时」
            outcome = self._send_activate_status()
            if outcome == "ack":
                self.is_first_instance = False
                return False
            if outcome == "timeout":
                # 首实例可能正构造主窗口尚未跑进事件循环：短等重试一次，若仍存在服务端则绝不双开
                if self._send_activate_status() == "ack":
                    self.is_first_instance = False
                    return False
                self.is_first_instance = False
                return False
            QLocalServer.removeServer(self._server_name)
            if self._mutex_handle is None:
                self._mutex_handle = create_named_mutex(self._mutex_name)
            self._listen_recovered()
            self.is_first_instance = True
            return True

        # unsupported（非 Windows 等）：退回依赖 QLocalServer 的独占性
        if self._listen():
            self.is_first_instance = True
            return True
        if self._send_activate():
            self.is_first_instance = False
            return False
        QLocalServer.removeServer(self._server_name)
        if self._listen():
            self.is_first_instance = True
            return True
        self.is_first_instance = False
        return False

    def stop(self) -> None:
        """释放服务名（测试 / 显式退出用）。互斥量句柄随进程结束自动释放。"""
        if self._server is not None:
            self._server.close()
            self._server = None
        if self._mutex_handle is not None:
            close_named_mutex(self._mutex_handle)
            self._mutex_handle = None

    # ------------------------------------------------------------------
    def _listen(self) -> bool:
        server = QLocalServer(self)
        if not server.listen(self._server_name):
            server.deleteLater()
            return False
        server.newConnection.connect(self._on_new_connection)
        self._server = server
        return True

    def _listen_recovered(self) -> bool:
        """先按原名监听；失败则清掉可能残留的死管道再来一次。"""
        if self._listen():
            return True
        QLocalServer.removeServer(self._server_name)
        return self._listen()

    def _on_new_connection(self) -> None:
        server = self._server
        if server is None:
            return
        while server.hasPendingConnections():
            socket = server.nextPendingConnection()
            if socket is None:
                continue
            buf = bytearray()
            socket.readyRead.connect(lambda s=socket, b=buf: self._read_socket(s, b))
            socket.disconnected.connect(socket.deleteLater)

    def _read_socket(self, socket: QLocalSocket, buf: bytearray | None = None) -> None:
        try:
            chunk = bytes(socket.readAll())
        except Exception:  # noqa: BLE001 - 对端异常断开，忽略
            chunk = b""
        if buf is not None:
            buf.extend(chunk)
            payload = bytes(buf)
        else:
            payload = chunk
        if ACTIVATE_TOKEN in payload:
            if buf is not None:
                buf.clear()
            self.activated.emit()
            # 回执让第二实例确认对面确实是活着的守卫进程，而不是崩溃残留管道
            try:
                socket.write(ACK_TOKEN)
                socket.flush()
            except Exception:  # noqa: BLE001 - 回执失败不影响唤起本身
                pass

    # ------------------------------------------------------------------
    def _send_activate_status(self) -> str:
        """向既有服务投递 ACTIVATE；返回 ``ack`` / ``no_server`` / ``timeout``。"""
        socket: QLocalSocket | None = None
        try:
            socket = QLocalSocket(self)
            socket.setServerName(self._server_name)
            socket.connectToServer(QIODevice.OpenModeFlag.ReadWrite)
            if not socket.waitForConnected(_CONNECT_TIMEOUT_MS):
                err = socket.error()
                socket.abort()
                if err in (
                    QLocalSocket.LocalSocketError.ServerNotFoundError,
                    QLocalSocket.LocalSocketError.ConnectionRefusedError,
                ):
                    return "no_server"
                return "timeout"

            recv_buf = bytearray()
            loop = QEventLoop(socket)
            timer = QTimer(socket)
            timer.setSingleShot(True)
            timer.timeout.connect(loop.quit)

            def _on_ready() -> None:
                try:
                    recv_buf.extend(bytes(socket.readAll()))
                except Exception:  # noqa: BLE001
                    pass
                if ACK_TOKEN in recv_buf:
                    loop.quit()

            socket.readyRead.connect(_on_ready)
            socket.errorOccurred.connect(lambda *_args: loop.quit())

            socket.write(ACTIVATE_TOKEN)
            socket.flush()

            if socket.bytesAvailable() > 0:
                _on_ready()
            if ACK_TOKEN not in recv_buf:
                timer.start(_CONNECT_TIMEOUT_MS)
                loop.exec()
                timer.stop()

            if socket.bytesAvailable() > 0:
                _on_ready()
            if ACK_TOKEN not in recv_buf:
                return "timeout"
            socket.disconnectFromServer()
            socket.waitForDisconnected(_WRITE_TIMEOUT_MS)
            return "ack"
        except Exception:  # noqa: BLE001
            return "no_server"
        finally:
            if socket is not None:
                socket.deleteLater()

    def _send_activate(self) -> bool:
        """第二实例：连上既有服务并投递 ACTIVATE，等回执。"""
        return self._send_activate_status() == "ack"


# ----------------------------------------------------------------------
# 第二实例的「已在运行」提示（单次弹出）
# ----------------------------------------------------------------------
#: 提示标题 / 文案（独立常量，便于自动化测试断言）
ALREADY_RUNNING_TITLE = "omip"
ALREADY_RUNNING_TEXT = "omip 已在运行中，已为您切换到当前窗口。"

#: 测试注入的提示框构造器：``factory(title, text) -> None``；None 走真实 QMessageBox
_ALREADY_RUNNING_FACTORY: Callable[[str, str], None] | None = None


def set_already_running_factory(factory: Callable[[str, str], None] | None) -> None:
    """注入「已在运行」提示（自动化测试用；传 None 恢复真实弹窗）。"""
    global _ALREADY_RUNNING_FACTORY
    _ALREADY_RUNNING_FACTORY = factory


def notify_already_running(parent=None) -> None:
    """第二实例退出前单次提示「已切换到既有窗口」。

    调用顺序必须是：先 ``SingleInstanceGuard.start()`` 发出 ``ACTIVATE`` 唤起既有
    主窗口，再调用本函数弹提示，最后进程退出——全程只弹一次。
    offscreen / minimal 下改非模态打开，避免自动化流程被模态框挂住。
    """
    if _ALREADY_RUNNING_FACTORY is not None:
        _ALREADY_RUNNING_FACTORY(ALREADY_RUNNING_TITLE, ALREADY_RUNNING_TEXT)
        return
    from PySide6.QtCore import Qt  # noqa: PLC0415
    from PySide6.QtWidgets import QMessageBox  # noqa: PLC0415

    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle(ALREADY_RUNNING_TITLE)
    box.setText(ALREADY_RUNNING_TEXT)
    yes = box.addButton("确定", QMessageBox.ButtonRole.AcceptRole)
    box.setDefaultButton(yes)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal"):
        box.open()
    else:
        box.exec()
