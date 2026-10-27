"""TTY stdin 键盘后端：在无 X 显示（SSH 等）环境下替代 pynput。

操作者在 SSH 客户端侧的终端里直接敲键，本模块在 cbreak 模式下读取
原始按键并分发给各 Listener 回调，对外暴露与 pynput.keyboard 最小兼容
的接口（Key / KeyCode / Listener）。按键映射：

    空格   -> Key.space   成功 / 复位确认
    f / F  -> Key.shift   强制失败（替代左右 Shift，SSH 终端敲不出裸 Shift）
    t / T  -> KeyCode     提前停止采集（由 KeyboardSignalWrapper 保留 bootstrap）
    Esc    -> Key.esc     评估模式重置（train_hgdagger）
    其他可见字符 -> KeyCode(char)，如 1/2 暂停、恢复采集

多个 Listener 共享同一个读取线程与 termios 状态，最后一个 Listener
停止时恢复终端属性；cbreak 模式保留 ISIG，Ctrl-C 仍可正常中断程序。
"""

import atexit
import os
import select
import sys
import termios
import threading
import tty
from types import SimpleNamespace

IS_STDIN_KEYBOARD = True


class KeyCode:
    """pynput.KeyCode 的最小替身：普通字符键事件对象。"""

    __slots__ = ("char", "name")

    def __init__(self, char, name=None):
        self.char = char
        self.name = name

    def __eq__(self, other):
        return (
            isinstance(other, KeyCode)
            and self.char == other.char
            and self.name == other.name
        )

    def __hash__(self):
        return hash((KeyCode, self.char, self.name))

    def __repr__(self):
        return f"<KeyCode char={self.char!r} name={self.name!r}>"


Key = SimpleNamespace(
    space=KeyCode(None, "space"),
    shift=KeyCode(None, "shift"),
    shift_l=KeyCode(None, "shift_l"),
    shift_r=KeyCode(None, "shift_r"),
    esc=KeyCode(None, "esc"),
)


def decode_bytes(data):
    """把一段原始终端字节解码为按键事件列表，escape 序列整段丢弃。"""
    keys = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0x1B:  # Esc 或方向键/功能键 escape 序列
            j = i + 1
            if j < n and data[j] in (ord("["), ord("O")):
                j += 1
                while j < n and not (0x40 <= data[j] <= 0x7E):
                    j += 1
                if j < n:
                    j += 1  # 消费序列终止字节
                i = j
                continue
            keys.append(Key.esc)
            i += 1
        elif b == 0x20:
            keys.append(Key.space)
            i += 1
        elif b in (ord("f"), ord("F")):
            keys.append(Key.shift)
            i += 1
        elif 0x20 < b < 0x7F:
            keys.append(KeyCode(chr(b)))
            i += 1
        else:  # 控制字符与多字节高位字节：忽略
            i += 1
    return keys


class _StdinReader:
    """单例读取线程：管理 cbreak 终端并把按键分发给全部 Listener。

    stdin 不可用（非 TTY、无 fileno、管道 EOF）时退化为空转，保证任何
    环境下 import 与 Listener 构造都不会抛错。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._listeners = []
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._termios_backup = None

    def add(self, on_press, on_release):
        with self._lock:
            self._listeners.append((on_press, on_release))
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, daemon=True, name="stdin-keyboard"
                )
                self._thread.start()
        self._ready.wait()

    def remove(self, on_press, on_release):
        """注销一个 Listener；返回是否因此触发读取线程关闭。"""
        with self._lock:
            try:
                self._listeners.remove((on_press, on_release))
            except ValueError:
                pass
            shutdown = not self._listeners and self._thread is not None
        if shutdown:
            self._stop.set()
        return shutdown

    def join(self, timeout=None):
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _restore_terminal(self):
        if self._termios_backup is not None:
            try:
                # TCSANOW 立即生效：不等待输出排空，异常退出时也能可靠恢复
                termios.tcsetattr(
                    sys.stdin.fileno(), termios.TCSANOW, self._termios_backup
                )
            except (termios.error, ValueError, OSError):
                pass
            self._termios_backup = None

    def _run(self):
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, ValueError, OSError):
            fd = None
        if fd is not None:
            try:
                self._termios_backup = termios.tcgetattr(fd)
                tty.setcbreak(fd)  # 关闭行缓冲/回显，保留 ISIG（Ctrl-C 可用）
                atexit.register(self._restore_terminal)
            except termios.error:
                self._termios_backup = None
        self._ready.set()
        try:
            while fd is not None and not self._stop.is_set():
                try:
                    readable, _, _ = select.select([fd], [], [], 0.1)
                except (OSError, ValueError):
                    break
                if not readable:
                    continue
                try:
                    data = os.read(fd, 32)
                except OSError:
                    break
                if not data:  # EOF（管道/重定向输入）：停止读取，等 stop
                    break
                for key in decode_bytes(data):
                    self._dispatch(key)
        finally:
            self._stop.wait()
            self._restore_terminal()

    def _dispatch(self, key):
        with self._lock:
            listeners = list(self._listeners)
        for on_press, on_release in listeners:
            try:
                if on_press is not None:
                    on_press(key)
                if on_release is not None:
                    on_release(key)
            except Exception:  # 回调异常不允许杀死读取线程
                import traceback

                traceback.print_exc()


_reader_instance = None
_reader_lock = threading.Lock()


def _reader():
    global _reader_instance
    if _reader_instance is None:
        with _reader_lock:
            if _reader_instance is None:
                _reader_instance = _StdinReader()
    return _reader_instance


class Listener:
    """pynput.keyboard.Listener 的最小替身，面向 stdin 按键。

    注意：stdin 是字节流，没有真实的按下/释放两阶段，因此每个按键
    依次合成分发 on_press(key) 与 on_release(key)，等价于一次短按。
    """

    def __init__(self, on_press=None, on_release=None):
        self._on_press = on_press
        self._on_release = on_release
        self._started = False
        self._shutdown_by_self = False

    def start(self):
        if not self._started:
            _reader().add(self._on_press, self._on_release)
            self._started = True

    def wait(self):
        if not self._started:
            self.start()
        _reader()._ready.wait()

    def stop(self):
        if self._started:
            self._shutdown_by_self = _reader().remove(
                self._on_press, self._on_release
            )
            self._started = False

    def join(self, timeout=None):
        if self._shutdown_by_self:  # 仅在触发关闭后才需要等待线程退出
            _reader().join(timeout)


_STDIN_NOTICE_PRINTED = False


def select_keyboard_module():
    """选择键盘后端：默认 pynput；导入失败（无 X/未安装）退回 stdin。

    可用环境变量 HIL_SERL_KEYBOARD_BACKEND=stdin 强制使用 stdin 后端，
    适用于 pynput 可导入但按键发生在 SSH 客户端侧的场景。
    """
    global _STDIN_NOTICE_PRINTED
    backend = os.environ.get("HIL_SERL_KEYBOARD_BACKEND", "").strip().lower()
    if backend != "stdin":
        try:
            from pynput import keyboard

            return keyboard
        except Exception as e:
            print(f"[键盘] pynput 不可用（{e}），改用 stdin 终端按键后端。")
    if not _STDIN_NOTICE_PRINTED:
        _STDIN_NOTICE_PRINTED = True
        print(
            "[键盘] stdin 后端按键：空格=成功/复位确认；f=强制失败；"
            "1=暂停采集；2=恢复采集；Esc=评估重置。"
        )
    return sys.modules[__name__]
