"""
Custom robot environment using WebSocket communication.
- Port 8765: Read state/observations (JSON + base64 images)
- Port 8000: Send actions (msgpack + numpy)

Replaces FrankaEnv/InterbotixEnv for joint-angle-controlled robots.
"""

import base64
import copy
import json
import os
import time
import threading
import queue
from collections import deque
from urllib.parse import urlparse

import cv2
import gymnasium as gym
import numpy as np
import websockets.sync.client
import websockets.sync.server

from serl_launcher.utils.gripper_utils import (
    GripperCommandTracker,
    discretize_gripper_command,
)

try:
    import msgpack
except ImportError:
    msgpack = None
    import msgpack_numpy

##############################################################################
# Image Displayer (reused from original)
##############################################################################


class ImageDisplayer(threading.Thread):
    def __init__(self, queue, name="Robot Cam"):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True
        self.name = name

    def run(self):
        while True:
            img_array = self.queue.get()
            if img_array is None:
                break
            frame = np.concatenate(
                [cv2.resize(v, (128, 128)) for v in img_array.values()], axis=1
            )
            cv2.imshow(self.name, frame)
            cv2.waitKey(1)


##############################################################################
# Custom Robot Environment
##############################################################################


class CustomRobotEnv(gym.Env):
    """
    WebSocket-based robot environment for joint angle control.

    Communication:
    - ws://host:8765 — read state (JSON, images as base64)
    - ws://host:8000 — send actions (msgpack with a plain numeric list)
    """

    def __init__(
        self,
        hz=10,
        fake_env=False,
        save_video=False,
        config=None,
    ):
        self.config = config
        self.hz = hz
        self.save_video = save_video
        self.max_episode_length = config.MAX_EPISODE_LENGTH
        self.display_image = config.DISPLAY_IMAGE

        # Camera mapping: env_key → server_key
        self.camera_mapping = config.CAMERA_MAPPING

        # WS endpoints
        self.state_url = config.STATE_URL  # ws://host:8765
        self.action_url = config.ACTION_URL  # ws://host:8000
        self.ws_mode = getattr(config, "WS_MODE", "client").lower()

        # State
        self.curr_path_length = 0
        self.q_reset = np.zeros(7, dtype=np.float64)
        self._last_valid_images = {}
        self._camera_warning_last = {}
        self.camera_ready_timeout = getattr(config, "CAMERA_READY_TIMEOUT", 5.0)
        self.camera_ready_consecutive = getattr(config, "CAMERA_READY_CONSECUTIVE", 2)
        self.camera_frame_retry_timeout = getattr(config, "CAMERA_FRAME_RETRY_TIMEOUT", 2.0)
        self.ws_retry_delay = getattr(config, "WS_RETRY_DELAY", 0.2)
        self.ws_retry_log_interval = getattr(config, "WS_RETRY_LOG_INTERVAL", 2.0)
        self.ws_action_retry_on_disconnect = getattr(
            config, "WS_ACTION_RETRY_ON_DISCONNECT", True
        )
        self.diagnostic_console_log_enabled = getattr(
            config, "DIAGNOSTIC_CONSOLE_LOG_ENABLED", True
        )
        # 只有机械臂前 6 维是连续关节增量；夹爪维是离散目标指令。
        configured_action_scale = np.asarray(
            getattr(config, "ACTION_SCALE", [0.1] * 6), dtype=np.float64
        ).reshape(-1)
        if configured_action_scale.size < 6:
            raise ValueError("ACTION_SCALE must provide six arm-joint scales")
        self.action_scale = configured_action_scale[:6]

        # 关节空间立方体限制：两个对角顶点（6 维关节旋转角，弧度）
        self.joint_space_low = np.asarray(
            getattr(config, "JOINT_SPACE_LOW", [-3.14] * 6), dtype=np.float64
        )
        self.joint_space_high = np.asarray(
            getattr(config, "JOINT_SPACE_HIGH", [3.14] * 6), dtype=np.float64
        )
        self.joint_space_clip_enabled = getattr(
            config, "JOINT_SPACE_CLIP_ENABLED", True
        )
        # 最近一次从 8765 读到的真实关节角，供 step() 越界预测/裁剪使用
        self.curr_joint_positions = None

        # 最近一次 _read_state() 的完整返回内容（缓存）。
        # WSHumanIntervention 复用它来判断 follow_mode/mark，避免每步多发一次 get。
        self.last_state = None
        self.reuse_state_for_follow_mode = getattr(
            config, "REUSE_STATE_FOR_FOLLOW_MODE", True
        )

        # ─── 控制周期相关 ───
        # 发出动作后等待机器人执行的小延时（秒）。原实现是补齐到 1/hz（约 85ms 空等），
        # 但机器人端实测 send→state 往返仅十几毫秒，故只保留一个短延时。
        self.action_settle_delay = getattr(config, "ACTION_SETTLE_DELAY", 0.025)
        # 周期守卫：把每步末尾补齐到 1/control_hz，保证 Δt 恒定。
        # 与 action_settle_delay 分工明确：
        #   settle 在「发出动作之后」等机器人执行完，位置固定在 send 与 read 之间；
        #   守卫在「一步全部结束后」补齐剩余时间，慢步不额外惩罚、快步不抢跑。
        # 为什么必须有：实测周期 p10=40ms / p90=190ms（CV≈1.0），同一个 joint_delta
        # 在不同 Δt 下产生的状态变化差 4.7 倍，转移函数不平稳会直接损害 critic 学习。
        self.control_hz = getattr(config, "CONTROL_HZ", None) or hz
        self.enforce_control_period = getattr(config, "ENFORCE_CONTROL_PERIOD", True)
        self._period_deadline = None
        # 每隔多少步打印一次实测控制频率与分段耗时（<=0 关闭）
        self.rate_log_interval = getattr(config, "RATE_LOG_INTERVAL", 50)
        self._rate_window = deque(maxlen=200)   # 相邻两步的周期（秒）
        self._seg_window = deque(maxlen=200)    # 分段耗时字典
        self._detail_window = deque(maxlen=200)  # read 细分与载荷大小
        self._last_step_end = None
        self._rate_step_count = 0
        # _read_state 最近一次的细分：recv（网络传输）/ parse（json.loads）/ 载荷 KB。
        # JPEG 生效后 payload_kb 应从 100+ 降到 20 左右，可据此确认改造是否落地。
        self._last_read_detail = {"recv": 0.0, "parse": 0.0, "payload_kb": 0.0}

        # 分段耗时明细落盘（每步一行 CSV，便于事后看尖峰分布）
        self._timing_log_file = None
        self.timing_log_path = None
        if not fake_env and getattr(config, "TIMING_LOG_ENABLED", True):
            try:
                log_dir = getattr(config, "TIMING_LOG_DIR", "timing_logs")
                os.makedirs(log_dir, exist_ok=True)
                self.timing_log_path = os.path.join(
                    log_dir, f"env_rate_{time.strftime('%Y%m%d_%H%M%S')}.csv"
                )
                # buffering=1 行缓冲，进程异常退出也不丢已写行
                self._timing_log_file = open(
                    self.timing_log_path, "a", buffering=1, encoding="utf-8"
                )
                self._timing_log_file.write(
                    "wall_time,path_len,period_ms,pre_ms,send_ms,"
                    "settle_ms,read_ms,obs_ms,guard_ms,env_total_ms,"
                    "recv_ms,parse_ms,payload_kb\n"
                )
                if self.diagnostic_console_log_enabled:
                    print(f"[RATE] 分段耗时明细写入 {self.timing_log_path}")
            except Exception as e:
                if self.diagnostic_console_log_enabled:
                    print(f"[RATE] 无法创建耗时日志文件，仅控制台输出: {e}")
                self._timing_log_file = None

        # Action space: 7-dim (6 joint deltas + 1 gripper)
        self.action_space = gym.spaces.Box(
            low=np.ones(7, dtype=np.float32) * -1,
            high=np.ones(7, dtype=np.float32),
        )

        # Observation space
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "joint_pose": gym.spaces.Box(-np.inf, np.inf, shape=(7,)),
                        "joint_vel": gym.spaces.Box(-np.inf, np.inf, shape=(7,)),
                        "joint_effort": gym.spaces.Box(-np.inf, np.inf, shape=(7,)),
                        # 实机返回值约为 -0.2～1.4，并不是归一化到 [-1, 1]。
                        "gripper_pose": gym.spaces.Box(-np.inf, np.inf, shape=(1,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {
                        key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8)
                        for key in self.camera_mapping.keys()
                    }
                ),
            }
        )

        self.ws_state = None
        self.ws_action = None
        self._ws_lock = threading.RLock()
        self._ws_connected = threading.Condition(self._ws_lock)
        self._ws_stop = threading.Event()
        self._ws_servers = {}
        self._ws_server_threads = {}

        if fake_env:
            return

        # Connect WebSocket
        self._connect()

        # Video recording
        if self.save_video:
            self.recording_frames = []

        # Image display
        if self.display_image:
            self.img_queue = queue.Queue()
            self.displayer = ImageDisplayer(self.img_queue)
            self.displayer.start()

        print(
            f"[CustomRobotEnv] Initialized ({self.ws_mode}). "
            f"State: {self.state_url}, Action: {self.action_url}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # WebSocket Connection
    # ─────────────────────────────────────────────────────────────────────────

    def _connect(self):
        """Establish WebSocket connections to state and action servers."""
        if self.ws_mode == "server":
            self._start_ws_server("state", self.state_url)
            self._start_ws_server("action", self.action_url)
            return

        try:
            self.ws_state = self._connect_ws(self.state_url)
            print(f"[CustomRobotEnv] Connected to state server: {self.state_url}")
        except Exception as e:
            print(f"[CustomRobotEnv] Failed to connect state server: {e}")
            self.ws_state = None

        try:
            self.ws_action = self._connect_ws(self.action_url)
            print(f"[CustomRobotEnv] Connected to action server: {self.action_url}")
        except Exception as e:
            print(f"[CustomRobotEnv] Failed to connect action server: {e}")
            self.ws_action = None

    def _connect_ws(self, url: str):
        try:
            return websockets.sync.client.connect(
                url, compression=None, max_size=None, proxy=None
            )
        except TypeError:
            return websockets.sync.client.connect(
                url, compression=None, max_size=None
            )

    def _parse_ws_bind(self, url: str):
        parsed = urlparse(url)
        if parsed.scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket URL: {url}")
        if parsed.port is None:
            raise ValueError(f"WebSocket URL must include a port: {url}")
        return parsed.hostname or "0.0.0.0", parsed.port

    def _start_ws_server(self, kind: str, url: str):
        host, port = self._parse_ws_bind(url)
        server = websockets.sync.server.serve(
            lambda ws: self._accept_ws_connection(kind, ws),
            host,
            port,
            compression=None,
            max_size=None,
        )
        thread = threading.Thread(
            target=server.serve_forever,
            name=f"CustomRobotEnv-{kind}-ws-server",
            daemon=True,
        )
        self._ws_servers[kind] = server
        self._ws_server_threads[kind] = thread
        thread.start()
        print(f"[CustomRobotEnv] Listening for {kind} client on ws://{host}:{port}")

    def _accept_ws_connection(self, kind: str, ws):
        attr = f"ws_{kind}"
        with self._ws_connected:
            old_ws = getattr(self, attr, None)
            if old_ws is not None and old_ws is not ws:
                try:
                    old_ws.close()
                except Exception:
                    pass
            setattr(self, attr, ws)
            self._ws_connected.notify_all()

        print(f"[CustomRobotEnv] {kind} client connected: {ws.remote_address}")
        try:
            while not self._ws_stop.wait(0.2):
                with self._ws_lock:
                    if getattr(self, attr, None) is not ws:
                        break
        finally:
            with self._ws_connected:
                if getattr(self, attr, None) is ws:
                    setattr(self, attr, None)
                    self._ws_connected.notify_all()
            try:
                ws.close()
            except Exception:
                pass
            print(f"[CustomRobotEnv] {kind} client disconnected")

    def _drop_ws_connection(self, kind: str):
        attr = f"ws_{kind}"
        with self._ws_connected:
            ws = getattr(self, attr, None)
            setattr(self, attr, None)
            self._ws_connected.notify_all()
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _wait_for_ws_connection(self, kind: str):
        attr = f"ws_{kind}"
        last_log = 0.0
        with self._ws_connected:
            while getattr(self, attr, None) is None:
                if self._ws_stop.is_set():
                    raise RuntimeError(f"{kind} WebSocket server is closed")
                now = time.time()
                if now - last_log >= 5.0:
                    print(f"[CustomRobotEnv] Waiting for {kind} WebSocket client...")
                    last_log = now
                self._ws_connected.wait(timeout=1.0)
            return getattr(self, attr)

    def _ensure_state_connection(self):
        """Reconnect state WS if disconnected."""
        if self.ws_mode == "server":
            return self._wait_for_ws_connection("state")

        if self.ws_state is None:
            try:
                self.ws_state = self._connect_ws(self.state_url)
            except Exception as e:
                print(f"[CustomRobotEnv] State reconnect failed: {e}")
        return self.ws_state

    def _ensure_action_connection(self):
        """Reconnect action WS if disconnected."""
        if self.ws_mode == "server":
            return self._wait_for_ws_connection("action")

        if self.ws_action is None:
            try:
                self.ws_action = self._connect_ws(self.action_url)
            except Exception as e:
                print(f"[CustomRobotEnv] Action reconnect failed: {e}")
        return self.ws_action

    def _log_ws_retry(self, kind: str, exc: Exception, last_log: float) -> float:
        now = time.time()
        if now - last_log >= self.ws_retry_log_interval:
            print(
                f"[CustomRobotEnv] {kind} WebSocket I/O failed: {exc}; "
                "waiting for reconnect"
            )
            return now
        return last_log

    # ─────────────────────────────────────────────────────────────────────────
    # Data I/O
    # ─────────────────────────────────────────────────────────────────────────

    def _read_state(self) -> dict:
        """Read full state from 8765 port (JSON + base64 images)."""
        last_log = 0.0
        while True:
            ws_state = self._ensure_state_connection()
            try:
                ws_state.send("get")
                _t_recv_start = time.time()
                raw = ws_state.recv()
                _t_recv_end = time.time()
                data = json.loads(raw)
                _t_parse_end = time.time()
                # 拆开 read 的两段成本：recv 是网络传输+对端组包，parse 是 json.loads。
                # 载荷体积直接决定这两段，是判断 JPEG 改造是否生效的关键指标。
                self._last_read_detail = {
                    "recv": _t_recv_end - _t_recv_start,
                    "parse": _t_parse_end - _t_recv_end,
                    "payload_kb": len(raw) / 1024.0,
                }
                # 缓存最新状态，供 WSHumanIntervention 复用（省掉一次 get 往返）
                self.last_state = data
                return data
            except Exception as e:
                last_log = self._log_ws_retry("State", e, last_log)
                self._drop_ws_connection("state")
                time.sleep(self.ws_retry_delay)

    def _send_action(self, action: np.ndarray):
        """Send action to 8000 port as msgpack binary."""
        action_f64 = action.astype(np.float64)
        # Send a plain list so the robot-side server can parse it without
        # depending on a specific third-party msgpack_numpy ndarray format.
        msg = {"action": action_f64.tolist()}
        if msgpack is not None:
            payload = msgpack.packb(msg, use_bin_type=True)
        else:
            payload = msgpack_numpy.Packer().pack(msg)

        last_log = 0.0
        while True:
            ws_action = self._ensure_action_connection()
            try:
                ws_action.send(payload)
                # Read response to clear buffer (synchronous protocol)
                return ws_action.recv()
            except Exception as e:
                self._drop_ws_connection("action")
                if not self.ws_action_retry_on_disconnect:
                    print(f"[CustomRobotEnv] Action send error: {e}")
                    raise
                last_log = self._log_ws_retry("Action", e, last_log)
                time.sleep(self.ws_retry_delay)

    def _decode_image(self, b64_str: str, size: int = 128):
        """Decode base64 string to (size, size, 3) uint8 numpy array."""
        try:
            raw = base64.b64decode(b64_str)
        except Exception:
            return None

        arr = np.frombuffer(raw, dtype=np.uint8)
        # Handle different possible shapes
        if arr.size == size * size * 3:
            return arr.reshape(size, size, 3)

        # Try to decode as JPEG/PNG
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.resize(img, (size, size))
            return img[..., ::-1]  # BGR to RGB

        return None

    def _warn_camera(self, key: str, message: str, interval: float = 2.0):
        now = time.time()
        last = self._camera_warning_last.get(key, 0.0)
        if now - last >= interval:
            self._camera_warning_last[key] = now
            print(message)

    def _image_from_payload(self, img_data, size: int = 128):
        if isinstance(img_data, str):
            if (img_data.startswith("/") or img_data.startswith(".")) and os.path.exists(img_data):
                try:
                    img = np.load(img_data)
                except Exception:
                    return None
                if img.shape[:2] != (size, size):
                    img = cv2.resize(img, (size, size))
                return img.astype(np.uint8)
            return self._decode_image(img_data, size=size)

        if isinstance(img_data, np.ndarray):
            img = img_data.astype(np.uint8)
            if img.shape[:2] != (size, size):
                img = cv2.resize(img, (size, size))
            return img

        return None

    def _camera_payload_ready(self, raw_images: dict, server_key: str) -> bool:
        if server_key not in raw_images:
            return False
        img = self._image_from_payload(raw_images[server_key])
        return img is not None and img.size > 0 and int(img.max()) > 0

    def _camera_payload_status(self, raw_images: dict, server_key: str) -> str:
        if server_key not in raw_images:
            return "MISSING"
        payload = raw_images[server_key]
        img = self._image_from_payload(payload)
        payload_desc = type(payload).__name__
        if isinstance(payload, str):
            payload_desc += f"(len={len(payload)})"
        if img is None:
            return f"{payload_desc} decode_failed"
        return (
            f"{payload_desc} shape={img.shape} max={int(img.max())} "
            f"mean={float(img.mean()):.1f}"
        )

    def _read_state_until_cameras_ready(self, timeout: float = None, consecutive: int = 2) -> dict:
        if timeout is None:
            timeout = self.camera_ready_timeout
        deadline = time.time() + timeout
        ready_count = 0
        last_data = None
        last_ready_data = None
        last_ready_statuses = None
        while time.time() < deadline:
            data = self._read_state()
            last_data = data
            raw_images = data.get("images", {})
            ready = all(
                self._camera_payload_ready(raw_images, server_key)
                for server_key in self.camera_mapping.values()
            )
            if ready:
                ready_count += 1
                last_ready_data = data
                last_ready_statuses = {
                    server_key: self._camera_payload_status(raw_images, server_key)
                    for server_key in self.camera_mapping.values()
                }
                if ready_count >= consecutive:
                    return data
            else:
                ready_count = 0
            time.sleep(0.05)

        if last_ready_data is not None:
            print(
                "[CAM WARN] Camera warmup saw valid frames but not enough "
                f"consecutive frames ({ready_count}/{consecutive}); "
                f"using last valid frame: {last_ready_statuses}"
            )
            return last_ready_data

        raw_images = (last_data or {}).get("images", {})
        available = list(raw_images.keys())
        statuses = {
            server_key: self._camera_payload_status(raw_images, server_key)
            for server_key in self.camera_mapping.values()
        }
        raise RuntimeError(
            "Camera warmup timed out without non-black frames; "
            f"available={available}, required={list(self.camera_mapping.values())}, "
            f"status={statuses}"
        )

    def _wait_for_valid_camera_image(self, server_key: str):
        deadline = time.time() + self.camera_frame_retry_timeout
        while time.time() < deadline:
            data = self._read_state()
            raw_images = data.get("images", {})
            if server_key in raw_images:
                img = self._image_from_payload(raw_images[server_key])
                if img is not None and img.size > 0 and int(img.max()) > 0:
                    return img.astype(np.uint8)
            time.sleep(0.02)
        return None

    def _valid_or_last_image(self, env_key: str, server_key: str, img, reason: str):
        if img is not None and img.size > 0 and int(img.max()) > 0:
            img = img.astype(np.uint8)
            self._last_valid_images[env_key] = img.copy()
            return img

        last = self._last_valid_images.get(env_key)
        if last is not None:
            self._warn_camera(
                env_key,
                f"[CAM WARN] '{server_key}' {reason}; using last valid frame",
            )
            return last.copy()

        replacement = self._wait_for_valid_camera_image(server_key)
        if replacement is not None:
            self._last_valid_images[env_key] = replacement.copy()
            self._warn_camera(
                env_key,
                f"[CAM WARN] '{server_key}' {reason}; fetched replacement frame",
            )
            return replacement

        raise RuntimeError(
            f"Camera '{server_key}' produced no valid frame and no previous "
            f"frame exists; refusing to return a black observation ({reason})"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Observation Construction
    # ─────────────────────────────────────────────────────────────────────────

    def _construct_obs(self, data: dict) -> dict:
        """
        Construct observation dict from raw 8765 WebSocket data.

        Mapping:
        - state.joint_positions (7) → joint_pose (7) (relative to reset)
        - state.joint_vel (7) → joint_vel (7)
        - joints.wx250s.joint_efforts (7) → joint_effort (7)
        - state.gripper_pose (1) → gripper_pose (1)
        - images.{server_key} → images.{env_key}
        """
        state = data["state"]

        # Joint positions — relative to reset
        joint_positions = np.array(state["joint_positions"], dtype=np.float64)
        # 缓存最新真实关节角，供 step() 关节空间越界裁剪使用
        self.curr_joint_positions = joint_positions.copy()
        joint_pose = joint_positions - self.q_reset

        # Joint velocities
        joint_vel = np.array(state["joint_vel"], dtype=np.float64)

        # Joint efforts — from nested joints dict
        joints_data = data.get("joints", {})
        # Find the first robot's joint efforts
        joint_effort = np.zeros(7, dtype=np.float64)
        for robot_name, robot_data in joints_data.items():
            if "joint_efforts" in robot_data:
                joint_effort = np.array(robot_data["joint_efforts"], dtype=np.float64)
                break

        # Gripper pose
        gripper_pose = np.array(state["gripper_pose"], dtype=np.float64).reshape(1)

        state_obs = {
            "joint_pose": joint_pose,
            "joint_vel": joint_vel,
            "joint_effort": joint_effort,
            "gripper_pose": gripper_pose,
        }

        # Images
        images = {}
        raw_images = data.get("images", {})
        display_images = {}

        for env_key, server_key in self.camera_mapping.items():
            if server_key in raw_images:
                img_data = raw_images[server_key]
                img = self._image_from_payload(img_data)
                if img is None:
                    reason = f"decode failed from {type(img_data).__name__}"
                elif int(img.max()) == 0:
                    if isinstance(img_data, str):
                        reason = f"decoded BLACK (b64 len={len(img_data)})"
                    else:
                        reason = f"BLACK frame (shape={img.shape})"
                else:
                    reason = ""
                img = self._valid_or_last_image(env_key, server_key, img, reason)
                images[env_key] = img
                display_images[env_key] = img
            else:
                img = self._valid_or_last_image(
                    env_key,
                    server_key,
                    None,
                    f"MISSING from server (available: {list(raw_images.keys())})",
                )
                images[env_key] = img
                display_images[env_key] = img

        # Display images
        if self.display_image and display_images:
            self.img_queue.put(display_images)

        # Save video frames
        if self.save_video and display_images:
            self.recording_frames.append(copy.deepcopy(display_images))

        return {"state": state_obs, "images": images}

    # ─────────────────────────────────────────────────────────────────────────
    # Control Rate Monitoring
    # ─────────────────────────────────────────────────────────────────────────

    def _guard_period(self) -> float:
        """
        把当前步补齐到 1/control_hz，返回实际睡眠秒数。

        用「绝对截止时刻递推」而不是「睡 target - 已耗时」：
        后者每步都以「当前时刻」为基准，测量误差会逐步累加；
        前者锚在绝对时间轴上，正常步的 Δt 精确等于 target。

        落后保护：若某步超时（如桥接侧那种 150ms 周期性卡顿），**不追赶**，
        直接以当前时刻重新锚定。因为追赶会在慢步之后制造一个过短的步
        （回放实测数据时 p10 会降到 61ms），而那正是我们要消灭的抖动。
        取舍：长期均频会略低于 target，但每个 Δt 要么等于 target、要么更长，
        永不会更短——对 critic 学习而言这比均频精确重要得多。
        """
        if not self.enforce_control_period or self.control_hz <= 0:
            return 0.0
        target = 1.0 / self.control_hz
        now = time.time()
        if self._period_deadline is None:
            # 首步只锚定不睡。必须锚在 now 而不是 now + target：
            # 下一步会先 += target，锚在 now + target 会多等一个整周期。
            self._period_deadline = now
            return 0.0
        self._period_deadline += target
        remaining = self._period_deadline - now
        if remaining > 0:
            time.sleep(remaining)
            return remaining
        # 已超时：丢弃欠账，以当前时刻重锚，下一步重新押满一个完整周期。
        self._period_deadline = now
        return 0.0

    def _record_step_timing(self, segments: dict, step_end: float, detail: dict = None):
        """
        记录一步的分段耗时与相邻两步周期，并定期打印实测控制频率。

        segments: {"pre": 秒, "send": 秒, "settle": 秒, "read": 秒, "obs": 秒, "guard": 秒}
                  pre    = 进入 step 到真正发出动作之前（clip + 关节越界裁剪）
                  send   = _send_action 的同步往返
                  settle = 发出动作后的小延时
                  read   = _read_state 的 get 往返（含 recv + json.loads）
                  obs    = 图像解码 + 构造观测
                  guard  = 末尾补齐到 1/control_hz 的睡眠（余量指标，越大越健康）
                  这几项互斥，求和即 env 内部耗时。
                  注意 wrapper 外的策略推理/落盘耗时不在 env 内部，
                  但会体现在"周期"里（周期 = 相邻两步 step 结束时刻之差）。

        detail:   {"recv": 秒, "parse": 秒, "payload_kb": KB}
                  read 的内部细分，与 segments 重叠，故单独统计不计入 env 总和。
        """
        if self._last_step_end is not None:
            self._rate_window.append(step_end - self._last_step_end)
            _period = step_end - self._last_step_end
        else:
            _period = float("nan")
        self._last_step_end = step_end
        self._seg_window.append(segments)
        detail = detail or {"recv": 0.0, "parse": 0.0, "payload_kb": 0.0}
        self._detail_window.append(detail)
        self._rate_step_count += 1

        # 每步写一行明细
        if self._timing_log_file is not None:
            try:
                _env_total = sum(segments.values())
                self._timing_log_file.write(
                    f"{step_end:.3f},{self.curr_path_length},"
                    f"{_period * 1000:.2f},"
                    f"{segments.get('pre', 0.0) * 1000:.2f},"
                    f"{segments.get('send', 0.0) * 1000:.2f},"
                    f"{segments.get('settle', 0.0) * 1000:.2f},"
                    f"{segments.get('read', 0.0) * 1000:.2f},"
                    f"{segments.get('obs', 0.0) * 1000:.2f},"
                    f"{segments.get('guard', 0.0) * 1000:.2f},"
                    f"{_env_total * 1000:.2f},"
                    f"{detail.get('recv', 0.0) * 1000:.2f},"
                    f"{detail.get('parse', 0.0) * 1000:.2f},"
                    f"{detail.get('payload_kb', 0.0):.1f}\n"
                )
            except Exception:
                pass  # 日志写入失败不影响训练

        if not self.diagnostic_console_log_enabled or self.rate_log_interval <= 0:
            return
        if self._rate_step_count % self.rate_log_interval != 0:
            return
        if not self._rate_window:
            return

        periods = list(self._rate_window)
        mean_period = sum(periods) / len(periods)
        segs = list(self._seg_window)
        mean_seg = {
            k: sum(s.get(k, 0.0) for s in segs) / len(segs) for k in segs[-1].keys()
        }
        env_total = sum(mean_seg.values())
        dets = list(self._detail_window)
        n_det = max(len(dets), 1)
        mean_recv = sum(d.get("recv", 0.0) for d in dets) / n_det
        mean_parse = sum(d.get("parse", 0.0) for d in dets) / n_det
        mean_kb = sum(d.get("payload_kb", 0.0) for d in dets) / n_det
        print(
            f"[RATE] 实测控制频率 {1.0 / mean_period:.2f} Hz "
            f"(周期均值 {mean_period * 1000:.1f} ms, "
            f"最快 {min(periods) * 1000:.1f} / 最慢 {max(periods) * 1000:.1f}) | "
            f"env 内部 {env_total * 1000:.1f} ms ["
            + ", ".join(f"{k}={v * 1000:.1f}" for k, v in mean_seg.items())
            + f"] | read 细分 recv={mean_recv * 1000:.1f} "
            f"parse={mean_parse * 1000:.1f} 载荷={mean_kb:.1f}KB"
            f" | env 外部(推理/落盘) "
            f"{max(mean_period - env_total, 0.0) * 1000:.1f} ms"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Gym Interface
    # ─────────────────────────────────────────────────────────────────────────

    def step(self, action: np.ndarray) -> tuple:
        """
        Active step: send action to robot (8000), then observe result (8765).

        Args:
            action: (7,) array — [6 joint angle deltas, 1 gripper command]
        """
        start_time = time.time()  # 仅保留供调试参考；周期统计用 _record_step_timing
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # DEBUG: first 5 steps use known-good small action to test communication
        # if self.curr_path_length < 5:
        #     test_action = np.array([0.02, 0.02, 0.02, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        #     print(f"[DEBUG] Step {self.curr_path_length}: sending TEST action {test_action}")
        #     self._send_action(test_action)
        # else:
        #     # Send action to robot
        #     self._send_action(action)

        # 前 6 维乘 scale 还原为真实关节 delta；第 7 维是夹爪 DQN
        # 的离散目标指令，必须以精确 {-1, 0, 1} 原样发送。
        robot_action = np.empty(7, dtype=np.float64)
        robot_action[:6] = action[:6] * self.action_scale
        robot_action[6] = discretize_gripper_command(action[6])
        # 关节空间立方体限制：训练时预测执行后关节角并裁剪 delta；
        # 奖励器数据/演示采集模式关闭该限制，忠实保留实际动作。
        if self.joint_space_clip_enabled and self.curr_joint_positions is not None:
            curr_q = self.curr_joint_positions[:6]
            predicted_q = curr_q + robot_action[:6]
            clipped_q = np.clip(predicted_q, self.joint_space_low, self.joint_space_high)
            if not np.allclose(clipped_q, predicted_q):
                print(
                    f"[WORKSPACE] 动作将超出关节空间立方体，已裁剪: "
                    f"{np.round(predicted_q, 3)} -> {np.round(clipped_q, 3)}"
                )
            robot_action[:6] = clipped_q - curr_q
        _t_send_start = time.time()
        self._send_action(robot_action)
        _t_send_end = time.time()

        self.curr_path_length += 1

        # 发完动作后只等一个小延时（默认 25ms）让机器人执行完，
        # 而不是原来的"补齐到 1/hz"（约 85ms 空等）。
        # _send_action 本身已含一次同步往返，因此从它开始计时扣除已耗时间。
        _send_dt = _t_send_end - _t_send_start
        time.sleep(max(0.0, self.action_settle_delay - _send_dt))
        _t_settle_end = time.time()

        # Read post-action state from 8765
        data = self._read_state()
        _t_read_end = time.time()
        obs = self._construct_obs(data)
        _t_obs_end = time.time()
        reward = self.compute_reward(obs)
        done = self.curr_path_length >= self.max_episode_length

        # 末尾补齐到 1/control_hz：此处才是周期守卫的正确位置。
        # 放在这里而不是 send 之后，慢步（桥接卡顿）不会被额外惩罚，
        # 快步也不会抢跑，从而把 Δt 稳定在 target 上。
        self._guard_period()
        _t_guard_end = time.time()

        self._record_step_timing(
            {
                "pre": _t_send_start - start_time,
                "send": _send_dt,
                "settle": _t_settle_end - _t_send_end,
                "read": _t_read_end - _t_settle_end,
                "obs": _t_obs_end - _t_read_end,
                "guard": _t_guard_end - _t_obs_end,
            },
            _t_guard_end,
            dict(self._last_read_detail),
        )
        return obs, int(reward), done, False, {"succeed": bool(reward)}

    def teleop_step(self) -> tuple:
        """
        Passive step: observe without sending action (during human intervention).
        The human is controlling the robot via the teleop system.
        """
        _t_start = time.time()
        self.curr_path_length += 1

        # 人工干预时不发动作，同样只保留小延时，保证与策略控制时的采样节奏一致
        time.sleep(self.action_settle_delay)
        _t_settle_end = time.time()

        # Read current state from 8765
        data = self._read_state()
        _t_read_end = time.time()
        obs = self._construct_obs(data)
        _t_obs_end = time.time()
        reward = self.compute_reward(obs)
        done = self.curr_path_length >= self.max_episode_length

        # 人工接管期间同样守周期，保证 demo/干预数据的 Δt 与策略步一致，
        # 否则两类数据混在同一个 replay buffer 里会引入分布偏移。
        self._guard_period()
        _t_guard_end = time.time()

        self._record_step_timing(
            {
                "pre": 0.0,
                "send": 0.0,
                "settle": _t_settle_end - _t_start,
                "read": _t_read_end - _t_settle_end,
                "obs": _t_obs_end - _t_read_end,
                "guard": _t_guard_end - _t_obs_end,
            },
            _t_guard_end,
            dict(self._last_read_detail),
        )
        return obs, int(reward), done, False, {"succeed": bool(reward)}

    def reset(self, **kwargs) -> tuple:
        """
        Manual reset: read current state as episode starting point.
        The user should manually position the robot before calling this.
        """
        if self.save_video and hasattr(self, "recording_frames"):
            self._save_video_recording()

        # 人工复位耗时几十秒，若不清空截止时刻，守卫会认为落后了几百个周期。
        # 虽然 _guard_period 有「落后超一个周期就重锚」的保护，这里显式清空更直白。
        self._period_deadline = None

        # Read current state after both camera streams have usable frames.
        data = self._read_state_until_cameras_ready(
            consecutive=self.camera_ready_consecutive
        )

        if self.diagnostic_console_log_enabled:
            # ── Camera probe: expose raw wrist/head status of the FIRST frame ──
            raw_imgs = data.get("images", {})
            probe = {}
            for env_key, server_key in self.camera_mapping.items():
                if server_key not in raw_imgs:
                    probe[server_key] = "MISSING"
                else:
                    d = raw_imgs[server_key]
                    img = self._image_from_payload(d)
                    if img is None:
                        probe[server_key] = f"type={type(d).__name__} decode_failed"
                    elif isinstance(d, str):
                        probe[server_key] = (
                            f"b64(len={len(d)}) max={int(img.max())} "
                            f"mean={float(img.mean()):.1f}"
                        )
                    elif isinstance(d, np.ndarray):
                        probe[server_key] = (
                            f"ndarray{img.shape} max={int(img.max())} "
                            f"mean={float(img.mean()):.1f}"
                        )
                    else:
                        probe[server_key] = f"type={type(d).__name__}"
            print(f"[RESET PROBE] first-frame cameras: {probe}")

        # Record reset joint positions for relative computation
        self.q_reset = np.array(data["state"]["joint_positions"], dtype=np.float64)

        self.curr_path_length = 0
        obs = self._construct_obs(data)
        return obs, {"succeed": False}

    def compute_reward(self, obs) -> bool:
        """
        Base reward — always False.
        Actual reward comes from MultiCameraBinaryRewardClassifierWrapper.
        """
        return False

    # ─────────────────────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────────────────────

    def _save_video_recording(self):
        """Save recorded frames as video file."""
        try:
            if hasattr(self, "recording_frames") and len(self.recording_frames) > 0:
                import os
                from datetime import datetime

                os.makedirs("./videos", exist_ok=True)
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

                for cam_key in self.recording_frames[0].keys():
                    video_path = f"./videos/{cam_key}_{timestamp}.mp4"
                    first_frame = self.recording_frames[0][cam_key]
                    h, w = first_frame.shape[:2]

                    writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        self.hz,
                        (w, h),
                    )
                    for frame_dict in self.recording_frames:
                        writer.write(frame_dict[cam_key][..., ::-1])  # RGB→BGR
                    writer.release()
                    print(f"[Video] Saved {video_path}")

                self.recording_frames.clear()
        except Exception as e:
            print(f"[Video] Failed to save: {e}")

    def close(self):
        """Clean up connections and display."""
        self._ws_stop.set()
        if self.ws_state:
            self.ws_state.close()
        if self.ws_action:
            self.ws_action.close()
        for server in self._ws_servers.values():
            server.shutdown()
        if self.display_image and hasattr(self, "img_queue"):
            self.img_queue.put(None)
            cv2.destroyAllWindows()


##############################################################################
# Human Intervention Wrapper (WebSocket-based)
##############################################################################


class WSHumanIntervention(gym.Wrapper):
    """
    Human intervention wrapper using WebSocket follow_mode detection.

    Protocol:
    - Reads from 8765 to detect follow_mode
    - follow_mode == 0: human is controlling (intervention)
    - follow_mode == 1: policy is controlling (normal)

    During intervention:
    - Uses state.joint_delta as the intervention action
    - Calls env.teleop_step() for passive observation
    - Records intervene_action in info dict
    """

    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        """
        Check follow_mode from 8765, then either:
        - Intervention (follow_mode=0): record human action, passive observe
        - Normal (follow_mode=1): send policy action to robot
        """
        # Snapshot the robot state represented by the outer training loop's
        # current ``observations``.  _construct_obs() updates this cache whenever
        # reset()/step()/teleop_step() produces an observation, so at entry it is
        # exactly q(t0).  It must be captured before any follow-mode probe, since
        # that probe may read a newer q(t1) which is not the replay observation.
        _transition_start_pos = (
            None
            if self.env.curr_joint_positions is None
            else self.env.curr_joint_positions.copy()
        )

        # Read from 8765 to check intervention status
        # 优先复用上一步末尾已经读到的状态（env.last_state），避免每步额外发一次 get。
        # 代价：follow_mode / mark / joint_delta 延迟一帧（约一个控制周期），
        # 对人工接管场景可接受；如需禁用可将 config.REUSE_STATE_FOR_FOLLOW_MODE 置 False。
        if (
            getattr(self.env, "reuse_state_for_follow_mode", False)
            and getattr(self.env, "last_state", None) is not None
        ):
            data = self.env.last_state
        else:
            data = self.env._read_state()
        follow_mode = data.get("follow_mode", 1)

        if follow_mode == 0:
            # ─── Human Intervention ───
            # Replay 外层仍会保存 observations=obs(t0)，因此动作必须解释完整的
            # obs(t0) -> obs(t2) 转移。不能在这里新读 q(t1) 当起点，否则会漏掉
            # q(t1)-q(t0)，形成 (s_t0, a_t1->t2, s_t2) 的错配 transition。
            if _transition_start_pos is None:
                raise RuntimeError(
                    "Human intervention started without a cached q(t0). "
                    "Call reset() before step() so replay actions can be aligned."
                )
            _pos_before = _transition_start_pos

            # Passive observation (with frequency control)
            # teleop_step 内部会再 _read_state → _construct_obs，
            # 更新 self.env.curr_joint_positions 为 pos_after
            obs, rew, done, truncated, info = self.env.teleop_step()
            _pos_after = self.env.curr_joint_positions.copy()

            # 前 6 维干预动作 = replay 完整状态转移 q(t2)-q(t0) / action_scale。
            # 第 7 维不缩放也不设死区，直接按观测位移的符号转成
            # 夹爪 DQN 的 {-1, 0, 1} 离散语义指令。
            _raw_delta = _pos_after - _pos_before
            intervene_action = np.empty(7, dtype=np.float64)
            intervene_action[:6] = _raw_delta[:6] / self.env.action_scale

            # learned-gripper 使用三动作 DQN；它会把最后一维 round 后映射到
            # {闭合, 保持, 张开}。人工接管的夹爪动作来自连续关节差分，必须在
            # 写入 replay 前转成精确的 {-1, 0, 1}，否则约 ±0.39 的真实开合会
            # 被 round 成 0，DQN 得到错误标签。
            intervene_action[-1] = float(
                discretize_gripper_command(_raw_delta[-1], deadband=0.0)
            )

            # 训练时保留超限诊断；数据采集时静默保存原始比例，不做裁剪。
            if self.env.diagnostic_console_log_enabled:
                _exceed_mask = np.abs(intervene_action) > 1.0
                if np.any(_exceed_mask):
                    _exceed_dims = np.where(_exceed_mask)[0]
                    print(
                        f"\033[33m[INTERVENE] 动作超出 ACTION_SCALE 范围 "
                        f"(dims={_exceed_dims.tolist()}, "
                        f"max={np.abs(intervene_action).max():.3f})，"
                        f"保留原始比例不裁剪\033[0m"
                    )

            info["intervene_action"] = intervene_action
            # teleop_step() 的内部读取同时生成 obs(t2) 并更新 last_state；用同一份
            # t2 数据传递 mark/reward，避免再引入第三个读取时刻。
            data = self.env.last_state or data
        else:
            # ─── Normal Policy Execution ───
            obs, rew, done, truncated, info = self.env.step(action)

            # env.step() 已在动作执行后读取了新状态并更新 last_state。
            # mark/reward 必须取这份本步状态；继续使用入口处的缓存会延迟一帧，
            # 对短促的按钮脉冲甚至可能完全漏检。
            data = self.env.last_state or data

        # Pass through mark / reward signals from WebSocket
        # mark: 运行中置 1 会强制失败；episode 结束后也作为复位确认按钮使用。
        # reward: 人工成功奖励标签，置 1 时本轮成功终止并产生训练奖励 1。
        info["mark"] = data.get("mark", 0)
        info["reward"] = data.get("reward", 0)

        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


##############################################################################
# Signal Termination Wrapper
##############################################################################


class SignalTerminationWrapper(gym.Wrapper):
    """处理 WebSocket 的 reward / mark 信号，强制结束 episode。

    - reward==1 → 任务成功（done=True, succeed=True）
    - mark==1   → 强制失败（done=True, succeed=False）

    无论是否启用奖励分类器，此 wrapper 都应存在于 wrapper 链中。
    mark 与 reward 同时为 1 时，mark 优先，按强制失败处理。
    """

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        if int(info.get("mark", 0)) == 1:
            # mark==1: 强制判定失败，立即结束轨迹
            done = True
            info["succeed"] = False
            info["termination_reason"] = "mark_failure"
        elif int(info.get("reward", 0)) == 1:
            # reward==1: 人工标记成功，并把该终止 transition 的训练奖励设为 1
            rew = 1
            done = True
            info["succeed"] = True
            info["termination_reason"] = "manual_reward"
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info.setdefault("succeed", False)
        return obs, info


##############################################################################
# Learned-gripper Reward Wrapper
##############################################################################


class GripperPenaltyWrapper(gym.Wrapper):
    """Add the switch cost expected by the single-arm gripper DQN.

    Negative action selects the closed target, positive action selects the open
    target, and zero keeps the previous target.  A cost is charged exactly once
    when that commanded target changes.  Using command state instead of delayed
    physical feedback prevents repeated penalties while a command is executing.
    After ``SERLObsWrapper`` and ``ChunkingWrapper``, gripper_pose is the first
    scalar in ``state``.
    """

    def __init__(self, env, penalty=-0.02, open_threshold=0.9):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = float(penalty)
        self.open_threshold = float(open_threshold)
        self.last_gripper_pos = None
        self.command_tracker = GripperCommandTracker(
            penalty=self.penalty,
            open_threshold=self.open_threshold,
        )

    @staticmethod
    def _gripper_pos(observation) -> float:
        state = np.asarray(observation["state"])
        if state.size == 0:
            raise ValueError("state observation is empty; cannot read gripper_pose")
        return float(state.reshape(-1)[0])

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.last_gripper_pos = self._gripper_pos(observation)
        self.command_tracker.reset(self.last_gripper_pos)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        effective_action = np.asarray(info.get("intervene_action", action))
        gripper_action = float(effective_action.reshape(-1)[-1])

        grasp_penalty, _, _ = self.command_tracker.step(gripper_action)
        info["grasp_penalty"] = grasp_penalty
        self.last_gripper_pos = self._gripper_pos(observation)
        return observation, reward, terminated, truncated, info


##############################################################################
# Reward Classifier Wrapper
##############################################################################


class MultiCameraBinaryRewardClassifierWrapper(gym.Wrapper):
    """
    Uses camera images to compute reward via a trained binary classifier.
    Sets done=True when classifier predicts success.
    """

    def __init__(self, env, reward_classifier_func):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func

    def compute_reward(self, obs):
        if self.reward_classifier_func is not None:
            return self.reward_classifier_func(obs)
        return 0

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        # 若内层 SignalTerminationWrapper 已因 mark==1 强制结束，
        # 不再覆盖分类器奖励，直接传递失败信号
        if done and not info.get("succeed", False):
            info["succeed"] = False
            return obs, rew, done, truncated, info
        # 正常运行：用分类器计算奖励
        rew = self.compute_reward(obs)
        # 若 WebSocket 返回 reward==1，也视为任务成功（覆盖分类器结果）
        if int(info.get("reward", 0)) == 1:
            rew = 1
        done = done or bool(rew)
        info["succeed"] = bool(rew)
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["succeed"] = False
        return obs, info
