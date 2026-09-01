#!/usr/bin/env python3
"""
一次性诊断：确认 8765 传来的图像在 hil-serl 侧解码后，通道顺序是 RGB 还是 BGR。

为什么重要
----------
demo 实验的视觉骨干是**冻结的** ImageNet 预训练 ResNet-10：
  - examples/experiments/demo/config.py     encoder_type = "resnet-pretrained"
  - sac_hybrid_single.py L590               resnetv1-10-frozen, pre_pooling=True
  - resnet_v1.py L398                       jax.lax.stop_gradient(x)  ← 不训练
  - resnet_v1.py L321-322                   mean=[0.485,0.456,0.406] 按 RGB 顺序
第一层卷积核和归一化常数都按 RGB 定死，encoder 又不参与训练，
所以喂 BGR 不会报错，但会让预训练特征质量打折（静默损失样本效率）。

用法
----
默认 server 模式（与 EnvConfig.WS_MODE = "server" 一致，本机监听，等桥接连入）：
    python examples/check_image_channels.py

若桥接侧充当服务端、需要本脚本主动连过去：
    python examples/check_image_channels.py --mode client --url ws://192.168.24.122:8765

判读
----
先在相机视野里放一个**颜色鲜明**的物体（红色最佳），再跑本脚本，然后看：
  1. 通道均值：红色物体下 ch0 明显大 → 解码结果是 RGB（正确）
                              ch2 明显大 → 解码结果是 BGR（需修）
  2. 生成的 PNG：颜色正常 → RGB（正确）；红蓝颠倒 → BGR（需修）
注意别用 cv2.imshow 或 wrapper 的 ImageDisplayer 判断——那条路径本身少一次翻转。
"""

import argparse
import base64
import json
import os
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np
import websockets.sync.client
import websockets.sync.server

# 与 EnvConfig.CAMERA_MAPPING 保持一致：env_key → server_key
CAMERA_MAPPING = {
    "head": "front_camera",
    "wrist": "wrist_camera",
}
TARGET_SIZE = 128


# ─────────────────────────────────────────────────────────────────────────────
# 连接建立（server / client 两种模式）
# ─────────────────────────────────────────────────────────────────────────────

def open_as_server(url: str, timeout: float):
    """监听 url 指定端口，等桥接客户端连入。返回 (ws, cleanup)。"""
    parsed = urlparse(url)
    host = parsed.hostname or "0.0.0.0"
    port = parsed.port
    if port is None:
        raise ValueError(f"URL 必须带端口: {url}")

    holder = {}
    connected = threading.Event()
    release = threading.Event()

    def handler(ws):
        holder["ws"] = ws
        connected.set()
        # 阻塞住，否则 handler 返回时 websockets 会关闭这条连接
        release.wait()

    server = websockets.sync.server.serve(
        handler, host, port, compression=None, max_size=None
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[CHECK] 正在 ws://{host}:{port} 等待桥接客户端连入（{timeout:.0f}s 超时）...")

    if not connected.wait(timeout=timeout):
        release.set()
        server.shutdown()
        raise TimeoutError(
            f"{timeout:.0f}s 内没有客户端连接到 ws://{host}:{port}。\n"
            "  - 确认桥接程序已启动且指向本机的 8765\n"
            "  - 若桥接侧才是服务端，改用 --mode client --url ws://<桥接IP>:8765"
        )

    ws = holder["ws"]
    print(f"[CHECK] 客户端已连接: {ws.remote_address}")

    def cleanup():
        release.set()
        server.shutdown()

    return ws, cleanup


def open_as_client(url: str):
    """主动连接桥接侧的 WebSocket 服务端。返回 (ws, cleanup)。"""
    print(f"[CHECK] 正在连接 {url} ...")
    try:
        ws = websockets.sync.client.connect(
            url, compression=None, max_size=None, proxy=None
        )
    except TypeError:  # 老版本 websockets 没有 proxy 参数
        ws = websockets.sync.client.connect(url, compression=None, max_size=None)
    print("[CHECK] 已连接")
    return ws, ws.close


# ─────────────────────────────────────────────────────────────────────────────
# 解码：完整复刻 wrapper._decode_image 的逻辑
# ─────────────────────────────────────────────────────────────────────────────

def decode_like_wrapper(b64_str: str, size: int = TARGET_SIZE):
    """
    返回 (img_final, info)。img_final 就是网络真正看到的数组。

    与 wrapper._decode_image 完全一致：
      - raw 分支（arr.size == size*size*3）：直接 reshape，**不做通道转换**
      - JPEG 分支：cv2.imdecode（输出 BGR）→ resize → [..., ::-1] 翻成 RGB
    """
    info = {}
    try:
        raw = base64.b64decode(b64_str)
    except Exception as e:
        return None, {"error": f"base64 解码失败: {e}"}

    info["bytes"] = len(raw)
    info["magic"] = raw[:3].hex()
    # JPEG 以 FFD8 开头，PNG 以 89504E47 开头
    if raw[:2] == b"\xff\xd8":
        info["format"] = "JPEG"
    elif raw[:4] == b"\x89PNG":
        info["format"] = "PNG"
    else:
        info["format"] = "raw/unknown"

    arr = np.frombuffer(raw, dtype=np.uint8)

    if arr.size == size * size * 3:
        info["branch"] = "raw reshape（无通道转换）"
        info["native_shape"] = f"{size}x{size}x3"
        return arr.reshape(size, size, 3), info

    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        info["error"] = "cv2.imdecode 失败，且长度不等于 raw 尺寸"
        return None, info

    info["native_shape"] = "x".join(str(x) for x in img.shape)
    info["branch"] = "imdecode + resize + [..., ::-1]（有通道翻转）"
    info["resized"] = img.shape[:2] != (size, size)
    img = cv2.resize(img, (size, size))
    return img[..., ::-1], info


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["server", "client"],
        default="server",
        help="server=本机监听等桥接连入（默认，与 EnvConfig 一致）; client=主动连桥接",
    )
    ap.add_argument(
        "--url",
        default=None,
        help="server 模式下为监听地址（默认 ws://0.0.0.0:8765）;"
        " client 模式下为桥接地址（如 ws://192.168.24.122:8765）",
    )
    ap.add_argument("--frames", type=int, default=5, help="采样帧数，取均值降噪")
    ap.add_argument("--timeout", type=float, default=60.0, help="server 模式等待连接的超时秒数")
    ap.add_argument("--out", default="channel_check", help="PNG 输出目录")
    args = ap.parse_args()

    url = args.url or (
        "ws://0.0.0.0:8765" if args.mode == "server" else "ws://192.168.24.122:8765"
    )

    if args.mode == "server":
        ws, cleanup = open_as_server(url, args.timeout)
    else:
        ws, cleanup = open_as_client(url)

    os.makedirs(args.out, exist_ok=True)

    try:
        # 累加各相机的通道均值
        acc = {k: np.zeros(3, dtype=np.float64) for k in CAMERA_MAPPING}
        cnt = {k: 0 for k in CAMERA_MAPPING}
        last_img = {}
        last_info = {}
        payload_kb = []

        for i in range(args.frames):
            t0 = time.time()
            ws.send("get")
            raw = ws.recv()
            t1 = time.time()
            data = json.loads(raw)
            t2 = time.time()
            payload_kb.append(len(raw) / 1024.0)
            print(
                f"[CHECK] 帧 {i + 1}/{args.frames}: 载荷 {len(raw) / 1024.0:.1f} KB, "
                f"recv {(t1 - t0) * 1000:.1f} ms, parse {(t2 - t1) * 1000:.1f} ms"
            )

            raw_images = data.get("images", {})
            if i == 0:
                print(f"[CHECK] images 字段可用键: {list(raw_images.keys())}")

            for env_key, server_key in CAMERA_MAPPING.items():
                if server_key not in raw_images:
                    print(f"[CHECK]   {env_key}({server_key}): 缺失")
                    continue
                payload = raw_images[server_key]
                if not isinstance(payload, str):
                    print(
                        f"[CHECK]   {env_key}({server_key}): "
                        f"非字符串载荷 {type(payload).__name__}，跳过"
                    )
                    continue
                img, info = decode_like_wrapper(payload)
                last_info[env_key] = info
                if img is None:
                    print(f"[CHECK]   {env_key}({server_key}): {info.get('error')}")
                    continue
                acc[env_key] += img.reshape(-1, 3).mean(axis=0)
                cnt[env_key] += 1
                last_img[env_key] = img
            time.sleep(0.05)

        # ── 汇总 ──
        print("\n" + "=" * 74)
        print("载荷体积：均值 %.1f KB（JPEG 生效后应在 20KB 量级，raw 是 100KB+）"
              % (sum(payload_kb) / max(len(payload_kb), 1)))
        print("=" * 74)

        for env_key in CAMERA_MAPPING:
            if cnt[env_key] == 0:
                print(f"\n[{env_key}] 无有效帧，无法判定")
                continue

            info = last_info[env_key]
            mean = acc[env_key] / cnt[env_key]
            print(f"\n[{env_key}]  ({CAMERA_MAPPING[env_key]})")
            print(f"  传输格式    : {info.get('format')}  ({info.get('bytes')} bytes)")
            print(f"  解码分支    : {info.get('branch')}")
            print(f"  原生尺寸    : {info.get('native_shape')}"
                  + ("  ← 需在 hil-serl 侧 resize" if info.get("resized") else ""))
            print(f"  最终通道均值: ch0={mean[0]:.1f}  ch1={mean[1]:.1f}  ch2={mean[2]:.1f}")

            diff = mean[0] - mean[2]
            if abs(diff) < 3.0:
                verdict = "ch0/ch2 差异过小，无法判定 —— 请放一个鲜艳的红色或蓝色物体重跑"
            elif diff > 0:
                verdict = ("ch0 > ch2。若画面主体是【红色】→ 解码结果是 RGB ✓ 正确；"
                           "若主体是【蓝色】→ 是 BGR ✗ 需修")
            else:
                verdict = ("ch2 > ch0。若画面主体是【红色】→ 解码结果是 BGR ✗ 需修；"
                           "若主体是【蓝色】→ 是 RGB ✓ 正确")
            print(f"  判定        : {verdict}")

            # 存 PNG：imwrite 期望 BGR。若 img 确实是 RGB，翻转后写出的 PNG 颜色就正常。
            # 所以「PNG 看起来颜色对」⟺「解码结果是 RGB」。
            path = os.path.join(args.out, f"{env_key}_assume_rgb.png")
            cv2.imwrite(path, last_img[env_key][..., ::-1])
            print(f"  已存        : {path}")

        print("\n" + "=" * 74)
        print("PNG 判读：这两张图是按「解码结果是 RGB」的假设写出的。")
        print("  颜色看起来正常   → 解码结果确实是 RGB，无需改动 ✓")
        print("  红蓝明显颠倒     → 解码结果是 BGR，需要修（见下）")
        print()
        print("若判定为 BGR，二选一修复：")
        print("  A) 桥接侧在 cv2.imencode 之前加 cv2.cvtColor(img, cv2.COLOR_RGB2BGR)")
        print("  B) hil-serl 侧删掉 wrapper._decode_image 里 JPEG 分支的 [..., ::-1]")
        print("  推荐 A：保持 hil-serl 与上游 SERL 一致，避免后续 merge 冲突。")
        print("=" * 74)

    finally:
        try:
            cleanup()
        except Exception:
            pass


if __name__ == "__main__":
    main()
