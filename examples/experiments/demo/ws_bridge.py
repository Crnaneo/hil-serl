#!/usr/bin/env python3
"""
Bridge hil-serl WebSocket server mode to the existing robot WebSocket servers.

The bridge keeps the original protocol unchanged:
- state channel: hil-serl sends "get"; bridge forwards it to robot; robot JSON
  response is forwarded back to hil-serl.
- action channel: hil-serl sends msgpack bytes; bridge forwards them to robot;
  robot ack is forwarded back to hil-serl.
"""

import argparse
import os
import threading
import time

from websockets.exceptions import ConnectionClosed
import websockets.sync.client


DEFAULT_HIL_STATE_URL = "ws://127.0.0.1:8765"
DEFAULT_HIL_ACTION_URL = "ws://127.0.0.1:18000"
DEFAULT_ROBOT_STATE_URL = "ws://192.168.24.101:8765"
DEFAULT_ROBOT_ACTION_URL = "ws://192.168.24.101:8000"


def connect_ws(url: str, open_timeout: float):
    try:
        return websockets.sync.client.connect(
            url,
            compression=None,
            max_size=None,
            proxy=None,
            open_timeout=open_timeout,
        )
    except TypeError:
        return websockets.sync.client.connect(
            url,
            compression=None,
            max_size=None,
            open_timeout=open_timeout,
        )


def close_ws(ws):
    if ws is None:
        return
    try:
        ws.close()
    except Exception:
        pass


def describe_close(exc: Exception) -> str:
    if isinstance(exc, ConnectionClosed):
        return f"closed code={exc.code} reason={exc.reason!r} detail={exc}"
    return repr(exc)


def relay_request_response(
    name: str,
    hil_url: str,
    robot_url: str,
    stop_event: threading.Event,
    reconnect_delay: float,
    connect_timeout: float,
    hold_open: bool = False,
):
    while not stop_event.is_set():
        hil_ws = None
        robot_ws = None
        try:
            print(f"[bridge:{name}] connecting robot {robot_url}")
            robot_ws = connect_ws(robot_url, open_timeout=connect_timeout)
            print(f"[bridge:{name}] connecting hil-serl {hil_url}")
            hil_ws = connect_ws(hil_url, open_timeout=connect_timeout)
            print(f"[bridge:{name}] connected")

            while not stop_event.is_set():
                try:
                    request = hil_ws.recv(timeout=1.0 if hold_open else None)
                except TimeoutError:
                    continue
                except Exception as exc:
                    raise RuntimeError(f"hil recv failed: {describe_close(exc)}") from exc

                try:
                    robot_ws.send(request)
                except Exception as exc:
                    raise RuntimeError(f"robot send failed: {describe_close(exc)}") from exc

                try:
                    response = robot_ws.recv()
                except Exception as exc:
                    raise RuntimeError(f"robot recv failed: {describe_close(exc)}") from exc

                try:
                    hil_ws.send(response)
                except Exception as exc:
                    raise RuntimeError(f"hil send failed: {describe_close(exc)}") from exc
        except Exception as exc:
            if not stop_event.is_set():
                print(f"[bridge:{name}] relay error: {exc}; reconnecting")
                time.sleep(reconnect_delay)
        finally:
            close_ws(hil_ws)
            close_ws(robot_ws)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bridge hil-serl WS server mode to robot WS servers."
    )
    parser.add_argument("--hil-state-url", default=DEFAULT_HIL_STATE_URL)
    parser.add_argument("--hil-action-url", default=DEFAULT_HIL_ACTION_URL)
    parser.add_argument("--robot-state-url", default=DEFAULT_ROBOT_STATE_URL)
    parser.add_argument("--robot-action-url", default=DEFAULT_ROBOT_ACTION_URL)
    parser.add_argument("--reconnect-delay", type=float, default=1.0)
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument(
        "--hold-action-open",
        action="store_true",
        help="Keep the action connection open while actor waits without sending actions.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"[bridge] script={os.path.abspath(__file__)}")
    stop_event = threading.Event()
    threads = [
        threading.Thread(
            target=relay_request_response,
            args=(
                "state",
                args.hil_state_url,
                args.robot_state_url,
                stop_event,
                args.reconnect_delay,
                args.connect_timeout,
            ),
            daemon=True,
        ),
        threading.Thread(
            target=relay_request_response,
            args=(
                "action",
                args.hil_action_url,
                args.robot_action_url,
                stop_event,
                args.reconnect_delay,
                args.connect_timeout,
                args.hold_action_open,
            ),
            daemon=True,
        ),
    ]

    for thread in threads:
        thread.start()

    try:
        while any(thread.is_alive() for thread in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("[bridge] stopping")
        stop_event.set()
        for thread in threads:
            thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
