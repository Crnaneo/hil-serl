"""Keyboard replacements for the legacy reward and mark input fields."""

import threading
import time

import gymnasium as gym
import numpy as np


class KeyboardSignals:
    """Latch short taps; require a separate Space press/release for reset."""

    def __init__(self, keyboard_module=None):
        if keyboard_module is None:
            from experiments.demo.stdin_keyboard import select_keyboard_module

            keyboard_module = select_keyboard_module()
        self.using_stdin = getattr(keyboard_module, "IS_STDIN_KEYBOARD", False)
        self._keys = keyboard_module.Key
        self._lock = threading.Lock()
        self._pressed = set()
        self._reward = self._mark = False
        self._resetting = False
        self._confirm_pressed = False
        self._confirmed = False
        self._listener = keyboard_module.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.start()
        self._listener.wait()

    def _on_press(self, key):
        if key not in {self._keys.space, self._keys.shift,
                       self._keys.shift_l, self._keys.shift_r}:
            return
        with self._lock:
            if key in self._pressed:
                return
            self._pressed.add(key)
            if self._resetting:
                if key == self._keys.space:
                    self._confirm_pressed = True
            elif key == self._keys.space:
                self._reward = True
            else:
                self._mark = True

    def _on_release(self, key):
        with self._lock:
            self._pressed.discard(key)
            if self._resetting and key == self._keys.space and self._confirm_pressed:
                self._confirmed = True

    def read(self):
        with self._lock:
            reward, mark = int(self._reward), int(self._mark)
            self._reward = self._mark = False
            return reward, mark

    def begin_reset(self):
        with self._lock:
            self._resetting = True
            self._reward = self._mark = False
            self._confirm_pressed = self._confirmed = False

    def reset_confirmed(self):
        with self._lock:
            return self._confirmed

    def end_reset(self):
        with self._lock:
            self._resetting = False
            self._reward = self._mark = False

    def close(self):
        self._listener.stop()
        self._listener.join(timeout=1.0)


class KeyboardSignalWrapper(gym.Wrapper):
    """Keep reward/mark outcomes, with Space also confirming physical reset."""

    def __init__(self, env, signals=None):
        super().__init__(env)
        self.signals = signals if signals is not None else KeyboardSignals()
        self._started = False
        self._boundary = True
        if getattr(self.signals, "using_stdin", False):
            print("[按键] 空格=成功；f=强制失败；复位后再按下并释放空格。")
        else:
            print("[按键] 空格=成功；左/右 Shift=强制失败；复位后再按下并释放空格。")

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._boundary = bool(terminated or truncated)
        info["reward"], info["mark"] = self.signals.read()
        # Identical precedence to the legacy SignalTerminationWrapper.
        if info["mark"] == 1:
            terminated = True
            info["succeed"] = False
            info["termination_reason"] = "mark_failure"
        elif info["reward"] == 1:
            reward = 1
            terminated = True
            info["succeed"] = True
            info["termination_reason"] = "manual_reward"
        if (terminated or truncated) and getattr(self.env.unwrapped, "rtc_enabled", False):
            self.env.unwrapped.pause_policy()
        return observation, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if self._started:
            self.signals.begin_reset()
            if getattr(self.env.unwrapped, "rtc_enabled", False):
                self.env.unwrapped.pause_policy()
            print("请将机械臂/物体复位，随后重新按下并释放空格开始下一轮。")
            # DROID must keep receiving responses for its HIL master to move
            # the robot during reset. These zero-policy steps are not recorded.
            while not self.signals.reset_confirmed():
                if getattr(self.env.unwrapped, "rtc_enabled", False):
                    # RTC continues HIL and independent feedback during reset.
                    # It needs no Gym response pump, which would re-enable policy.
                    time.sleep(.02)
                    continue
                if self._boundary:
                    self.env.reset()
                    self._boundary = False
                else:
                    _, _, done, truncated, _ = self.env.step(
                        np.zeros(self.action_space.shape, dtype=np.float32)
                    )
                    self._boundary = bool(done or truncated)
            options = dict(kwargs.pop("options", None) or {})
            options["reuse_pending_request"] = True
            kwargs["options"] = options
        observation, info = self.env.reset(**kwargs)
        self.signals.end_reset()
        self._started = True
        self._boundary = False
        info.update(reward=0, mark=0, succeed=False)
        return observation, info

    def close(self):
        try:
            self.signals.close()
        finally:
            self.env.close()
