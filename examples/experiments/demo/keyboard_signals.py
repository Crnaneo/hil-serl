"""Keyboard replacements for the legacy reward and mark input fields."""

import threading
import time

import gymnasium as gym
import numpy as np


# An RTC step is often empty (awaiting PC2 feedback). A Space/f landing on one
# would end the episode on a row the actor never stores, losing the success
# reward or the failure terminal (2026-10-20: 2 of ~25 f terminals stored).
# The last executed command's feedback normally arrives within 0.1-0.2 s.
RTC_TERMINAL_WAIT_S = 1.0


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
        self._stop = False
        self._resetting = False
        self._confirm_pressed = False
        self._confirmed = False
        self._episode_end_callback = None
        self._end_on_success = True
        self._listener = keyboard_module.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.start()
        self._listener.wait()

    def _on_press(self, key):
        char = str(getattr(key, "char", "")).lower()
        if key not in {self._keys.space, self._keys.shift,
                       self._keys.shift_l, self._keys.shift_r} and char not in {"f", "t"}:
            return
        callback = None
        with self._lock:
            if key in self._pressed:
                return
            self._pressed.add(key)
            if self._resetting:
                if key == self._keys.space:
                    self._confirm_pressed = True
            elif key == self._keys.space:
                self._reward = True
                if self._end_on_success:
                    callback = self._episode_end_callback
            elif char == "t":
                self._stop = True
                callback = self._episode_end_callback
            else:
                self._mark = True
                callback = self._episode_end_callback
        if callback is not None:
            callback()

    def set_episode_end_callback(self, callback, *, on_success=True):
        with self._lock:
            self._episode_end_callback = callback
            self._end_on_success = on_success

    def _on_release(self, key):
        with self._lock:
            self._pressed.discard(key)
            if self._resetting and key == self._keys.space and self._confirm_pressed:
                self._confirmed = True

    def read(self, *, hold_reward=False, include_stop=False):
        with self._lock:
            reward = int(self._reward or (
                hold_reward and not self._resetting and self._keys.space in self._pressed
            ))
            mark = int(self._mark)
            stop = int(self._stop)
            self._reward = self._mark = self._stop = False
            return (reward, mark, stop) if include_stop else (reward, mark)

    def begin_reset(self):
        with self._lock:
            self._resetting = True
            self._reward = self._mark = self._stop = False
            self._confirm_pressed = self._confirmed = False

    def reset_confirmed(self):
        with self._lock:
            return self._confirmed

    def end_reset(self):
        with self._lock:
            self._resetting = False
            self._reward = self._mark = self._stop = False

    def close(self):
        self._listener.stop()
        self._listener.join(timeout=1.0)


class KeyboardSignalWrapper(gym.Wrapper):
    """Use Space for episode success, or held image labels during classifier collection."""

    def __init__(self, env, signals=None, *, success_terminates=True):
        super().__init__(env)
        self.success_terminates = success_terminates
        self.signals = signals if signals is not None else KeyboardSignals()
        if getattr(self.env.unwrapped, "rtc_enabled", False):
            # Terminal keys stop asynchronous inference immediately. Classifier
            # image labels leave inference and execution feedback running.
            self.signals.set_episode_end_callback(
                lambda: self.env.unwrapped.pause_policy(discard_transitions=False),
                on_success=success_terminates,
            )
        self._started = False
        self._boundary = True
        if not success_terminates:
            print("[分类器采集] 按住空格=连续标记成功帧（不结束本轮）；"
                  "松开=负样本；Shift/f=失败结束；t=提前停止并复位。")
        elif getattr(self.signals, "using_stdin", False):
            print("[按键] 空格=成功；f=任务失败(mask=0)；t=提前停止(mask=1)；复位后再按空格。")
        else:
            print("[按键] 空格=成功；f/Shift=任务失败(mask=0)；t=提前停止(mask=1)；复位后再按空格。")

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._boundary = bool(terminated or truncated)
        info["reward"], info["mark"], info["operator_stop"] = self.signals.read(
            hold_reward=not self.success_terminates, include_stop=True
        )
        key_ends = info["mark"] == 1 or info["operator_stop"] == 1 or (info["reward"] == 1 and self.success_terminates)
        if (key_ends and not self._boundary and not info.get("transition_valid", True)
                and getattr(self.env.unwrapped, "rtc_enabled", False)):
            deadline = time.monotonic() + RTC_TERMINAL_WAIT_S
            while time.monotonic() < deadline:
                step = self.env.step(action)
                if step[2] or step[3] or step[4].get("transition_valid", True):
                    observation, reward, terminated, truncated, next_info = step
                    next_info["reward"], next_info["mark"] = info["reward"], info["mark"]
                    next_info["operator_stop"] = info["operator_stop"]
                    info = next_info
                    self._boundary = bool(terminated or truncated)
                    break
        # Identical precedence to the legacy SignalTerminationWrapper.
        if info["mark"] == 1:
            reward = 0
            terminated = True
            truncated = False
            info["succeed"] = False
            info["termination_reason"] = "mark_failure"
        elif info["reward"] == 1:
            reward = 1
            info["succeed"] = True
            if self.success_terminates:
                terminated = True
                truncated = False
                info["termination_reason"] = "manual_reward"
        if info["operator_stop"] and not terminated:
            truncated = True
            info["termination_reason"] = "operator_stop"
        info["bootstrap_mask"] = float(not terminated)
        if (terminated or truncated) and getattr(self.env.unwrapped, "rtc_enabled", False):
            self.env.unwrapped.pause_policy()
        return observation, reward, terminated, truncated, info

    def reset(self, **kwargs):
        options = dict(kwargs.pop("options", None) or {})
        confirm = options.pop("confirm_reset", False)
        if self._started or confirm:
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
            options["reuse_pending_request"] = True
        if options:
            kwargs["options"] = options
        observation, info = self.env.reset(**kwargs)
        self.signals.end_reset()
        self._started = True
        self._boundary = False
        info.update(reward=0, mark=0, operator_stop=0, succeed=False)
        return observation, info

    def close(self):
        try:
            self.signals.close()
        finally:
            self.env.close()
