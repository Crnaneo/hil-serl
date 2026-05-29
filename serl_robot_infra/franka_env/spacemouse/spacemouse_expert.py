# =============================================================================
# 【人类干预设备模块】spacemouse_expert.py
# 文件功能：
#   实现 SpaceMouse 6-DOF 输入设备的接口，用于收集人类干预数据。
#   在 HIL-SERL 的 Actor 运行循环中：
#     - 当人类操作设备时， FrankaEnv.step() 自动检测设备输入
#     - 若设备输入非零，将智能体产生的动作替换为人类干预动作
#     - 被干预的 transition 同时写入在线缓冲区和人类干预缓冲区
#   输入映射：庆年轴主要用于 XYZ 平移和 RPY 旋转
#   支持双柃莰（双臂机器人）模式
# =============================================================================
import multiprocessing
import numpy as np
from franka_env.spacemouse import pyspacemouse
from typing import Tuple


class SpaceMouseExpert:
    """
    【★ 人类干预 - SpaceMouse 设备接口】
    功能：封装 SpaceMouse 6-DOF 输入设备，提供实时的人类干预动作。
    设计方式：
      - 开启独立进程持续读取 SpaceMouse 状态（非阻塞）
      - 主进程通过 Manager().dict() 共享内存读取最新状态
      - get_action() 始终返回最新的 6D 动作向量
    输入轴映射（单柃莰）：
      - action[0] = -y （x 平移）
      - action[1] = +x （y 平移）
      - action[2] = +z （z 平移）
      - action[3] = -roll
      - action[4] = -pitch
      - action[5] = -yaw
    对于双柃莰：输出 12 维动作向量（左臂+右臂）
    """

    def __init__(self):
        pyspacemouse.open()  # 初始化 SpaceMouse 设备

        # Manager to handle shared state between processes
        # 使用 Manager 共享内存，主进程和读取进程可安全访问
        self.manager = multiprocessing.Manager()
        self.latest_data = self.manager.dict()
        self.latest_data["action"] = [0.0] * 6  # Using lists for compatibility
        self.latest_data["buttons"] = [0, 0, 0, 0]

        # Start a process to continuously read the SpaceMouse state
        # 启动后台进程持续读取 SpaceMouse （daemon=True 随主进程自动退出）
        self.process = multiprocessing.Process(target=self._read_spacemouse)
        self.process.daemon = True
        self.process.start()

    def _read_spacemouse(self):
        """
        【人类干预 - 干预设备读取循环】
        功能：后台进程持续从 SpaceMouse 读取最新状态并更新共享内存。
        在独立进程中运行，不阻塞主 Actor 循环。
        支持：单柃莰（len==1，6维动作）和双柃莰（len==2，12维动作）
        """
        while True:
            state = pyspacemouse.read_all()
            action = [0.0] * 6
            buttons = [0, 0, 0, 0]

            if len(state) == 2:
                # 双柃莰模式：左臂+右臂，输出 12 维动作
                action = [
                    -state[0].y, state[0].x, state[0].z,
                    -state[0].roll, -state[0].pitch, -state[0].yaw,
                    -state[1].y, state[1].x, state[1].z,
                    -state[1].roll, -state[1].pitch, -state[1].yaw
                ]
                buttons = state[0].buttons + state[1].buttons
            elif len(state) == 1:
                # 单柃莰模式：输出 6 维动作
                action = [
                    -state[0].y, state[0].x, state[0].z,
                    -state[0].roll, -state[0].pitch, -state[0].yaw
                ]
                buttons = state[0].buttons

            # Update the shared state
            # 更新共享状态（主进程下次调用 get_action 时将读到最新值）
            self.latest_data["action"] = action
            self.latest_data["buttons"] = buttons

    def get_action(self) -> Tuple[np.ndarray, list]:
        """
        【人类干预 - 获取干预动作】
        功能：返回 SpaceMouse 的最新动作向量和按鈕状态。
        在 FrankaEnv 的 wrappers.py 中被调用，判断是否需要干预。
        返回：
            action: 最新的 6D/12D 动作向量（numpy array）
            buttons: 按鈕状态列表
        """
        action = self.latest_data["action"]
        buttons = self.latest_data["buttons"]
        return np.array(action), buttons

    def close(self):
        """  关闭 SpaceMouse 并终止读取进程。"""
        # pyspacemouse.close()
        self.process.terminate()
