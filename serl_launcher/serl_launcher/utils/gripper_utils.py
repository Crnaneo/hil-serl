"""Utilities for the three-action learned gripper controller."""

from dataclasses import dataclass
from typing import Optional, Tuple


def discretize_gripper_command(value: float, deadband: float = 0.5) -> int:
    """Map a scalar gripper action to close/hold/open: ``{-1, 0, 1}``."""
    value = float(value)
    if value < -deadband:
        return -1
    if value > deadband:
        return 1
    return 0


@dataclass
class GripperCommandTracker:
    """Track the commanded gripper target and charge once per target switch.

    A zero command keeps the previous target.  Repeating the same non-zero
    command is idempotent and therefore does not incur another switch cost.
    The state is command-based rather than feedback-based, so delayed gripper
    observations cannot create duplicate penalties.
    """

    penalty: float = -0.02
    open_threshold: float = 0.9
    commanded_state: Optional[int] = None

    def reset(self, gripper_position: float) -> int:
        self.commanded_state = (
            1 if float(gripper_position) > self.open_threshold else -1
        )
        return self.commanded_state

    def clear(self) -> None:
        self.commanded_state = None

    def step(self, command: float) -> Tuple[float, bool, int]:
        if self.commanded_state is None:
            raise RuntimeError(
                "GripperCommandTracker.reset() must be called before step()."
            )

        discrete_command = discretize_gripper_command(command)
        target_state = (
            self.commanded_state if discrete_command == 0 else discrete_command
        )
        switched = target_state != self.commanded_state
        self.commanded_state = target_state
        return (self.penalty if switched else 0.0), switched, target_state
