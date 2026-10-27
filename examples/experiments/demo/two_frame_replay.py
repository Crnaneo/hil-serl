"""Pair a DROID command at obs_t with the second following observation.

The policy/HIL command remains anchored to obs_t.  This changes replay
attribution only; DROID still requests and executes a command on every frame.
"""

from __future__ import annotations
from experiments.demo.episode_metadata import END_INFO_KEYS

OBSERVATION_DELAY_STEPS = 2


class TwoFrameReplay:
    def __init__(self, discount: float):
        if not 0 < float(discount) <= 1:
            raise ValueError("discount must be in (0, 1]")
        self.discount = float(discount)
        self._pending = None

    def reset(self):
        self._pending = None

    @staticmethod
    def _valid(row):
        info = row["infos"]
        return (
            bool(info.get("transition_valid", True))
            and info.get("session_id") is not None
            and info.get("action_step") is not None
            and info.get("next_action_step") == info["action_step"] + 1
        )

    def push(self, row):
        """Return the completed older row, or None until obs_(t+2) exists.

        `row` is the just-completed one-frame environment step. Invalid rows,
        missing step IDs, session changes and episode boundaries never bridge.
        """
        valid = self._valid(row)
        previous = self._pending
        result = None
        if valid and previous is not None:
            old_info, current_info = previous["infos"], row["infos"]
            consecutive = (
                old_info.get("session_id") == current_info.get("session_id")
                and current_info["action_step"] == old_info["action_step"] + 1
                and current_info["next_action_step"] == old_info["action_step"] + 2
            )
            if consecutive:
                result = previous.copy()
                result["next_observations"] = row["next_observations"]
                result["rewards"] = (
                    float(previous["rewards"]) + self.discount * float(row["rewards"])
                )
                result["dones"] = bool(row["dones"])
                # SAC multiplies masks by one more discount. A two-frame
                # bootstrap therefore uses gamma * mask = gamma**2.
                result["masks"] = (
                    self.discount * float(row["masks"])
                )
                old_penalty = previous.get("grasp_penalty", old_info.get("grasp_penalty"))
                new_penalty = row.get("grasp_penalty", current_info.get("grasp_penalty"))
                if old_penalty is not None or new_penalty is not None:
                    result["grasp_penalty"] = float(old_penalty or 0.0) + self.discount * float(new_penalty or 0.0)
                result["infos"] = {
                    **old_info,
                    **{k: current_info[k] for k in END_INFO_KEYS if k in current_info},
                    "replay_observation_delay_steps": OBSERVATION_DELAY_STEPS,
                    "replay_next_action_step": current_info["next_action_step"],
                    "intermediate_action_step": current_info["action_step"],
                    "intermediate_hil_action_valid": current_info.get("hil_action_valid"),
                    "bootstrap_mask": result["masks"],
                }
                if "grasp_penalty" in result:
                    result["infos"]["grasp_penalty"] = result["grasp_penalty"]
        self._pending = row if valid and not row["dones"] and row["masks"] != 0.0 else None
        return result
