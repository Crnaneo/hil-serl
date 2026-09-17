import ast
from pathlib import Path
import unittest

import numpy as np


class HilReplayTest(unittest.TestCase):
    def test_hil_demo_commands_keep_their_magnitude_in_replay(self):
        path = Path(__file__).resolve().parents[1] / "examples/train_rlpd.py"
        source = ast.parse(path.read_text())
        source.body = [
            node for node in source.body
            if getattr(node, "name", "") in {
                "_discretize_single_gripper_action",
                "_prepare_transition_for_replay",
            }
        ]
        from serl_launcher.utils.gripper_utils import discretize_gripper_command
        namespace = dict(np=np, discretize_gripper_command=discretize_gripper_command)
        exec(compile(source, str(path), "exec"), namespace)
        prepare = namespace["_prepare_transition_for_replay"]

        original_action = np.asarray(
            [0.5, -0.75, 0.8, -0.25, 0.1, -0.1, 0.2], dtype=np.float32
        )
        transition = dict(
            observations={"state": np.zeros(6)},
            next_observations={"state": np.zeros(6)},
            actions=original_action,
        )
        # Same-step HIL commands remain nonzero even without measured motion,
        # and need no realized-displacement gain under the default settings.
        command_label = prepare(
            transition, setup_mode="single-arm-learned-gripper", gripper_deadband=0.5,
        )
        np.testing.assert_array_equal(command_label["actions"][:6], original_action[:6])
        self.assertEqual(command_label["actions"][6], 0.0)
        np.testing.assert_array_equal(transition["actions"], original_action)
        unscaled = prepare(
            command_label,
            setup_mode="single-arm-learned-gripper",
        )
        np.testing.assert_array_equal(unscaled["actions"], command_label["actions"])
