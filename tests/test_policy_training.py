import json
import ast
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from functools import partial

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.common.common import JaxRLTrainState
from serl_launcher.networks.actor_critic_nets import Critic, GraspCritic, Policy, ensemblize
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.policy_diagnostics import ActionDiagnostics, sample_policy_actions


class SharedEncoder(nn.Module):
    @nn.compact
    def __call__(self, obs, train=False, stop_gradient=False):
        value = nn.Dense(8)(obs["state"])
        return jax.lax.stop_gradient(value) if stop_gradient else value


def agent_and_batch():
    enc = SharedEncoder()
    obs = {"state": jnp.ones((4, 3)), "image": jnp.zeros((4, 2, 2, 3))}
    agent = SACAgentHybridSingleArm.create(
        jax.random.PRNGKey(1), obs, jnp.zeros((4, 7)),
        actor_def=Policy(enc, MLP([8]), 6, tanh_squash_distribution=True),
        critic_def=Critic(enc, ensemblize(partial(MLP, hidden_dims=[8]), 2)()),
        grasp_critic_def=GraspCritic(enc, MLP([8])),
        temperature_def=GeqLagrangeMultiplier(init_value=.01),
        image_keys=("image",),
    )
    batch = flax.core.freeze(dict(
        observations=obs, next_observations=obs, actions=jnp.full((4, 7), .2),
        rewards=jnp.ones(4), masks=jnp.ones(4), grasp_penalty=jnp.zeros(4),
    ))
    return agent, batch


def eval_actor_namespace(directory, **flags):
    """Names and flags the actor's evaluation branch needs besides the policy itself."""
    from unittest.mock import Mock
    from experiments.demo.episode_metadata import MASK_SEMANTICS_VERSION
    from experiments.demo.run_records import EpisodeJournal, load_evaluation_plan
    video = Mock(enabled=False)
    video.save.return_value = None
    return dict(
        EpisodeJournal=EpisodeJournal, MASK_SEMANTICS_VERSION=MASK_SEMANTICS_VERSION,
        load_evaluation_plan=load_evaluation_plan, EpisodeVideoRecorder=Mock(return_value=video),
        FLAGS=SimpleNamespace(
            episode_records_dir=os.path.join(directory, "records"), seed=0, exp_name="demo",
            eval_deterministic=False, eval_plan=None, episode_video=False,
            episode_video_dir=os.path.join(directory, "videos"), episode_video_scale=1, **flags,
        ),
    )


class PolicyTrainingTest(unittest.TestCase):
    def assertTreeEqual(self, a, b):
        self.assertEqual(jax.tree_util.tree_structure(a), jax.tree_util.tree_structure(b))
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
            np.testing.assert_array_equal(x, y)

    def test_critic_only_preserves_official_zero_loss_adam_behavior(self):
        agent, batch = agent_and_batch()
        agent, _ = agent.update(batch)  # Warm up real Adam momentum first.
        before = agent.state
        critic_only, info = agent.update(batch, networks_to_update=frozenset({"critic", "grasp_critic"}))
        after = critic_only.state
        for name in ["actor", "temperature"]:
            self.assertEqual(int(after.opt_states[name].count), int(before.opt_states[name].count) + 1)
        # Official code keeps applying Adam even when a loss is zero. Existing
        # momentum therefore still moves both the actor head and temperature.
        self.assertFalse(np.array_equal(before.params["modules_actor"]["Dense_0"]["kernel"],
                                        after.params["modules_actor"]["Dense_0"]["kernel"]))
        self.assertFalse(np.array_equal(before.params["modules_temperature"]["lagrange"],
                                        after.params["modules_temperature"]["lagrange"]))
        enc_before = jax.tree_util.tree_leaves(before.params["modules_actor"]["encoder"])
        enc_after = jax.tree_util.tree_leaves(after.params["modules_actor"]["encoder"])
        self.assertTrue(any(not np.array_equal(x, y) for x, y in zip(enc_before, enc_after)))
        self.assertEqual(info["actor"], {})
        full, _ = critic_only.update(batch)
        # One critic-only + one full step: every optimizer advances twice.
        for name in ["actor", "temperature", "critic", "grasp_critic"]:
            self.assertEqual(int(full.state.opt_states[name].count), int(before.opt_states[name].count) + 2)

    def test_zero_losses_still_advance_all_optimizers(self):
        agent, batch = agent_and_batch()
        agent, _ = agent.update(batch)
        after, _ = agent.update(batch, networks_to_update=frozenset())
        for name in agent.state.opt_states:
            self.assertEqual(int(after.state.opt_states[name].count), int(agent.state.opt_states[name].count) + 1)
        self.assertTreeEqual(agent.state.target_params, after.state.target_params)

    def test_single_optimizer_zero_loss_keeps_adam_momentum(self):
        state = JaxRLTrainState.create(
            apply_fn=lambda: None, params={"x": jnp.array(1.)}, txs=optax.adam(.01)
        )
        state = state.apply_loss_fns(lambda p, rng: p["x"] ** 2)
        self.assertLess(float(state.params["x"]), 1.)
        after = jax.jit(lambda s: s.apply_loss_fns(lambda p, rng: 0.0))(state)
        self.assertLess(float(after.params["x"]), float(state.params["x"]))
        self.assertEqual(int(after.opt_states[0].count), int(state.opt_states[0].count) + 1)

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

    def test_deterministic_sampling_and_diagnostics_do_not_change_actions(self):
        agent, batch = agent_and_batch()
        obs = {k: v[0] for k, v in batch["observations"].items()}
        seed = jax.random.PRNGKey(8)
        normal = np.asarray(agent.sample_actions(obs, seed=seed))
        sampled, diag = sample_policy_actions(agent, obs, seed=seed)
        np.testing.assert_array_equal(sampled, normal)
        dist = agent.forward_policy(obs, train=False)
        np.testing.assert_allclose(diag["sigma"], dist.distribution.stddev(), rtol=1e-6)
        results = [sample_policy_actions(agent, obs, seed=jax.random.PRNGKey(i), deterministic=True)[0] for i in range(3)]
        for result in results:
            np.testing.assert_array_equal(result, results[0])
            np.testing.assert_allclose(result[:6], np.tanh(diag["mu"]), atol=1e-6)
        random2, _ = sample_policy_actions(agent, obs, seed=jax.random.PRNGKey(9))
        self.assertFalse(np.array_equal(sampled[:6], random2[:6]))

    def test_log_separates_sample_wire_and_replay_and_resets_deltas(self):
        with tempfile.TemporaryDirectory() as directory:
            log = ActionDiagnostics(directory)
            def write(step, value, **changes):
                kwargs = dict(step=step, policy_version={"receive_id": 1},
                              distribution=dict(mu=np.zeros(6), sigma=np.ones(6), mode=np.zeros(6)),
                              sampled_action=np.full(7, value), submitted_action=np.full(7, value),
                              executed_action=np.full(7, value / 2), wire_action=np.full(7, value / 3))
                kwargs.update(changes);return log.write(**kwargs)
            write(0, .2)
            stats = write(1, .6, policy_version={"receive_id": 2})
            self.assertAlmostEqual(stats["sampled_action_delta_abs_mean"], .4)
            self.assertAlmostEqual(stats["executed_action_delta_abs_mean"], .2)
            write(2, .8, intervened=True)
            write(3, .8, valid=False)
            write(4, .8, done=True)
            write(5, .8)
            log.close()
            rows = [json.loads(line) for line in log.path.read_text().splitlines()]
            self.assertTrue(rows[1]["policy_version_changed"])
            for i in [0, 2, 3, 4, 5]:
                self.assertIsNone(rows[i]["executed_action_delta"])
            self.assertIsNone(rows[3]["executed_action"])
            self.assertEqual(rows[5]["episode"], 1)
            self.assertNotEqual(rows[1]["wire_action"], rows[1]["executed_action"])

    def test_actual_actor_eval_branch_samples_like_official_and_handles_truncation(self):
        # Load the production function without importing the training CLI,
        # which initializes devices, experiment mappings and robot dependencies.
        path = Path(__file__).resolve().parents[1] / "examples/train_rlpd.py"
        source = ast.parse(path.read_text())
        source.body = [node for node in source.body if getattr(node, "name", "") in
                       {"actor", "_discretize_single_gripper_action"}]
        agent, batch = agent_and_batch()
        obs = {k: v[0] for k, v in batch["observations"].items()}
        sent = []
        class Env:
            @property
            def unwrapped(self):
                return self
            def reset(self):
                return obs, {}
            def step(self, action):
                sent.append(action.copy())
                if len(sent) > 2:
                    raise AssertionError("eval did not stop at truncation")
                return obs, 1., False, True, {"succeed": True}
        from serl_launcher.utils.gripper_utils import discretize_gripper_command
        with tempfile.TemporaryDirectory() as directory:
            namespace = dict(
                eval_actor_namespace(directory, action_diagnostics=True, action_diagnostics_dir=directory,
                                     eval_checkpoint_step=9, eval_n_trajs=2, checkpoint_path=directory),
                config=SimpleNamespace(setup_mode="single-arm-learned-gripper", gripper_action_deadband=0.,
                                       discount=.99, image_keys=[]),
                checkpoints=SimpleNamespace(restore_checkpoint=lambda *a, **k: agent.state),
                ActionDiagnostics=ActionDiagnostics, sample_policy_actions=sample_policy_actions,
                discretize_gripper_command=discretize_gripper_command,
                jax=jax, np=np, os=os, time=time, print_yellow=lambda *a: None,
            )
            exec(compile(source, str(path), "exec"), namespace)
            namespace["actor"](agent, None, None, Env(), jax.random.PRNGKey(10))
            self.assertEqual(len(sent), 2)
            self.assertFalse(np.array_equal(sent[0][:6], sent[1][:6]))
            rng = jax.random.PRNGKey(10)
            for action in sent:
                rng, key = jax.random.split(rng)
                expected = np.asarray(agent.sample_actions(obs, seed=key, argmax=False))
                np.testing.assert_array_equal(action, expected)
            rows = [json.loads(line) for line in next(Path(directory).glob('*.jsonl')).read_text().splitlines()]
            self.assertEqual([row["episode"] for row in rows], [0, 1])
            self.assertTrue(all(row["done"] for row in rows))

    def test_rtc_actor_eval_callback_samples_the_request_observation(self):
        path = Path(__file__).resolve().parents[1] / "examples/train_rlpd.py"
        source = ast.parse(path.read_text())
        source.body = [node for node in source.body if getattr(node, "name", "") in
                       {"actor", "_discretize_single_gripper_action"}]
        agent, batch = agent_and_batch()
        obs = {k: v[0] for k, v in batch["observations"].items()}
        request_obs = {**obs, "state": obs["state"] * 2}
        sampled = []
        class Env:
            rtc_enabled = True
            @property
            def unwrapped(self):
                return self
            def set_policy(self, callback):
                self.callback = callback
            def reset(self):
                return obs, {}
            def pause_policy(self):
                pass
            def step(self, action):
                np.testing.assert_array_equal(action, np.zeros(7))
                # The env accepts (action, version) or (action, version, diagnostics).
                result, version = self.callback(request_obs)[:2]
                sampled.append(np.asarray(result))
                self.version = version
                return obs, 1., False, True, {"succeed": True, "executed_policy_action": result}
        env = Env()
        from serl_launcher.utils.gripper_utils import discretize_gripper_command
        with tempfile.TemporaryDirectory() as directory:
            namespace = dict(
                eval_actor_namespace(directory, action_diagnostics=False, eval_checkpoint_step=9,
                                     eval_n_trajs=1, checkpoint_path="unused"),
                config=SimpleNamespace(setup_mode="single-arm-learned-gripper", gripper_action_deadband=0.,
                                       discount=.99, image_keys=[]),
                checkpoints=SimpleNamespace(restore_checkpoint=lambda *a, **k: agent.state),
                sample_policy_actions=sample_policy_actions, discretize_gripper_command=discretize_gripper_command,
                jax=jax, np=np, os=os, time=time, print_yellow=lambda *a: None,
            )
            exec(compile(source, str(path), "exec"), namespace)
            namespace["actor"](agent, None, None, env, jax.random.PRNGKey(10))
        _, key = jax.random.split(jax.random.PRNGKey(10))
        np.testing.assert_array_equal(sampled[0], np.asarray(agent.sample_actions(request_obs, seed=key, argmax=False)))
        self.assertEqual(env.version, "checkpoint:9")


if __name__ == "__main__":
    unittest.main()
