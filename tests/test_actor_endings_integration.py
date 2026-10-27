"""Exercise the actor's real control flow with in-memory IO and no JAX import."""

import ast
import copy
from contextlib import nullcontext
import glob
import json
import os
from pathlib import Path
import pickle
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from experiments.demo.held_transition import HeldTransitionWriter
from experiments.demo.episode_metadata import MASK_SEMANTICS_VERSION
from experiments.demo.run_records import ReplayChunkWriter, EpisodeJournal, load_evaluation_plan


class FakeEnv:
    def __init__(self, checkpoint, *, terminal, interrupt_reset=False):
        self.unwrapped = self
        self.rtc_enabled = True
        self.action_scale = np.ones(6)
        self.max_episode_length = 130
        self.curr_path_length = 0
        self.curr_cartesian_position = np.zeros(6)
        self.hz = 10
        self.action_space = SimpleNamespace(sample=lambda: np.zeros(7))
        self.set_policy = Mock()
        self.pause_policy = Mock()
        self.checkpoint = checkpoint
        self.terminal = terminal
        self.interrupt_reset = interrupt_reset
        self.resets = []

    def reset(self, **kwargs):
        self.resets.append(kwargs)
        if self.interrupt_reset and len(self.resets) > 1:
            rows = pickle.loads(next((self.checkpoint / 'buffer').glob('*.pkl')).read_bytes())
            assert rows[-1]['dones'] and rows[-1]['rewards'] == 1
            raise KeyboardInterrupt('operator exits while waiting for reset')
        return {'state': np.zeros(19)}, {}

    def step(self, action):
        self.curr_path_length += 1
        return {'state': np.zeros(19)}, int(self.terminal), self.terminal, False, {
            'transition_valid': True, 'grasp_penalty': 0., 'episode': {},
            'mask_semantics_version': MASK_SEMANTICS_VERSION, 'actor_episode_id': 'actor-1',
            'bootstrap_mask': float(not self.terminal), 'succeed': self.terminal,
            'termination_reason': 'classifier_success' if self.terminal else None,
        }


class Progress:
    def __init__(self, iterable, **kwargs):
        self.iterable = iterable
    def __iter__(self):
        return iter(self.iterable)
    def set_description(self, text):
        pass


class ActorEndingsIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = Path(__file__).resolve().parents[1] / 'examples/train_rlpd.py'
        actor = next(n for n in ast.parse(source.read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name == 'actor')
        self.flags = SimpleNamespace(
            action_diagnostics=False, action_diagnostics_dir=str(self.root/'actions'),
            checkpoint_path=str(self.root), episode_records_dir=str(self.root/'records'),
            episode_video=False, episode_video_dir=str(self.root/'videos'), episode_video_scale=1,
            eval_checkpoint_step=0, eval_plan=None, eval_n_trajs=0, eval_deterministic=False,
            exp_name='demo', seed=42, ip='unused',
        )
        self.video = Mock(enabled=False)
        self.video.save.return_value = None
        client = Mock()
        timer = Mock()
        timer.context.side_effect = lambda *a: nullcontext()
        self.ns = dict(
            FLAGS=self.flags, config=SimpleNamespace(setup_mode='single-arm-learned-gripper',
                discount=.99, image_keys=[], max_steps=1, random_steps=0, buffer_period=200, log_period=50),
            np=np, os=os, copy=copy, time=time, glob=glob, natsorted=sorted,
            checkpoints=Mock(latest_checkpoint=Mock(return_value=None)),
            EpisodeJournal=EpisodeJournal, ReplayChunkWriter=ReplayChunkWriter,
            HeldTransitionWriter=HeldTransitionWriter, MASK_SEMANTICS_VERSION=MASK_SEMANTICS_VERSION,
            load_evaluation_plan=load_evaluation_plan,
            TrainerClient=Mock(return_value=client), make_trainer_config=lambda: None,
            EpisodeVideoRecorder=Mock(return_value=self.video), Timer=Mock(return_value=timer),
            tqdm=SimpleNamespace(tqdm=Progress), print_yellow=lambda *a: None,
            print_red=lambda *a: None, print_green=lambda *a: None,
            _discretize_single_gripper_action=lambda a, **kw: a,
            _prepare_transition_for_replay=lambda tr, **kw: tr,
            discretize_gripper_command=lambda a: a, EEF_CONTROL_PROTOCOL='test',
        )
        exec(compile(ast.Module(body=[actor], type_ignores=[]), str(source), 'exec'), self.ns)
        self.agent = Mock()
        self.agent.replace.return_value = self.agent

    def run_actor(self, env):
        previous = Path.cwd()
        os.chdir(self.root)
        try:
            self.ns['actor'](self.agent, Mock(), Mock(), env, None)
        finally:
            os.chdir(previous)

    def rows(self):
        return [row for p in (self.root/'buffer').glob('*.pkl') for row in pickle.loads(p.read_bytes())]

    def test_terminal_is_saved_before_interrupting_reset(self):
        env = FakeEnv(self.root, terminal=True, interrupt_reset=True)
        with self.assertRaises(KeyboardInterrupt):
            self.run_actor(env)
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]['rewards'], rows[0]['masks']), (1, 0.))
        env.pause_policy.assert_called()

    def test_normal_exit_saves_pending_valid_row_without_failure(self):
        self.run_actor(FakeEnv(self.root, terminal=False))
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]['dones'], rows[0]['masks'], rows[0]['rewards']), (False, 1., 0))
        self.assertTrue(rows[0]['infos']['collection_segment_end'])

    def test_video_error_cannot_erase_terminal_replay(self):
        self.video.save.side_effect = RuntimeError('video failure')
        with self.assertRaisesRegex(RuntimeError, 'video failure'):
            self.run_actor(FakeEnv(self.root, terminal=True))
        self.assertEqual(len(self.rows()), 1)
        self.assertTrue(self.rows()[0]['dones'])

    def test_evaluation_records_fixed_trial_without_training_client(self):
        self.flags.eval_checkpoint_step = 51000
        plan = self.root/'plan.json'
        plan.write_text(json.dumps({'trials':[{'trial_id':'L1','layout_id':'L','placement':'left marker'}]}))
        self.flags.eval_plan = str(plan)
        env = FakeEnv(self.root, terminal=True)
        self.run_actor(env)
        self.ns['TrainerClient'].assert_not_called()
        self.assertEqual(env.resets, [{'options': {'confirm_reset': True}}])
        records = [json.loads(line) for p in (self.root/'records').glob('*.jsonl') for line in p.read_text().splitlines()]
        row = next(r for r in records if r['record_type']=='episode')
        self.assertEqual((row['trial_id'],row['valid_steps'],row['intervention_steps']), ('L1',1,0))
        self.assertIsNone(row['human_success'])


if __name__ == '__main__':
    unittest.main()
