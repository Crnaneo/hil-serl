"""Exercise episode removal and append/resume without starting robot services."""

import ast
import copy
import datetime
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from prepare_demo_resume import content_digest, prepare, save_pickle, seed_cache, split_episodes
from collect_more_demos import collect


def episode(number):
    return [dict(observations={"camera": np.full((1, 8, 8, 3), number, np.uint8)},
                 next_observations={"camera": np.full((1, 8, 8, 3), number + 1, np.uint8)},
                 actions=np.array([number / 100], dtype=np.float32), rewards=int(i == 1),
                 masks=float(i == 0), dones=i == 1, infos={"original_episode": number})
            for i in range(2)]


class DemoTopUpTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.folder = self.root / "demo_data"
        self.folder.mkdir()
        self.source = self.folder / "demo_20_demos_original.pkl"
        self.original = [r for i in range(1, 21) for r in episode(i)]
        save_pickle(self.source, self.original)

    def prepare(self):
        self.plan = prepare(self.source, [3, 18], "demo", 2, 20)
        self.plan_path = self.folder / "demo_top_up.json"
        self.base = Path(self.plan["base_path"])
        self.cache = Path(self.plan["cache_path"])
        return pickle.loads(self.base.read_bytes())

    def test_remove_only_selected_episodes_and_seed_cache(self):
        retained = self.prepare()
        numbers = [e[0]["infos"]["original_episode"] for e in split_episodes(retained)]
        self.assertEqual(numbers, [i for i in range(1, 21) if i not in (3, 18)])
        expected = [r for r in self.original if r["infos"]["original_episode"] not in (3, 18)]
        self.assertEqual(content_digest(retained), content_digest(expected))
        self.assertEqual(len(split_episodes(pickle.loads(Path(self.plan["original_backup"]).read_bytes()))), 20)
        self.assertFalse(self.source.exists())
        cached = pickle.loads(self.cache.read_bytes())
        self.assertEqual(cached["success_count"], 18)
        self.assertEqual(content_digest(cached["transitions"]), content_digest(expected))
        self.assertEqual(list(self.folder.glob("*.pkl")), [self.base])

    def test_bad_selection_and_wrong_count_leave_source_untouched(self):
        before = self.source.read_bytes()
        for drop, count in [([21], 20), ([3, 18], 19)]:
            with self.assertRaises(ValueError):
                prepare(self.source, drop, "demo", 2, count)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(list(self.folder.iterdir()), [self.source])

    def test_resume_19_collects_one_and_rerun_is_idempotent(self):
        retained = self.prepare()
        seed_cache(self.cache, retained + episode(21), "demo")

        def recorder(command, **kwargs):
            self.assertIn("--load_cache", command)
            self.assertIn("--successes_needed=20", command)
            cache = pickle.loads(self.cache.read_bytes())
            self.assertEqual(cache["success_count"], 19)
            save_pickle(self.folder / "demo_20_demos_new.pkl", cache["transitions"] + episode(22))
            self.cache.unlink()

        with patch("collect_more_demos.subprocess.run", side_effect=recorder) as run:
            result = collect(self.plan_path)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(collect(self.plan_path), result)
            self.assertEqual(run.call_count, 1)
        merged = pickle.loads(result.read_bytes())
        self.assertEqual(len(split_episodes(merged)), 20)
        self.assertEqual(content_digest(merged[:len(retained)]), content_digest(retained))
        self.assertEqual(list(self.folder.glob("*.pkl")), [result])

    def test_corrupt_cache_does_not_start_recorder(self):
        retained = self.prepare()
        retained[0]["actions"][0] += 0.2
        seed_cache(self.cache, retained, "demo")
        with patch("collect_more_demos.subprocess.run") as run:
            with self.assertRaises(ValueError):
                collect(self.plan_path)
            run.assert_not_called()

    def test_interruption_preserves_base_and_19_episode_cache(self):
        retained = self.prepare()
        seed_cache(self.cache, retained + episode(21), "demo")
        with patch("collect_more_demos.subprocess.run", side_effect=subprocess.CalledProcessError(1, "record")):
            with self.assertRaises(subprocess.CalledProcessError):
                collect(self.plan_path)
        self.assertTrue(self.base.exists())
        self.assertEqual(pickle.loads(self.cache.read_bytes())["success_count"], 19)
        self.assertEqual(content_digest(pickle.loads(self.base.read_bytes())), content_digest(retained))

    def test_full_cache_finalizes_without_robot(self):
        retained = self.prepare()
        seed_cache(self.cache, retained + episode(21) + episode(22), "demo")
        with patch("collect_more_demos.subprocess.run") as run:
            result = collect(self.plan_path)
            run.assert_not_called()
        self.assertEqual(len(split_episodes(pickle.loads(result.read_bytes()))), 20)

    def test_real_recording_loop_appends_exactly_two_to_18(self):
        retained = self.prepare()
        path = Path(__file__).resolve().parents[1] / "examples/record_demos.py"
        source = ast.parse(path.read_text())
        source.body = [n for n in source.body if isinstance(n, ast.FunctionDef)]
        env = Mock()
        env.action_space.sample.return_value = np.zeros(1)
        obs = {"camera": np.ones((1, 8, 8, 3), np.uint8)}
        env.reset.return_value = (obs, {})
        env.step.side_effect = [(obs, 1, True, False, {"succeed": True, "reward": 1})] * 2
        namespace = dict(np=np, os=os, copy=copy, pkl=pickle, datetime=datetime, tqdm=Mock(),
                         CONFIG_MAPPING={"demo": lambda: SimpleNamespace(get_environment=lambda **kw: env)},
                         FLAGS=SimpleNamespace(exp_name="demo", use_classifier=False, load_cache=True, successes_needed=20))
        exec(compile(source, str(path), "exec"), namespace)
        old = Path.cwd()
        try:
            os.chdir(self.root)
            namespace["main"](None)
        finally:
            os.chdir(old)
        self.assertEqual(env.step.call_count, 2)
        result = next(self.folder.glob("demo_20_demos_*.pkl"))
        merged = pickle.loads(result.read_bytes())
        self.assertEqual(len(split_episodes(merged)), 20)
        self.assertEqual(content_digest(merged[:len(retained)]), content_digest(retained))


if __name__ == "__main__":
    unittest.main()
