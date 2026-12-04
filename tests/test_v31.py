import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from temper.v3.room import cases
from temper.v3.run import read
from temper.v31 import match, model, train


class RecurrentPolicyTests(unittest.TestCase):
    def test_sensor_memory_motor_mask_cooldown_and_injury(self):
        w = model.initialize(9)
        w["head"][:] = 0
        w["head"][-1, 5] = 20  # button 4 is absent in stages 1 and 2
        w["head"][-1, 1] = 10
        rng = np.random.default_rng(17)
        h = np.zeros((1, model.HIDDEN))
        wait = np.zeros(1, dtype=int)
        actions = []
        for tick in range(5):
            inputs = np.full((1, model.INPUTS), int(tick == 0))
            h, wait, action, _ = model.policy(w, inputs, h, np.zeros(1), wait, 3, rng, greedy=True)
            actions.append(action.item())
            self.assertTrue(np.any(h))
        self.assertEqual(actions, [0, -1, -1, -1, 0])
        h, _, action, _ = model.policy(w, inputs, h, np.ones(1), np.zeros(1), 5, rng, greedy=True)
        self.assertEqual(action.item(), -1)
        self.assertFalse(h.any())

    def test_truncated_actor_critic_gradient_against_finite_differences(self):
        w = model.initialize(7)
        obs = np.eye(model.INPUTS)[:2]

        def forward():
            rng = np.random.default_rng(4)
            hidden = np.zeros((1, model.HIDDEN))
            caches = []
            for x in obs:
                hidden, _, _, cache = model.policy(w, x[None], hidden, np.zeros(1),
                                                    np.zeros(1), 3, rng, greedy=True)
                caches.append(cache)
            return caches

        caches = forward()
        rewards = [0.2, 0.8]
        steps = [(c, np.array([r]), np.array([True]), np.array([i == 0]))
                 for i, (c, r) in enumerate(zip(caches, rewards, strict=True))]
        grad = {k: np.zeros_like(v) for k, v in w.items()}
        model.backward(w, steps, np.zeros(1), grad)
        v0, v1 = (c[-1].item() for c in caches)
        a1 = rewards[1] - v1
        a0 = rewards[0] + model.DISCOUNT * v1 - v0 + model.DISCOUNT * model.GAE * a1

        def loss():
            result = 0.0
            for i, (new, advantage, target) in enumerate(zip(forward(), (a0, a1),
                                                              (a0 + v0, a1 + v1), strict=True)):
                p = new[3][0]
                action = caches[i][4].item()
                result += (-advantage * np.log(p[action]) + model.ENTROPY * np.sum(p * np.log(p))
                           + 0.25 * (new[-1].item() - target)**2)
            return result

        for name, coord in (("cell", (0, 4)), ("cell", (model.INPUTS + 2, 1)),
                            ("head", (4, 1)), ("head", (model.HIDDEN, model.ACTIONS))):
            old = w[name][coord]
            eps = 1e-5
            w[name][coord] = old + eps
            upper = loss()
            w[name][coord] = old - eps
            lower = loss()
            w[name][coord] = old
            self.assertAlmostEqual(grad[name][coord], (upper - lower) / (2 * eps), places=7)


class ComparisonTests(unittest.TestCase):
    def test_exact_historical_curriculum(self):
        stages = train.schedule()
        self.assertEqual(len(stages), 8834)
        config, snapshot, _ = match.historical()
        for ix, stage in ((0, 1), (116, 1), (117, 2), (174, 2), (175, 3), (8776, 3),
                          (8777, 4), (8833, 4)):
            self.assertEqual(stages[ix], stage)
            suite = train.training_cases(config, snapshot["record"], ix, stage)
            if stage < 4:
                self.assertEqual(suite, cases(31029, "selection", ix, (stage,), 2))
            else:
                self.assertEqual([x.seed for x in suite], [8656065898422601442])
        self.assertEqual(config["population"], 20)
        self.assertEqual(snapshot["profile"]["genes"]["cooldown"], 3)
        self.assertEqual(len(snapshot["profile"]["genes"]["nodes"]), model.HIDDEN)
        self.assertGreaterEqual(match.fresh_seed(), 2**64)

    def test_interrupt_resume_freeze_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, "schedule", return_value=[1, 2, 3, 4]):
            direct, resumed = (Path(tmp) / name for name in ("direct", "resumed"))
            train.train(direct)
            train.train(resumed, stop_after=2)
            self.assertFalse((resumed / "policy.npz").exists())
            with patch.object(match, "fresh_seed") as draw:
                with self.assertRaises(FileNotFoundError):
                    match.compare(resumed)
                draw.assert_not_called()
            train.train(resumed)
            with np.load(direct / "checkpoint.npz") as a, np.load(resumed / "checkpoint.npz") as b:
                for key in a.files:
                    if key != "metadata":
                        np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual(train.digest(direct / "policy.npz"), train.digest(resumed / "policy.npz"))
            self.assertEqual(read(direct / "training.json")["stages"], read(resumed / "training.json")["stages"])
            with patch.object(match, "HISTORICAL_STAGES", ((1, 4),)), \
                 patch.object(match, "fresh_seed", return_value=10460513459471997880) as draw:
                # A known development fixture with 70 living ticks and one fatal tick.
                result = match.compare(direct)
                self.assertEqual(result["outcomes"]["temper"]["ticks_alive"], 70)
                self.assertEqual(result["outcomes"]["temper"]["observed_ticks"], 71)
                self.assertEqual(match.compare(direct), result)
                self.assertEqual(match.replay(direct), result)
                draw.assert_called_once()
                with gzip.open(direct / "temper.csv.gz", "ab") as corrupt:
                    corrupt.write(b"extra row\n")
                with self.assertRaisesRegex(ValueError, "ended early"):
                    match.replay(direct)
                lock = json.loads((direct / "match-lock.json").read_text())
                self.assertEqual(int(lock["room_seed"]), 10460513459471997880)
