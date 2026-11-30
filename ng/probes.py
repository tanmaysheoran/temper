"""Controlled, reset-matched intervention and retrieval assays.

Each call uses a fresh agent supplied by the runner. The evaluator alone knows the
room permutation. Random tie breaking is independent of the mapping and fixed per
button throughout a trial. A forced-choice guess and evidenced recall are both
reported. Observations are copied before crossing the agent boundary.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .model import Room


LEVELS = {
    "A": (0, 1, 2, 5, 10),
    "C": (1,),
    "D": (10, 100, 1000),
    "E": (8,),
    "F": (0, 1, 3, 6),
    "G": (0, 1),
    "H": (0, 1),
}


def _json(value):
    return json.dumps(value, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def _effect(prediction, number_of_effects, tie_order):
    """Select the largest signed sensory evidence in native sensor units."""
    t, light, sound, power = prediction[:4]
    scores = np.array([-t, t, light, sound, power])[:number_of_effects]
    candidates = np.isclose(scores, scores.max(), rtol=1e-9, atol=1e-8)
    winner = next(int(i) for i in tie_order if candidates[i])
    evidence = bool(scores[winner] > 1e-8 and candidates.sum() == 1)
    return winner, evidence


class _Trials:
    """Instrument the observer/intervention boundary and every room reset."""
    def __init__(self, agent, seed, config, master):
        self.agent = agent
        self.seed = int(seed)
        self.config = dict(config or {})
        self.record_activity = self.config.pop("_recorder", None)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 813]))
        n = 5 if master else 4
        tie_rng = np.random.default_rng(np.random.SeedSequence([self.seed, 127]))
        self.tie_orders = [tie_rng.permutation(n) for _ in range(n + 1)]
        self.config.update(master=master)
        self.mapping = np.array(Room(seed, self.config).mapping, dtype=int)
        self.rows = defaultdict(list)
        self.reset_id = -1
        self.learn_count = 0
        self.interactions = 0
        self.room = None

    def reset(self, temp=24., mapping=None, **settings):
        self.reset_id += 1
        self.room_seed = int(self.rng.integers(0, 2**31))
        cfg = dict(self.config)
        cfg.update(initial=float(temp), ambient=float(temp), mapping=list(self.mapping if mapping is None else mapping))
        cfg.update(settings)
        self.room = Room(self.room_seed, cfg)
        self.agent.reset_episode()
        self.log("reset")

    def log(self, event, before=None, after=None, action=-1, reward=0.,
            prediction=None, confidence=None, truth=-1, decoded=-1, memory=None):
        obs = self.room.obs.copy() if before is None else before
        nxt = obs if after is None else after
        circuit = getattr(self.agent, "circuit", None)
        stats = getattr(circuit, "stats", {})
        row = {
            "event": event, "reset_id": self.reset_id, "room_seed": self.room_seed,
            "mapping": self.room.mapping, "obs": obs, "next_obs": nxt, "action": int(action),
            "reward": float(reward), "temperature": float(self.room.temp),
            "discomfort": float((self.room.temp - 24.)**2),
            "device_active": list(self.room.devices), "memory_event": _json(memory or {}),
            "prediction": [np.nan]*5 if prediction is None else prediction,
            "confidence": np.nan if confidence is None else confidence,
            "expected_effect": truth, "decoded_effect": decoded,
        }
        for key in ("spikes", "ops", "updates", "weight_change"):
            row[key] = stats.get(key, 0)
        for k, v in row.items():
            self.rows[k].append(v)

    def step(self, action=None, learn=True, event="teach"):
        before = self.room.obs.copy()
        a = int(self.agent.choose(before.copy())) if action is None else int(action)
        after, r = self.room.step(a)
        after = after.copy()
        if learn:
            self.agent.observe(before.copy(), a, after.copy(), float(r))
            self.learn_count += 1
        self.interactions += 1
        self.log(event, before, after, a, r, memory=getattr(self.agent, "last_event", {}))
        if self.record_activity is not None:
            self.record_activity(self.agent, self.interactions-1)
        return a

    def predict(self, a, event="prediction"):
        v, confidence = self.agent.predict(self.room.obs.copy(), int(a))
        v = np.array(v, dtype=float, copy=True)
        truth = int(self.room.mapping[a-1])
        decoded, distinctive = _effect(v, len(self.mapping), self.tie_orders[a])
        self.log(event, action=a, prediction=v, confidence=confidence, truth=truth,
                 decoded=decoded, memory={"query": int(a)})
        correct = int(decoded == truth)
        return correct, int(correct and distinctive and confidence > 0)

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.rows.items()}


def _accuracy(correct, trials=1, **metrics):
    return dict(correct=int(correct), trials=int(trials), accuracy=float(correct/trials), **metrics)


def _single(trials, level):
    button = int(trials.rng.integers(1, 5))
    for _ in range(level):
        trials.reset()
        trials.step(button)
    trials.reset()
    ok, evidenced = trials.predict(button)
    return _accuracy(ok, qualified_recall=evidenced, demonstrated_button=button, demonstrations=level)


def _transfer(trials, level):
    for _ in range(level):
        for button in trials.rng.permutation(np.arange(1, 5)):
            trials.reset(temp=24.)
            trials.step(button)
    trials.reset(temp=44.)
    ac = int(np.flatnonzero(trials.mapping == 0)[0] + 1)
    chosen = trials.step(learn=False, event="test_action")
    return _accuracy(chosen == ac, chosen_button=chosen, expected_button=ac)


def _retention(trials, level):
    button = int(trials.rng.integers(1, 5))
    others = [a for a in range(1, 5) if a != button]
    trials.reset()
    trials.step(button)
    trials.reset()
    baseline, baseline_ev = trials.predict(button, "before_interference")
    for _ in range(level):
        action = int(trials.rng.choice(others))
        temp = float(trials.rng.uniform(18., 44.))
        trials.reset(temp=temp)
        trials.step(action, event="distractor")
    trials.reset()
    ok, evidenced = trials.predict(button, "after_interference")
    return _accuracy(ok, initial_accuracy=baseline, qualified_recall=evidenced,
                     initial_qualified_recall=baseline_ev, retention=ok,
                     distractors=level, demonstrated_button=button)


def _adapt(trials, level):
    order = trials.rng.permutation(np.arange(1, 5))
    changed, unchanged = order[:2], order[2:]
    remapped = trials.mapping.copy()
    remapped[changed-1] = remapped[changed[::-1]-1]
    for b in order:
        trials.reset()
        trials.step(b)
    trials.reset()
    old = np.asarray([trials.predict(b, "old_mapping") for b in order])
    trials.reset(mapping=remapped)
    first_hit = None
    for count in range(level + 1):
        if count:
            trials.reset(mapping=remapped)
            trials.step(changed[(count-1) % 2], event="corrective_demo")
            trials.reset(mapping=remapped)
        switched = np.asarray([trials.predict(b, "changed_mapping") for b in changed])
        if count > 0 and switched[:, 1].all() and first_hit is None:
            first_hit = count
    still = np.asarray([trials.predict(b, "unaffected_mapping") for b in unchanged])
    return _accuracy(switched[:, 0].sum(), 2, before_changed_accuracy=float(old[:2, 0].mean()),
                     before_unaffected_accuracy=float(old[2:, 0].mean()),
                     unaffected_accuracy=float(still[:, 0].mean()),
                     qualified_recall=float(switched[:, 1].mean()),
                     adaptation_steps=first_hit, censored=int(first_hit is None),
                     corrective_budget=level)


def _delayed(trials, level):
    ac = int(np.flatnonzero(trials.mapping == 0)[0] + 1)
    trials.reset(temp=44., delay=level)
    trials.step(ac)
    for _ in range(level):
        trials.step(0, event="wait_for_effect")
    thermal_change = float(trials.room.temp - 44.)
    trials.reset(temp=44., delay=level)
    ok, evidenced = trials.predict(ac)
    return _accuracy(ok, qualified_recall=evidenced, observed_delta=thermal_change, delay=level)


def _composition(trials, level):
    ac = int(np.flatnonzero(trials.mapping == 0)[0] + 1)
    power = int(np.flatnonzero(trials.mapping == 4)[0] + 1)
    for _ in range(level):
        for b in trials.rng.permutation([ac, power]):
            trials.reset(temp=44., power=bool(b == ac))
            trials.step(b)
    trials.reset(temp=44., power=False)
    first = trials.step(learn=False, event="test_action")
    second = trials.step(learn=False, event="test_action")
    temp_change = float(trials.room.temp - 44.)
    return _accuracy(first == power and second == ac, first_button=first, second_button=second,
                     expected_first=power, expected_second=ac,
                     observed_delta=temp_change, cooled=int(temp_change < -1e-8))


def _instruction(trials, level):
    ac = int(np.flatnonzero(trials.mapping == 0)[0] + 1)
    trials.reset(temp=44.)
    # External grounding of the AC-ON token supplies a unit cooling direction.
    # Its magnitude is independent of this room's cooling coefficient.
    semantics = np.array([-1., 0., 0., 0., 0.])
    for _ in range(level):
        trials.agent.instruction(trials.room.obs.copy(), ac, semantics.copy())
        trials.log("instruction", action=ac, prediction=semantics.copy(), truth=0,
                   memory={"symbol": "cooling_on", "grounded_delta": -1.})
    trials.reset(temp=44.)
    predicted, evidenced = trials.predict(ac)
    chosen = trials.step(learn=False, event="test_action")
    return _accuracy(chosen == ac, chosen_button=chosen, expected_button=ac, recall=predicted,
                     qualified_recall=evidenced, teaching_interactions=0)


_TESTS = {"A": _single, "C": _transfer, "D": _retention, "E": _adapt,
          "F": _delayed, "G": _composition, "H": _instruction}


def probe(letter, agent, seed, level, config=None):
    """Run one trial. Level is an exposure count except in F (action-delay ticks).

    In D the other three control identities repeat in independently reset room
    contexts sampled over 18–44 °C. In E a trial has eight opportunities by
    default; an unrecovered pair has a null adaptation time and censor flag.
    Readout-only predictions never feed the evaluator's answer to the agent.
    """
    if letter not in _TESTS:
        raise ValueError(f"Unknown probe: {letter}")
    if isinstance(level, bool) or int(level) != level or not 0 <= level <= 10000:
        raise ValueError("level must be an integer from 0 to 10000")
    level = int(level)
    trials = _Trials(agent, seed, config, master=letter == "G")
    metrics = _TESTS[letter](trials, level)
    failure = "" if metrics["correct"] == metrics["trials"] else (
        "tested action sequence did not meet the goal" if letter in ("C", "G", "H")
        else "effect classification error")
    metrics.update(level=level, interactions=trials.interactions,
                   teaching_interactions=trials.learn_count, failure=failure,
                   resets=trials.reset_id+1)
    return metrics, trials.arrays()
