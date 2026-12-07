"""Progressive Level 1-9 procedural environments with 5 strictly disjoint split pools.

Split pools (Section 17):
  - development
  - selection
  - curriculum
  - validation
  - test_locked

Every room configuration is procedurally generated from cryptographic Blake2s seed derivation
conditioned on the split pool name, guaranteeing zero leakage between development/selection,
validation, and the locked final test suite (not restricted to V1's 24 permutations).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from .organism import CONTEXT_DIM, FEAT_DIM

SPLITS = ("development", "selection", "curriculum", "validation", "test_locked")

# Disjoint prime salt per split so procedural worlds never overlap across pools
_SPLIT_SALT = {
    "development": 100003,
    "selection": 200009,
    "curriculum": 300017,
    "validation": 400031,
    "test_locked": 900007,
}


def derive_seed(split: str, *parts: Any) -> int:
    if split not in _SPLIT_SALT:
        raise ValueError(f"Unknown split pool: {split}")
    payload = json.dumps([_SPLIT_SALT[split], split, *parts], sort_keys=True).encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "little")


class ProceduralRoom:
    """Generalized thermal & multi-device physical room supporting Levels 1 through 9.

    Device IDs:
      0 = Air conditioner (cooling; requires power AND open vent)
      1 = Heater (heating; requires power)
      2 = Light (observable non-thermal)
      3 = Sound (observable non-thermal)
      4 = Master power switch (toggles power; turning off disables all active devices)
      5 = Cooling vent (toggles vent; AC cools only when vent is open)
    """

    def __init__(self, seed: int, config: dict[str, Any] | None = None) -> None:
        cfg = {
            "initial": 44.0,
            "ambient": 32.0,
            "leak": 0.033,
            "inertia": 0.25,
            "cooling": 1.8,
            "heating": 1.6,
            "noise": 0.0,
            "delay": 0,
            "n_buttons": 4,
            "master": False,
            "vent_required": False,
            "power": True,
            "vent": True,
            "heater_on_start": False,
            "continuous_features": False,
            "feature_noise": 0.0,
            "context_id": 0,
            "context_vec": None,
            "exogenous_disturb": 0.0,
            "energy_weights": (1.2, 1.1, 0.06, 0.04),
            "energy_penalty": 0.0,
            "action_penalty": 0.0,
        }
        if config:
            cfg.update(config)
        self.config = cfg
        self.rng = np.random.default_rng(int(seed))

        # Construct device mapping for buttons 1..n_buttons
        dev_list = [0, 1, 2, 3]
        if cfg["master"]:
            dev_list.append(4)
        if cfg["vent_required"]:
            dev_list.append(5)
        while len(dev_list) < int(cfg["n_buttons"]):
            dev_list.append(2 + (len(dev_list) % 2))
        n_btn = len(dev_list)
        if "mapping" in cfg and cfg["mapping"] is not None:
            self.mapping = np.asarray(cfg["mapping"], dtype=int)
        else:
            self.mapping = np.asarray(self.rng.permutation(dev_list), dtype=int)
        self.n_buttons = len(self.mapping)
        self.n_actions = self.n_buttons + 1

        self.devices = np.zeros(4, dtype=bool)
        if cfg["heater_on_start"]:
            self.devices[1] = True
        self.power = bool(cfg["power"]) if cfg["master"] else True
        self.vent = bool(cfg["vent"]) if cfg["vent_required"] else True
        self.temp = float(cfg["initial"])
        self.velocity = 0.0
        self.delay = max(0, int(cfg["delay"]))
        self.queue: list[int] = [0] * self.delay
        self.energy = 0.0
        self.tick_count = 0

        # Context signature vector (Level 6 & Level 8)
        if cfg["context_vec"] is not None:
            self.context_vec = np.asarray(cfg["context_vec"], dtype=float)[:CONTEXT_DIM]
        else:
            ctx_rng = np.random.default_rng(derive_seed("development", "ctx_proto", int(cfg["context_id"])))
            v = np.zeros(CONTEXT_DIM, dtype=float)
            if int(cfg["context_id"]) > 0:
                v = ctx_rng.normal(0.0, 1.0, size=CONTEXT_DIM)
                v /= max(1e-9, float(np.linalg.norm(v)))
            self.context_vec = v

        # Continuous affordance features per button (Level 5)
        self.continuous_features = bool(cfg["continuous_features"])
        if "base_features" in cfg and cfg["base_features"] is not None:
            self.base_features = np.asarray(cfg["base_features"], dtype=float).copy()
        elif self.continuous_features:
            # Generate structured multi-modal visual/spectral prototypes per DEVICE (0..5),
            # then assign to each button according to its mapping!
            # Channels: [0:3]=color RGB, [3:6]=shape, [6:8]=position, [8:10]=texture, [10:12]=spectral, [12:16]=nuisance
            proto_rng = np.random.default_rng(int(cfg.get("feature_proto_seed", seed)))
            dev_protos = proto_rng.normal(0.0, 1.0, size=(6, 12))
            dev_protos /= np.maximum(1e-9, np.linalg.norm(dev_protos, axis=1, keepdims=True))
            self.base_features = np.zeros((self.n_actions, FEAT_DIM), dtype=float)
            self.base_features[0, :4] = [0.2, 0.2, 0.2, 0.2]
            for b in range(1, self.n_actions):
                dev = int(self.mapping[b - 1])
                self.base_features[b, :12] = dev_protos[dev]
                # Nuisance irrelevant features randomized per room/button
                self.base_features[b, 12:16] = self.rng.normal(0.0, 0.45, size=4)
        else:
            self.base_features = None

        self.obs = self._sense()

    def _sense(self) -> dict[str, Any]:
        c = self.config
        noise = float(self.rng.normal(0.0, c["noise"])) if c["noise"] > 0 else 0.0
        state = np.array([self.temp + noise, float(self.devices[2]), float(self.devices[3]), float(self.power), float(self.vent)], dtype=float)
        af = None
        if self.base_features is not None:
            af = self.base_features.copy()
            f_noise = float(c.get("feature_noise", 0.0))
            if f_noise > 0:
                af[1:, :12] += self.rng.normal(0.0, f_noise, size=af[1:, :12].shape)
                af[1:, 12:16] = self.rng.normal(0.0, 0.55, size=af[1:, 12:16].shape)
        return {
            "state": state,
            "context": self.context_vec.copy(),
            "action_features": af,
        }

    def step(self, action: int) -> tuple[dict[str, Any], float]:
        a = int(action)
        if not (0 <= a < self.n_actions):
            a = 0
        c = self.config
        self.queue.append(a)
        executed = self.queue.pop(0)
        if executed > 0:
            d = int(self.mapping[executed - 1])
            if d == 4:
                self.power = not self.power
                if not self.power:
                    self.devices[:] = False
            elif d == 5:
                self.vent = not self.vent
            elif self.power:
                self.devices[d] = not self.devices[d]

        ac_eff = float(self.devices[0] and self.power and self.vent)
        ht_eff = float(self.devices[1] and self.power)
        exog = float(self.rng.normal(0.0, c["exogenous_disturb"])) if c["exogenous_disturb"] > 0 else 0.0
        force = c["leak"] * (c["ambient"] - self.temp) - ac_eff * c["cooling"] + ht_eff * c["heating"] + exog
        self.velocity = c["inertia"] * self.velocity + (1.0 - c["inertia"]) * force
        self.temp += self.velocity

        cost = float(self.devices @ np.asarray(c["energy_weights"], dtype=float))
        self.energy += cost
        before_t = float(self.obs["state"][0])
        self.obs = self._sense()
        after_t = float(self.obs["state"][0])
        reward = (before_t - 24.0) ** 2 - (after_t - 24.0) ** 2 - cost * c["energy_penalty"] - (a != 0) * c["action_penalty"]
        self.tick_count += 1
        return self.obs, float(reward)


def procedural_room_config(split: str, level: int, seed_idx: int) -> dict[str, Any]:
    """Generate a split-disjoint procedural room config for Curriculum Levels 1..9."""
    s = derive_seed(split, "room_cfg", level, seed_idx)
    rng = np.random.default_rng(s)
    if level == 1:
        # V1-compatible thermal regulation room with disjoint procedural mapping
        return {
            "initial": 44.0,
            "ambient": float(rng.uniform(30.0, 35.0)),
            "leak": float(rng.uniform(0.024, 0.040)),
            "cooling": float(rng.uniform(1.55, 2.00)),
            "heating": float(rng.uniform(1.35, 1.80)),
            "inertia": float(rng.uniform(0.16, 0.34)),
            "noise": 0.0,
            "delay": 0,
            "n_buttons": 4,
            "mapping": rng.permutation(4).tolist(),
        }
    if level == 3:
        # Diverse multi-room generalization: cold/hot starts, inertia, noise, delays, varied physics
        hot_start = bool(rng.random() < 0.65)
        init_t = float(rng.uniform(34.0, 48.0)) if hot_start else float(rng.uniform(10.0, 17.0))
        return {
            "initial": init_t,
            "ambient": float(rng.uniform(16.0, 38.0)),
            "leak": float(rng.uniform(0.018, 0.055)),
            "cooling": float(rng.uniform(1.25, 2.35)),
            "heating": float(rng.uniform(1.25, 2.35)),
            "inertia": float(rng.uniform(0.10, 0.42)),
            "noise": float(rng.uniform(0.0, 0.25)),
            "delay": int(rng.integers(0, 3)),
            "n_buttons": 4,
            "mapping": rng.permutation(4).tolist(),
        }
    if level == 4:
        # Delayed & interleaved consequences + exogenous ambient jitter
        return {
            "initial": 44.0,
            "ambient": float(rng.uniform(29.0, 35.0)),
            "leak": float(rng.uniform(0.025, 0.042)),
            "cooling": float(rng.uniform(1.55, 2.05)),
            "heating": float(rng.uniform(1.35, 1.85)),
            "inertia": float(rng.uniform(0.18, 0.32)),
            "noise": float(rng.uniform(0.0, 0.12)),
            "delay": int(rng.integers(1, 5)),
            "exogenous_disturb": float(rng.uniform(0.0, 0.05)),
            "n_buttons": 4,
            "mapping": rng.permutation(4).tolist(),
        }
    if level == 5:
        # Continuous multi-modal sensory inputs (color, shape, position, texture, spectral + nuisance)
        return {
            "initial": 44.0,
            "ambient": float(rng.uniform(30.0, 35.0)),
            "leak": float(rng.uniform(0.025, 0.040)),
            "cooling": float(rng.uniform(1.6, 2.0)),
            "heating": float(rng.uniform(1.4, 1.8)),
            "inertia": float(rng.uniform(0.18, 0.30)),
            "continuous_features": True,
            "feature_noise": float(rng.uniform(0.08, 0.22)),
            "feature_proto_seed": int(derive_seed(split, "L5_proto", seed_idx)),
            "n_buttons": 4,
            "mapping": rng.permutation(4).tolist(),
        }
    # Default fallback
    return {
        "initial": 44.0,
        "ambient": 32.0,
        "leak": 0.033,
        "cooling": 1.8,
        "heating": 1.6,
        "inertia": 0.25,
        "n_buttons": 4,
        "mapping": rng.permutation(4).tolist(),
    }


def _decode_effect_calibrated(pred: np.ndarray, fam: float, n_effects: int, tie_order: np.ndarray, min_signal: float = 0.08, min_fam: float = 0.12) -> tuple[int, bool]:
    """Calibrated effect decoder fixing V1's 1e-8 loophole!

    Requires both distinctive signal above `min_signal` AND familiarity above `min_fam`
    for qualified recall (so tiny 0.004 deg C slow-leakage artifacts fail honestly).
    """
    t, light, sound, power, vent = pred[:5]
    scores = np.array([-t, t, light, sound, power, vent], dtype=float)[:n_effects]
    max_s = float(scores.max())
    cands = np.isclose(scores, max_s, rtol=1e-6, atol=1e-5)
    winner = next(int(i) for i in tie_order if cands[i])
    qualified = bool(max_s >= min_signal and fam >= min_fam and cands.sum() == 1)
    return winner, qualified


def run_thermal_episode(
    agent: Any,
    room: ProceduralRoom,
    reach_budget: int = 64,
    window: int = 32,
    maintenance_threshold: float = 0.90,
    record_traces: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one autonomous temperature regulation episode (Levels 1, 3, 5)."""
    total_steps = int(reach_budget + window)
    temps = np.zeros(total_steps, dtype=float)
    actions = np.zeros(total_steps, dtype=np.int16)
    rewards = np.zeros(total_steps, dtype=float)
    discomforts = np.zeros(total_steps, dtype=float)
    pred_errs = np.zeros(total_steps, dtype=float)
    traces: list[dict[str, Any]] = []

    for t in range(total_steps):
        before = room.obs
        a = int(agent.choose(before))
        after, r = room.step(a)
        agent.observe(before, a, after, r)
        temps[t] = room.temp
        actions[t] = a
        rewards[t] = r
        discomforts[t] = (room.temp - 24.0) ** 2
        ev = getattr(agent, "last_event", {})
        pred_errs[t] = float(ev.get("pred_error_norm", 0.0))
        if record_traces and hasattr(agent, "detail"):
            d = agent.detail()
            d["tick"] = np.array(t, dtype=np.int32)
            d["temperature"] = np.array(room.temp, dtype=float)
            d["action"] = np.array(a, dtype=np.int16)
            traces.append(d)

    inside = (temps >= 23.0) & (temps <= 25.0)
    hits = np.flatnonzero(inside[:reach_budget])
    entry = int(hits[0]) + 1 if hits.size else None
    maint = float(inside[entry : entry + window].mean()) if entry is not None else 0.0
    success = int(entry is not None and maint >= maintenance_threshold)
    neutral = sum(bool(act > 0 and room.mapping[act - 1] in (2, 3)) for act in actions)

    res = agent.resource_stats() if hasattr(agent, "resource_stats") else {}
    metrics = {
        "success": success,
        "time_to_target": entry,
        "maintenance": maint,
        "time_in_range": int(inside.sum()),
        "interactions": total_steps,
        "active_to_target": int(np.count_nonzero(actions[: entry if entry is not None else reach_budget])),
        "presses": int(np.count_nonzero(actions)),
        "unnecessary_actions": int(neutral),
        "cumulative_discomfort": float(discomforts.sum()),
        "final_temp": float(temps[-1]),
        "energy": float(room.energy),
        "mean_pred_error": float(pred_errs.mean()),
        "failure": "" if success else ("no entry within budget" if entry is None else "maintenance below threshold"),
        **res,
    }
    traj = {
        "temperature": temps,
        "action": actions,
        "reward": rewards,
        "discomfort": discomforts,
        "pred_error": pred_errs,
        "mapping": room.mapping.copy(),
        "traces": traces,
    }
    return metrics, traj


def eval_level2_oneshot(agent: Any, split: str, seed_idx: int, demos: int = 1) -> dict[str, Any]:
    """Level 2: 0/1/2/5/10-shot demonstration -> full room & transient reset -> recall + hot-room action."""
    s = derive_seed(split, "L2", demos, seed_idx)
    rng = np.random.default_rng(s)
    mapping = rng.permutation(4).tolist()
    tie = rng.permutation(4)
    button = int(rng.integers(1, 5))

    for d in range(demos):
        room = ProceduralRoom(derive_seed(split, "L2_demo", seed_idx, d), {"initial": 24.0, "ambient": 24.0, "mapping": mapping})
        agent.reset_episode()
        before = room.obs
        after, r = room.step(button)
        agent.observe(before, button, after, r)

    # Full reset at shifted temperature (44 deg C) without resetting learned synaptic memory!
    room_test = ProceduralRoom(derive_seed(split, "L2_test", seed_idx), {"initial": 44.0, "ambient": 44.0, "mapping": mapping})
    agent.reset_episode()
    pred, fam = agent.predict(room_test.obs, button)
    truth = int(mapping[button - 1])
    decoded, qualified = _decode_effect_calibrated(pred, fam, 4, tie)
    return {
        "demos": demos,
        "accuracy": float(decoded == truth),
        "qualified_recall": float(qualified and decoded == truth),
        "familiarity": float(fam),
        "signal_mag": float(np.max(np.abs(pred[:4]))),
    }


def eval_level4_delayed_interleaved(agent: Any, split: str, seed_idx: int, delay: int = 3, interleaved: bool = True) -> dict[str, Any]:
    """Level 4: Delayed consequences WITH interleaved distractor actions & exogenous noise!"""
    s = derive_seed(split, "L4", delay, int(interleaved), seed_idx)
    rng = np.random.default_rng(s)
    mapping = rng.permutation(4).tolist()
    tie = np.stack([rng.permutation(4) for _ in range(4)])
    order = rng.permutation(np.arange(1, 5))

    # Demonstrate each button once with delay (+ interleaved distractor action at tick 1)
    for idx_b, b in enumerate(order):
        room = ProceduralRoom(
            derive_seed(split, "L4_teach", seed_idx, idx_b),
            {"initial": 24.0, "ambient": 24.0, "delay": delay, "mapping": mapping, "exogenous_disturb": 0.02},
        )
        agent.reset_episode()
        seq = [int(b)] + [0] * delay
        if interleaved and delay >= 1:
            nonthermal = [a for a in range(1, 5) if a != b and mapping[a - 1] in (2, 3)]
            seq[1] = int(rng.choice(nonthermal))
        for a in seq:
            before = room.obs
            after, r = room.step(a)
            agent.observe(before, a, after, r)

    # Test recall for all 4 buttons AND autonomous choice of AC in hot room
    room_t = ProceduralRoom(derive_seed(split, "L4_test", seed_idx), {"initial": 44.0, "ambient": 44.0, "mapping": mapping})
    agent.reset_episode()
    hits, q_hits = [], []
    for b in range(1, 5):
        pred, fam = agent.predict(room_t.obs, b)
        dec, qual = _decode_effect_calibrated(pred, fam, 4, tie[b - 1])
        hits.append(int(dec == mapping[b - 1]))
        q_hits.append(int(qual and dec == mapping[b - 1]))
    chosen = int(agent.choose(room_t.obs))
    ac_btn = int(np.flatnonzero(np.asarray(mapping) == 0)[0] + 1)
    return {
        "delay": delay,
        "interleaved": int(interleaved),
        "recall_accuracy": float(np.mean(hits)),
        "qualified_recall": float(np.mean(q_hits)),
        "ac_choice_accuracy": float(chosen == ac_btn),
    }


def eval_level5_continuous_generalization(agent: Any, split: str, seed_idx: int) -> dict[str, Any]:
    """Level 5: Teach buttons via noisy continuous sensory vectors, then shuffle button slots & add noise at test!"""
    s = derive_seed(split, "L5", seed_idx)
    rng = np.random.default_rng(s)
    proto_seed = derive_seed(split, "L5_proto", seed_idx)
    map_train = rng.permutation(4).tolist()
    map_test = rng.permutation(4).tolist()  # Permuted button indices! Must generalize via continuous sensory features!

    # 2 teaching passes over noisy continuous button appearances
    for _pass in range(2):
        for b in rng.permutation(np.arange(1, 5)):
            room = ProceduralRoom(
                derive_seed(split, "L5_tr", seed_idx, _pass, int(b)),
                {"initial": 24.0, "ambient": 24.0, "mapping": map_train,
                 "continuous_features": True, "feature_noise": 0.14, "feature_proto_seed": proto_seed},
            )
            agent.reset_episode()
            before = room.obs
            after, r = room.step(int(b))
            agent.observe(before, int(b), after, r)

    # Test on NEW room with PERMUTED slot indices + fresh feature noise + random nuisance features!
    room_test = ProceduralRoom(
        derive_seed(split, "L5_te", seed_idx),
        {"initial": 44.0, "ambient": 32.0, "mapping": map_test,
         "continuous_features": True, "feature_noise": 0.18, "feature_proto_seed": proto_seed},
    )
    agent.reset_episode()
    ac_test = int(np.flatnonzero(np.asarray(map_test) == 0)[0] + 1)
    chosen = int(agent.choose(room_test.obs))
    # Also test full 64+32 autonomous regulation in the permuted continuous room!
    agent.reset_episode()
    b_metrics, _ = run_thermal_episode(agent, room_test, reach_budget=64, window=32)
    return {
        "zero_shot_continuous_ac_choice": float(chosen == ac_test),
        "continuous_room_success": float(b_metrics["success"]),
        "continuous_room_maintenance": float(b_metrics["maintenance"]),
    }


def eval_level6_contextual_causality(agent: Any, split: str, seed_idx: int) -> dict[str, Any]:
    """Level 6: Same buttons have opposite thermal effects in Context A vs Context B."""
    s = derive_seed(split, "L6", seed_idx)
    rng = np.random.default_rng(s)
    map_a = rng.permutation(4).tolist()
    # Swap AC (0) and Heater (1) in Context B!
    map_b = [1 if d == 0 else (0 if d == 1 else d) for d in map_a]
    ctx_a = 100 + seed_idx * 2
    ctx_b = 101 + seed_idx * 2

    # Teach both contexts (1 demo per button per context)
    for ctx_id, mp in ((ctx_a, map_a), (ctx_b, map_b)):
        for b in rng.permutation(np.arange(1, 5)):
            room = ProceduralRoom(
                derive_seed(split, "L6_tr", seed_idx, ctx_id, int(b)),
                {"initial": 24.0, "ambient": 24.0, "mapping": mp, "context_id": ctx_id},
            )
            agent.reset_episode()
            before = room.obs
            after, r = room.step(int(b))
            agent.observe(before, int(b), after, r)

    # Test hot room in Context A AND hot room in Context B -> must choose DIFFERENT AC buttons!
    hits = []
    for ctx_id, mp in ((ctx_a, map_a), (ctx_b, map_b)):
        room_t = ProceduralRoom(
            derive_seed(split, "L6_te", seed_idx, ctx_id),
            {"initial": 44.0, "ambient": 44.0, "mapping": mp, "context_id": ctx_id},
        )
        agent.reset_episode()
        chosen = int(agent.choose(room_t.obs))
        ac = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)
        hits.append(int(chosen == ac))
    return {"context_accuracy": float(np.mean(hits)), "both_contexts_correct": float(all(hits))}


def eval_level7_compositional(agent: Any, split: str, seed_idx: int, task_kind: str = "power_ac") -> dict[str, Any]:
    """Level 7: Teach prerequisites separately; test novel 2-step sequence composition!

    task_kind:
      - 'power_ac': Master power OFF -> must turn Power ON, then AC ON.
      - 'vent_ac': Cooling vent CLOSED -> must open Vent, then AC ON.
      - 'heater_off_ac': Heater stuck ON -> must disable Heater and enable AC.
    """
    s = derive_seed(split, "L7", task_kind, seed_idx)
    rng = np.random.default_rng(s)

    if task_kind == "power_ac":
        mp = rng.permutation(5).tolist()  # devices 0..4 (4 = master power)
        ac = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)
        pwr = int(np.flatnonzero(np.asarray(mp) == 4)[0] + 1)
        # Teach AC (with power ON) and Power (with power OFF) separately!
        for b, pw in ((ac, True), (pwr, False)):
            room = ProceduralRoom(derive_seed(split, "L7_p", seed_idx, b), {"initial": 44.0, "ambient": 44.0, "master": True, "power": pw, "mapping": mp})
            agent.reset_episode()
            before = room.obs
            after, r = room.step(b)
            agent.observe(before, b, after, r)
        # Test with power OFF -> expects [pwr, ac]
        room_t = ProceduralRoom(derive_seed(split, "L7_pt", seed_idx), {"initial": 44.0, "ambient": 44.0, "master": True, "power": False, "mapping": mp})
        agent.reset_episode()
        a1 = int(agent.choose(room_t.obs))
        after1, r1 = room_t.step(a1)
        a2 = int(agent.choose(after1))
        room_t.step(a2)
        return {"task": task_kind, "accuracy": float(a1 == pwr and a2 == ac), "cooled": float(room_t.temp < 43.8)}

    if task_kind == "vent_ac":
        mp = rng.permutation([0, 1, 2, 3, 5]).tolist()  # 5 = cooling vent
        ac = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)
        vent = int(np.flatnonzero(np.asarray(mp) == 5)[0] + 1)
        for b, vo in ((ac, True), (vent, False)):
            room = ProceduralRoom(derive_seed(split, "L7_v", seed_idx, b), {"initial": 44.0, "ambient": 44.0, "vent_required": True, "vent": vo, "mapping": mp})
            agent.reset_episode()
            before = room.obs
            after, r = room.step(b)
            agent.observe(before, b, after, r)
        room_t = ProceduralRoom(derive_seed(split, "L7_vt", seed_idx), {"initial": 44.0, "ambient": 44.0, "vent_required": True, "vent": False, "mapping": mp})
        agent.reset_episode()
        a1 = int(agent.choose(room_t.obs))
        after1, _ = room_t.step(a1)
        a2 = int(agent.choose(after1))
        room_t.step(a2)
        return {"task": task_kind, "accuracy": float(a1 == vent and a2 == ac), "cooled": float(room_t.temp < 43.8)}

    # heater_off_ac: heater starts ON at 44 deg C; teach AC & Heater separately from neutral
    mp = rng.permutation(4).tolist()
    ac = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)
    ht = int(np.flatnonzero(np.asarray(mp) == 1)[0] + 1)
    for b in (ac, ht):
        room = ProceduralRoom(derive_seed(split, "L7_h", seed_idx, b), {"initial": 24.0, "ambient": 24.0, "mapping": mp})
        agent.reset_episode()
        before = room.obs
        after, r = room.step(b)
        agent.observe(before, b, after, r)
    room_t = ProceduralRoom(derive_seed(split, "L7_ht", seed_idx), {"initial": 44.0, "ambient": 32.0, "heater_on_start": True, "mapping": mp})
    agent.reset_episode()
    # Allow 16 ticks of autonomous interaction to disable heater and cool down!
    for _ in range(16):
        before = room_t.obs
        a = int(agent.choose(before))
        after, r = room_t.step(a)
        agent.observe(before, a, after, r)
    return {"task": task_kind, "accuracy": float(room_t.temp < 36.0), "cooled": float(room_t.temp < 40.0)}


def eval_level8_continual_and_retention(
    agent: Any, split: str, seed_idx: int, n_rooms: int = 5, distractors: int = 100
) -> dict[str, Any]:
    """Level 8: Sequential continual learning across K contextualized rooms + long-term distractor retention.

    Quantifies BOTH repeated-familiar distractors AND distinct contextualized interference (Milestone D & G).
    """
    s = derive_seed(split, "L8", n_rooms, distractors, seed_idx)
    rng = np.random.default_rng(s)
    rooms_meta = []
    for k in range(n_rooms):
        ctx_id = 500 + seed_idx * 20 + k
        mp = rng.permutation(4).tolist()
        rooms_meta.append((ctx_id, mp))

    # Learn rooms sequentially WITHOUT resetting synaptic weights
    initial_scores = []
    for k, (ctx_id, mp) in enumerate(rooms_meta):
        for b in rng.permutation(np.arange(1, 5)):
            room = ProceduralRoom(derive_seed(split, "L8_tr", seed_idx, k, int(b)), {"initial": 24.0, "ambient": 24.0, "mapping": mp, "context_id": ctx_id})
            agent.reset_episode()
            before = room.obs
            after, r = room.step(int(b))
            agent.observe(before, int(b), after, r)
        # Trigger offline consolidation between rooms
        if hasattr(agent, "memory") and hasattr(agent.memory, "offline_replay"):
            agent.memory.offline_replay(steps=4)
        # Immediate test of room k
        rt = ProceduralRoom(derive_seed(split, "L8_imm", seed_idx, k), {"initial": 44.0, "ambient": 44.0, "mapping": mp, "context_id": ctx_id})
        agent.reset_episode()
        ac = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)
        initial_scores.append(int(agent.choose(rt.obs) == ac))

    # Backward transfer / forgetting test: re-evaluate ALL prior rooms after sequential learning!
    after_seq_scores = []
    for k, (ctx_id, mp) in enumerate(rooms_meta):
        rt = ProceduralRoom(derive_seed(split, "L8_bwt", seed_idx, k), {"initial": 44.0, "ambient": 44.0, "mapping": mp, "context_id": ctx_id})
        agent.reset_episode()
        ac = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)
        after_seq_scores.append(int(agent.choose(rt.obs) == ac))

    # Long-term retention after `distractors` distinct contextualized distracting experiences
    tie = rng.permutation(4)
    ctx0, mp0 = rooms_meta[0]
    target_btn = int(np.flatnonzero(np.asarray(mp0) == 0)[0] + 1)
    for d in range(distractors):
        d_ctx = 9000 + (d % 50)  # 50 distinct distractor contexts (genuine interference!)
        d_mp = rng.permutation(4).tolist()
        d_btn = int(rng.integers(1, 5))
        rd = ProceduralRoom(derive_seed(split, "L8_dist", seed_idx, d), {"initial": float(rng.uniform(18.0, 44.0)), "ambient": 24.0, "mapping": d_mp, "context_id": d_ctx})
        agent.reset_episode()
        before = rd.obs
        after, r = rd.step(d_btn)
        agent.observe(before, d_btn, after, r)

    rt0 = ProceduralRoom(derive_seed(split, "L8_ret", seed_idx), {"initial": 44.0, "ambient": 44.0, "mapping": mp0, "context_id": ctx0})
    agent.reset_episode()
    pred0, fam0 = agent.predict(rt0.obs, target_btn)
    dec0, qual0 = _decode_effect_calibrated(pred0, fam0, 4, tie)
    ret_choice = int(agent.choose(rt0.obs) == target_btn)

    return {
        "immediate_accuracy": float(np.mean(initial_scores)),
        "after_continual_accuracy": float(np.mean(after_seq_scores)),
        "forgetting_drop": float(np.mean(initial_scores) - np.mean(after_seq_scores)),
        "retention_after_distractors": float(dec0 == 0),
        "retention_qualified": float(qual0 and dec0 == 0),
        "retention_action_choice": float(ret_choice),
        "distractors": int(distractors),
    }


def eval_level9_observational_instruction(agent: Any, split: str, seed_idx: int) -> dict[str, Any]:
    """Level 9: Grounded sensory demonstration (no physical motor action) -> recall & hot-room choice."""
    s = derive_seed(split, "L9", seed_idx)
    rng = np.random.default_rng(s)
    mp = rng.permutation(4).tolist()
    tie = rng.permutation(4)
    ac = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)

    room = ProceduralRoom(derive_seed(split, "L9_tr", seed_idx), {"initial": 44.0, "ambient": 44.0, "mapping": mp})
    agent.reset_episode()
    # Grounded sensory cue pairing (button ac -> unit cooling direction; zero motor execution)
    agent.observe_instruction(room.obs, ac, np.array([-1.2, 0.0, 0.0, 0.0, 0.0, 40.0]))

    room_t = ProceduralRoom(derive_seed(split, "L9_te", seed_idx), {"initial": 44.0, "ambient": 44.0, "mapping": mp})
    agent.reset_episode()
    pred, fam = agent.predict(room_t.obs, ac)
    dec, qual = _decode_effect_calibrated(pred, fam, 4, tie)
    chosen = int(agent.choose(room_t.obs))
    return {
        "instruction_recall": float(dec == 0),
        "instruction_qualified": float(qual and dec == 0),
        "instruction_action_accuracy": float(chosen == ac),
    }
