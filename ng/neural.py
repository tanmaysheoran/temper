"""Sparse delayed current-based LIF circuit and a distributed hetero-associative memory.

Time is measured in simulation ticks. Conductance magnitudes are bounded and
each axon's sign is fixed by its source cell. Traces track causal pre-arrivals
and post-spikes. Timing-dependent updates operate on magnitudes; this uses one
simplified timing rule for both synapse signs. Sparse-event counts measure
arriving spikes on edges. The NumPy implementation also scans inactive edges.

The separate memory pathway uses random sparse action/power projections with
sensory gain modulation. Its output weights are real-valued synapses. A local
error-correcting outer product binds the current cue to five sensory/value
outcomes and a familiarity unit. Replay reactivates weighted rows of the fast
association matrix and copies their local synaptic targets into the slow
matrix. It has no list of past events or mapping of actions to outcomes.
"""
import json
import numpy as np


class Circuit:
    """One neural tick per call. The motor population reads filtered spike rates."""

    def __init__(self, g, rng, rule="three_factor", flags=None):
        self.g = g.copy()
        self.rng = rng
        self.flags = dict(flags or {})
        self.rule = rule
        if rule not in {"hebbian", "stdp", "rstdp", "three_factor", "homeostatic", "frozen"}:
            raise ValueError(f"unknown circuit learning rule {rule}")
        self.n_actions = int(g.get("n_actions", 5))
        sizes = [int(g.get("sensory", 20)), int(g.get("recurrent", 64)),
                 int(g.get("value", 8)), int(g.get("motor", 8))]
        if min(sizes) < 1 or sizes[-1] < self.n_actions:
            raise ValueError("positive module sizes and one motor neuron per action required")
        self.module = np.repeat(np.arange(4, dtype=np.int8), sizes)
        self.n = len(self.module)
        self.motor_ids = np.flatnonzero(self.module == 3)
        self.motor_action = np.arange(sizes[3]) % self.n_actions
        self.motor_counts = np.bincount(self.motor_action, minlength=self.n_actions)
        self.sensory_ids = np.flatnonzero(self.module == 0)
        self.value_ids = np.flatnonzero(self.module == 2)
        # First half of sensory cells are broad thermal receptive fields.
        self.nt = max(1, sizes[0] // 2)
        self.centers = np.linspace(6., 54., self.nt)
        self.sense_channel = np.arange(sizes[0]-self.nt) % (4+self.n_actions)
        self.excitatory = rng.random(self.n) < g.get("exc_fraction", .8)
        self.excitatory[self.sensory_ids] = True
        if not self.flags.get("inhibition", True):
            self.excitatory[:] = True

        source, target = self.module[:, None], self.module[None, :]
        feed = ((source == 0) & ((target == 1) | (target == 2))) | (
            (source == 1) & (target >= 2)) | ((source == 2) & (target == 3))
        rec = ((source == 1) | (source == 3)) & (target == 1)
        if not self.flags.get("recurrence", True):
            rec[:] = False
        np.fill_diagonal(rec, False)
        self.allowed = feed | rec
        probability = feed * g.get("density", .12) + rec * g.get("recurrent_density", .08)
        self.pre, self.post = (v.astype(np.int32) for v in np.nonzero(
            rng.random(probability.shape) < probability))
        e = len(self.pre)
        self.strength = float(g.get("strength", .45))
        self.delay = rng.integers(1, 4, size=e, dtype=np.int16)
        self.maximum = max(.05, 3*self.strength)
        magnitude = rng.uniform(.02, 1.8, e)*self.strength
        self.weight = np.where(self.excitatory[self.pre], magnitude, -magnitude)
        self.initial_weight = self.weight.copy()
        self.min_weight = np.where(self.excitatory[self.pre], 0., -self.maximum)
        self.max_weight = np.where(self.excitatory[self.pre], self.maximum, 0.)
        self.plasticity_rate = np.full(e, g.get("plasticity", .012), dtype=float)
        self.decay_rate = np.full(e, g.get("weight_decay", .0002), dtype=float)
        self.age = np.zeros(e, dtype=np.int32)
        self.transmissions = np.zeros(e, dtype=np.int32)
        self.edge_trace = np.zeros(e)
        self.eligibility = np.zeros(e)
        self.weight_delta = np.zeros(e)
        self.arrivals = np.zeros(e, dtype=bool)
        self.rewired = np.zeros(e, dtype=bool)
        self.rest = float(g.get("rest", 0.))
        self.membrane = np.full(self.n, self.rest)
        self.threshold = float(g.get("threshold", 1.))
        self.refractory = np.zeros(self.n, dtype=np.int16)
        self.spikes = np.zeros(self.n, dtype=bool)
        self.spike_history = np.zeros((max(4, int(g.get("history", 8))), self.n), dtype=bool)
        self.history_ticks = np.full(len(self.spike_history), -1, dtype=np.int64)
        self.post_trace = np.zeros(self.n)
        self.firing_rate = np.zeros(self.n)
        self.clock = 0
        self.stats = dict(spikes=0, ops=0, updates=0, weight_change=0., rewires=0)

    def _external(self, obs, action, reward):
        temp, light, sound, power = obs
        drive = np.zeros(self.n)
        drive[:self.nt] = 1.25*np.exp(-.5*((temp-self.centers)/5.)**2)
        channels = np.zeros(4+self.n_actions)
        channels[:4] = [light, sound, power, 1.]
        channels[4+action] = 1.
        drive[self.nt:len(self.sensory_ids)] = 1.1*channels[self.sense_channel]
        # Interoception and an efference copy of the last action.
        drive[self.value_ids] = np.resize([min((temp-24.)**2/200, 1.3),
                                           max(np.tanh(reward/20.), 0.)], len(self.value_ids))
        drive[self.motor_ids] = .45*(self.motor_action == action)
        return drive

    def _plasticity(self, reward):
        """Eligibility is computed from arrived spikes after axonal delays."""
        post_now = self.spikes[self.post]
        causal = self.edge_trace*post_now
        anti = self.post_trace[self.post]*self.arrivals
        pair = causal - 1.05*anti
        # Simultaneous events are excluded from ordered pairs.
        decay = np.exp(-1/max(.01, self.g.get("stdp_window", 5.)))
        self.edge_trace *= decay
        self.edge_trace += self.arrivals
        self.post_trace *= decay
        self.post_trace += self.spikes
        retention = self.g.get("eligibility_decay", .87) if self.flags.get("eligibility", True) else 0.
        self.eligibility *= retention
        self.eligibility += pair
        if self.rule == "frozen":
            self.weight_delta.fill(0.)
            return
        if self.rule == "hebbian":
            local = self.arrivals * post_now
        elif self.rule == "stdp":
            local = pair
        elif self.rule == "homeostatic":
            local = np.zeros_like(pair)
        else:
            gain = self.g.get("reward_strength", 1.)*np.tanh(reward/20.)
            if not self.flags.get("reward_modulation", True):
                gain = 0.
            # Three-factor variant adds postsynaptic rate-dependent metaplasticity.
            local = gain*self.eligibility
            if self.rule == "three_factor":
                local = local / (1.+4.*self.firing_rate[self.post])
        sign = np.where(self.excitatory[self.pre], 1., -1.)
        change = sign*self.plasticity_rate*local
        if self.flags.get("homeostasis", True) and self.rule in ("homeostatic", "three_factor"):
            # Multiplicative incoming weight scaling; inhibition responds oppositely.
            change += .001*(.12-self.firing_rate[self.post])*np.abs(self.weight)
        change += self.decay_rate*(self.initial_weight-self.weight)
        next_weight = np.clip(self.weight+change, self.min_weight, self.max_weight)
        self.weight_delta = next_weight-self.weight
        self.weight = next_weight
        self.stats["updates"] += int(np.count_nonzero(self.weight_delta))
        self.stats["weight_change"] += float(np.sum(np.abs(self.weight_delta)))

    def _rewire(self):
        """Replace one weak, quiet synapse, preserving its presynaptic axon."""
        self.rewired.fill(False)
        prob = self.g.get("structural_rate", .015)
        if (self.rule == "frozen" or not self.flags.get("structural", True)
                or prob <= 0 or self.rng.random() >= prob):
            return
        weak = np.flatnonzero((np.abs(self.weight) < self.g.get("prune_threshold", .05))
                              & (self.age > 3) & (self.edge_trace < .7))
        if not weak.size:
            return
        edge = int(self.rng.choice(weak))
        pre = self.pre[edge]
        choices = self.allowed[pre].copy()
        choices[self.post[self.pre == pre]] = False
        targets = np.flatnonzero(choices)
        if not len(targets):
            return
        # Prefer target cells below the target activity.
        p = np.maximum(.02, 1.-self.firing_rate[targets])
        self.post[edge] = self.rng.choice(targets, p=p/p.sum())
        self.age[edge] = self.transmissions[edge] = 0
        self.edge_trace[edge] = self.eligibility[edge] = 0.
        self.delay[edge] = self.rng.integers(1, 4)
        fresh = self.strength*(1. if self.excitatory[pre] else -1.)
        self.weight_delta[edge] += fresh - self.weight[edge]
        self.weight[edge] = self.initial_weight[edge] = fresh
        self.rewired[edge] = True
        self.stats["rewires"] += 1

    def tick(self, obs, action, reward):
        """Advance membrane, propagate delayed signed events and update synapses."""
        self.arrivals = self.spike_history[(self.clock-self.delay) % len(self.spike_history), self.pre]
        self.arrivals &= self.age >= self.delay
        drive = self._external(obs, int(action), float(reward))
        drive += np.bincount(self.post[self.arrivals], weights=self.weight[self.arrivals],
                             minlength=self.n)
        available = self.refractory == 0
        self.membrane = self.rest + self.g.get("membrane_decay", .82)*(self.membrane-self.rest) + drive
        self.membrane[~available] = self.rest
        self.spikes = available & (self.membrane >= self.threshold)
        self.refractory = np.maximum(0, self.refractory-1)
        self.refractory[self.spikes] = int(self.g.get("refractory", 2))
        self.membrane[self.spikes] = self.rest
        self.spike_history[self.clock % len(self.spike_history)] = self.spikes
        self.history_ticks[self.clock % len(self.spike_history)] = self.clock
        self.firing_rate = .9*self.firing_rate + .1*self.spikes
        self.age += 1
        self.transmissions += self.arrivals
        self.stats["spikes"] += int(self.spikes.sum())
        self.stats["ops"] += int(self.arrivals.sum())
        self._plasticity(reward)
        self._rewire()
        self.clock += 1
        return np.bincount(self.motor_action, weights=self.firing_rate[self.motor_ids],
                           minlength=self.n_actions)/self.motor_counts

    def reset_transient(self):
        """Start a fresh room with no residual currents, spikes or pending credit."""
        self.membrane.fill(self.rest)
        for name in ("refractory", "spikes", "spike_history", "edge_trace", "eligibility",
                     "post_trace", "firing_rate", "weight_delta", "arrivals", "rewired"):
            getattr(self, name).fill(0)
        self.history_ticks.fill(-1)

    def detail(self):
        """Copies make histories safe to retain after another tick."""
        return {name: getattr(self, name).copy() for name in (
            "membrane", "spikes", "pre", "post", "weight", "eligibility", "excitatory",
            "arrivals", "weight_delta", "delay", "age", "module", "rewired",
            "spike_history", "history_ticks")}

    def state(self):
        state = self.detail()
        for name in ("initial_weight", "min_weight", "max_weight", "plasticity_rate",
                     "decay_rate", "transmissions", "edge_trace", "refractory", "spike_history",
                     "post_trace", "firing_rate"):
            state[name] = getattr(self, name).copy()
        state["clock"] = np.array(self.clock)
        state["rng_state"] = np.array(json.dumps(self.rng.bit_generator.state))
        state["stats"] = np.array(json.dumps(self.stats))
        return state

    def restore(self, state):
        """Use the same genome, flags and rule as the donor circuit."""
        for name in self.state():
            if name in ("stats", "rng_state", "clock"):
                continue
            setattr(self, name, np.asarray(state[name]).copy())
        self.clock = int(state["clock"])
        self.stats = json.loads(str(state["stats"]))
        self.rng.bit_generator.state = json.loads(str(state["rng_state"]))


class SynapticMemory:
    """Finite-dimensional, cue-gated rapid and slow associations.

    Each button and observable power state drives a sparse random assembly.
    Temperature, light, sound and recent thermal trend modulate its gains.
    For active features k with unit L2 norm, W_i += eta*k_i*(target - kW).
    The cue-specific residual can be carried on shared output dendrites. This
    is an engineered local delta rule with an explicit teaching signal. The
    matrices are the only learned source of predictions. Projection matrices
    encode cue identity at initialization and never contain effect labels.
    """

    def __init__(self, g, rng, n_actions, fast=True, slow=True, replay=True):
        self.g = g.copy()
        self.rng = rng
        self.n_actions = n_actions
        self.capacity = int(g.get("memory_capacity", 64))
        if self.capacity < 3:
            raise ValueError("memory capacity must be at least 3")
        self.fast, self.slow, self.replay = fast, slow, replay
        k = max(2, min(self.capacity, round(self.capacity**.5*.8)))
        self.assemblies = np.empty((2, n_actions, k), dtype=np.int32)
        for power in range(2):
            for action in range(n_actions):
                self.assemblies[power, action] = rng.choice(self.capacity, k, replace=False)
        self.gains = rng.normal(0, .30, (self.capacity, 4))
        self.fast_weights = np.zeros((self.capacity, 6))
        self.slow_weights = np.zeros((self.capacity, 6))
        self.stats = dict(writes=0, reads=0, replay=0, updates=0, ops=0, weight_change=0.)

    def _cue(self, obs, action, context):
        t, light, sound, power = obs
        ids = self.assemblies[int(power >= .5), int(action)]
        context_vec = np.array([np.tanh((t-24.)/12.), light, sound, np.tanh(context)])
        signal = 1. + .4*np.tanh(self.gains[ids] @ context_vec)
        return ids, signal/np.sqrt(signal @ signal)

    def predict(self, obs, action, context=0.):
        ids, cue = self._cue(obs, action, context)
        out = cue @ self.fast_weights[ids] if self.fast else np.zeros(6)
        if self.slow:
            out += (1.-np.clip(out[-1], 0., 1.))*(cue @ self.slow_weights[ids])
        self.stats["reads"] += 1
        self.stats["ops"] += len(ids)*6*(int(self.fast)+int(self.slow))
        return out[:5], float(np.clip(out[-1], 0., 1.))

    def _update(self, matrix, ids, cue, target, eta):
        if eta <= 0:
            return
        delta = eta*cue[:, None]*(target - cue @ matrix[ids])
        matrix[ids] += delta
        self.stats["ops"] += 2*len(ids)*6
        self.stats["updates"] += int(np.count_nonzero(delta))
        self.stats["weight_change"] += float(np.sum(np.abs(delta)))

    def learn(self, obs, action, outcome, context=0.):
        ids, cue = self._cue(obs, action, context)
        target = np.append(np.asarray(outcome, dtype=float), 1.)
        if target.shape != (6,):
            raise ValueError("outcome requires four sensory differences and one intrinsic value")
        decay = self.g.get("memory_decay", .001)
        if self.fast:
            self.fast_weights *= 1.-decay
            self._update(self.fast_weights, ids, cue, target, self.g.get("binding_rate", 1.))
        if self.slow:
            self.slow_weights *= 1.-.05*decay
            # Strongly valued events leave a stronger slow trace.
            gain = self.g.get("consolidation", .04)*(.5+.5*abs(np.tanh(target[4]/20.)))
            self._update(self.slow_weights, ids, cue, target, gain)
        self.stats["writes"] += int(self.fast or self.slow)

    def offline(self, steps):
        """Sample occupied presynaptic units by salience, transfer their associations."""
        if not (self.replay and self.fast and self.slow) or steps <= 0:
            return
        salience = np.abs(self.fast_weights[:, -1])*(1.+np.tanh(np.abs(self.fast_weights[:, 4])/20.))
        if salience.sum() <= 0:
            return
        ids = self.rng.choice(self.capacity, size=int(steps), p=salience/salience.sum())
        counts = np.bincount(ids, minlength=self.capacity)
        gain = 1.-(1.-self.g.get("consolidation", .04))**counts
        delta = gain[:, None]*(self.fast_weights-self.slow_weights)
        self.slow_weights += delta
        self.stats["replay"] += len(ids)
        self.stats["updates"] += int(np.count_nonzero(delta))
        self.stats["weight_change"] += float(np.sum(np.abs(delta)))
        self.stats["ops"] += len(ids)*6

    def state(self):
        return {"assemblies": self.assemblies.copy(), "gains": self.gains.copy(),
                "fast_weights": self.fast_weights.copy(), "slow_weights": self.slow_weights.copy(),
                "rng_state": np.array(json.dumps(self.rng.bit_generator.state)),
                "stats": np.array(json.dumps(self.stats))}

    def restore(self, state):
        for field in ("assemblies", "gains", "fast_weights", "slow_weights"):
            setattr(self, field, np.asarray(state[field]).copy())
        self.stats = json.loads(str(state["stats"]))
        self.rng.bit_generator.state = json.loads(str(state["rng_state"]))


def isolated_validation(destination, trials=100):
    """Measure randomized cue/effect binding, cross-context recall and erasure.

    One synthetic intervention per presentation. Four effects are unit changes
    in a signed thermal, light or sound channel; the fifth target is the
    discomfort change calculated from the simulated pre/post temperatures.
    Labels are independent of the cue projection and of tie-break randomness.
    """
    import hashlib
    import platform
    import sqlite3
    import uuid
    from pathlib import Path

    run = Path(destination)/("isolated-"+uuid.uuid4().hex)
    run.mkdir(parents=True, exist_ok=False)
    levels = [0, 1, 2, 5, 10]
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    archive = dict()
    rows = []
    for i in range(trials):
        trial = np.random.SeedSequence([173891, i])
        condition, synapse_seed, tie_seed = trial.spawn(3)
        control = np.random.default_rng(condition)
        label = int(control.integers(4))
        action = int(control.integers(1, 5))
        obs = np.array([control.uniform(20, 44), 0., 0., 1.])
        probe = obs.copy()
        probe[0] = control.uniform(16, 48)
        outcome = np.eye(5)[[0, 0, 1, 2][label]]
        outcome[0] *= [-1, 1, 1, 1][label]
        outcome[4] = (obs[0]-24)**2-(obs[0]+outcome[0]-24)**2
        mem = SynapticMemory({}, np.random.default_rng(synapse_seed), 5, slow=False)
        tie = np.random.default_rng(tie_seed).permutation(4)

        def store_state(stage, memory):
            for name, arr in memory.state().items():
                archive.setdefault(stage+"_"+name, []).append(arr)

        store_state("initial", mem)
        for n in range(max(levels)+1):
            if n:
                mem.learn(obs, action, outcome)
            if n not in levels:
                continue
            for context, cue in [("same", obs), ("shifted_temperature", probe)]:
                prediction, confidence = mem.predict(cue, action)
                t, light, sound = prediction[:3]
                score = np.array([-t, t, light, sound])
                chosen = int(tie[np.argmax(score[tie])])
                rows.append((i, action, label, n, context, chosen, int(chosen==label),
                             confidence, json.dumps(cue.tolist()), json.dumps(outcome.tolist()),
                             json.dumps(prediction.tolist())))
        store_state("trained", mem)
        for condition_name in ("transfer_matched_encoder", "transfer_independent_encoder"):
            rec_seed = synapse_seed if condition_name.endswith("matched_encoder") else trial.spawn(1)[0]
            recipient = SynapticMemory({}, np.random.default_rng(rec_seed), 5, slow=False)
            recipient.fast_weights[:] = mem.fast_weights
            prediction, confidence = recipient.predict(obs, action)
            t, light, sound = prediction[:3]
            score = np.array([-t, t, light, sound])
            chosen = int(tie[np.argmax(score[tie])])
            rows.append((i, action, label, 10, condition_name, chosen, int(chosen==label),
                         confidence, json.dumps(obs.tolist()), json.dumps(outcome.tolist()),
                         json.dumps(prediction.tolist())))
            store_state(condition_name, recipient)
        mem.fast_weights[:] = 0.
        prediction, confidence = mem.predict(obs, action)
        chosen = int(tie[0])
        rows.append((i, action, label, 10, "erased", chosen, int(chosen==label), confidence,
                     json.dumps(obs.tolist()), json.dumps(outcome.tolist()), json.dumps(prediction.tolist())))
    np.savez_compressed(run/"states.npz", **{k: np.stack(v) for k, v in archive.items()})
    with sqlite3.connect(run/"records.sqlite") as db:
        db.execute("""CREATE TABLE run(id TEXT PRIMARY KEY, seed INTEGER, trials INTEGER,
                   python TEXT, numpy TEXT, source_sha256 TEXT, genome TEXT)""")
        db.execute("INSERT INTO run VALUES(?,?,?,?,?,?,?)", (
            run.name, 173891, trials, platform.python_version(), np.__version__, source_hash, "{}"))
        db.execute("""CREATE TABLE probe(seed_index INTEGER, action INTEGER, truth INTEGER,
                   demonstrations INTEGER, context TEXT, predicted INTEGER, correct INTEGER,
                   confidence REAL, observation_json TEXT, target_json TEXT, prediction_json TEXT,
                   PRIMARY KEY(seed_index,demonstrations,context))""")
        db.executemany("INSERT INTO probe VALUES(?,?,?,?,?,?,?,?,?,?,?)", rows)
        summary = db.execute("""SELECT context, demonstrations, SUM(correct), COUNT(*)
                    FROM probe GROUP BY context, demonstrations ORDER BY context, demonstrations""")
        print(run)
        for row in summary:
            print(*row)
    return run


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Isolated synaptic binding and erasure assay")
    parser.add_argument("--output", default="runs")
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    isolated_validation(args.output, args.trials)
