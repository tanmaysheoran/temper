import numpy as np
import pytest

from ng.neural import Circuit, SynapticMemory


OBS = np.array([44., 0., 0., 1.])
Y = np.array([-1.5, 0., 0., 0., 8.])


def test_delayed_signed_event_and_refractory_reset():
    g = dict(sensory=2, recurrent=1, value=1, motor=5, density=1., recurrent_density=0.,
             membrane_decay=.5, threshold=1., refractory=2)
    c = Circuit(g, np.random.default_rng(4), "frozen")
    edge = np.flatnonzero((c.pre == 0) & (c.post == 2))[0]
    c.delay[:] = 2
    c.weight.fill(0.)
    c.weight[edge] = 1.3
    c._external = lambda *args: np.array([1.1] + [0.]*(c.n-1))
    snapshots = []
    for _ in range(4):
        c.tick(OBS, 0, 0.)
        snapshots.append(c.detail())
    assert [s["spikes"][0] for s in snapshots] == [True, False, False, True]
    assert [s["spikes"][2] for s in snapshots] == [False, False, True, False]
    assert snapshots[2]["arrivals"][edge]
    c.reset_transient()
    c.weight[edge] = -.8
    for _ in range(3):
        c.tick(OBS, 0, 0.)
    assert c.membrane[2] == pytest.approx(-.8)
    c._external = lambda *args: np.zeros(c.n)
    c.tick(OBS, 0, 0.)
    assert c.membrane[2] == pytest.approx(-.4)


@pytest.mark.parametrize("rule,dt,mod,expected", [
    ("hebbian", 0, 1., 1), ("stdp", 1, 0., 1), ("stdp", -1, 0., -1),
    ("rstdp", 1, -.8, -1), ("rstdp", 1, 0., 0), ("three_factor", 1, .8, 1)])
def test_synaptic_rule(rule, dt, mod, expected):
    c = Circuit(dict(density=1., structural_rate=0., weight_decay=0.),
                np.random.default_rng(28), rule, {"homeostasis": False})
    i = np.flatnonzero(c.excitatory[c.pre])[0]
    c.weight[i] = .3
    if dt == 0:
        c.spikes[c.post[i]] = c.arrivals[i] = True
    elif dt == 1:
        c.edge_trace[i] = 1.
        c.spikes[c.post[i]] = True
    else:
        c.post_trace[c.post[i]] = 1.
        c.arrivals[i] = True
    c._plasticity(mod*20)
    assert np.sign(c.weight[i]-.3) == expected


def test_eligibility_bridges_time_and_ablation_resets_credit():
    for enabled in [True, False]:
        c = Circuit(dict(density=.5, structural_rate=0., weight_decay=0.),
                    np.random.default_rng(87), "rstdp", {"eligibility": enabled})
        i = np.flatnonzero(c.excitatory[c.pre])[0]
        c.edge_trace[i] = 1.
        c.spikes[c.post[i]] = True
        c._plasticity(0.)
        c.spikes[:] = c.arrivals[:] = False
        old = c.weight[i]
        c._plasticity(20.)
        assert bool(c.weight[i] > old) == enabled


def test_homeostasis_decay_pruning_recurrence_and_inhibition():
    c = Circuit(dict(weight_decay=.1, structural_rate=1., prune_threshold=1., density=.4),
                np.random.default_rng(42), "homeostatic",
                {"recurrence": False, "inhibition": False})
    assert c.excitatory.all()
    assert not np.any((c.module[c.pre] > 0) & (c.module[c.post] == 1))
    c.firing_rate.fill(.5)
    before = c.weight.copy()
    c._plasticity(0.)
    assert np.all(c.weight < before)
    c.age.fill(5)
    c._rewire()
    assert c.rewired.sum() == 1 and c.stats["rewires"] == 1
    assert len(set(zip(c.pre.tolist(), c.post.tolist()))) == len(c.pre)
    assert c.age[c.rewired] == 0


def test_snapshot_resume_exact_with_structural_events():
    g = dict(structural_rate=.6, prune_threshold=.5)
    c = Circuit(g, np.random.default_rng(61))
    for i in range(20):
        c.tick(OBS, i % 5, 1.)
    other = Circuit(g, np.random.default_rng(99))
    other.restore(c.state())
    for i in range(20):
        np.testing.assert_array_equal(c.tick(OBS, i%5, -.5), other.tick(OBS, i%5, -.5))
    for key, arr in c.state().items():
        np.testing.assert_array_equal(arr, other.state()[key])


def test_one_shot_and_causal_synaptic_erasure():
    m = SynapticMemory({}, np.random.default_rng(101), 5, slow=False)
    p, confidence = m.predict(OBS, 3)
    np.testing.assert_array_equal(p, np.zeros(5))
    assert confidence == 0.
    m.learn(OBS, 3, Y)
    out, confidence = m.predict(OBS, 3)
    np.testing.assert_allclose(out, Y)
    assert confidence == pytest.approx(1.)
    assert m.predict(np.array([24., 1., 0., 1.]), 3)[0][0] < -1.
    m.fast_weights[:] = 0
    out, confidence = m.predict(OBS, 3)
    assert not out.any() and confidence == 0.


def test_slow_only_replay_and_interference():
    m = SynapticMemory(dict(consolidation=.2, memory_capacity=8), np.random.default_rng(88), 5)
    m.learn(OBS, 1, Y)
    fast = m.fast_weights.copy()
    slow = m.slow_weights.copy()
    m.offline(64)
    assert np.linalg.norm(m.slow_weights-fast) < np.linalg.norm(slow-fast)
    only = SynapticMemory(dict(consolidation=.2), np.random.default_rng(4), 5, fast=False)
    only.learn(OBS, 1, Y)
    assert only.predict(OBS, 1)[0][0] < 0 and not only.fast_weights.any()
    silent = SynapticMemory({}, np.random.default_rng(45), 5, fast=False, slow=False)
    silent.learn(OBS, 1, Y)
    silent.offline(20)
    assert silent.predict(OBS, 1)[1] == 0.
    # Exactly overlapping codes deliberately put contradictory outcomes in competition.
    m.assemblies[1, 2] = m.assemblies[1, 1]
    m.learn(OBS, 2, -Y)
    np.testing.assert_allclose(m.predict(OBS, 1)[0], -Y)


def test_memory_seeded_replay_restores_rng_and_matrices():
    g = dict(consolidation=.08)
    a = SynapticMemory(g, np.random.default_rng(7), 6)
    a.learn(OBS, 5, Y)
    b = SynapticMemory(g, np.random.default_rng(3), 6)
    b.restore(a.state())
    for mem in [a, b]:
        mem.offline(8)
        mem.learn(OBS, 2, -Y)
    for k, v in a.state().items():
        np.testing.assert_array_equal(v, b.state()[k])
