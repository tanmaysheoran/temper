"""Phase 1 unit & invariant tests: Layer 0 substrate, 4 worlds, habits, Twin leak guard, PyTorch baselines."""

from __future__ import annotations

import numpy as np
import torch

from temper.baselines import (
    AlwaysIdlePolicy,
    ConstantActionPolicy,
    DMSOraclePolicy,
    ForagingOraclePolicy,
    PeriodicPokePolicy,
    RandomPolicy,
    SmallRNNPolicy,
    ThermalProbeOraclePolicy,
    TinyCausalTransformerPolicy,
)
from temper.config import RunConfig, SubstrateConfig, load_config, save_config
from temper.rng import make_rng, split_seed
from temper.substrate import (
    GraphTopology,
    NeuralSubstrate,
    NodeRole,
    RunningPercentileNormalizer,
    benchmark_substrate_vs_scalar,
    l2_normalize_incoming,
    make_default_topology,
    symexp,
    symlog,
)
from temper.worlds import (
    CognitiveDMSWorld,
    DMS_TASK_ID,
    DNMS_TASK_ID,
    SeasonalForagingWorld,
    TRAIN_TASK_IDS,
    ThermalEnduranceWorld,
    ThermalProbeSwapWorld,
    run_palimpsest_assay,
    run_twin_exposure_pair,
)


def test_config_roundtrip_and_seeds(tmp_path):
    cfg = RunConfig()
    cfg.validate()
    p_json = tmp_path / "cfg.json"
    p_yaml = tmp_path / "cfg.yaml"
    save_config(cfg, p_json)
    save_config(cfg, p_yaml)
    assert load_config(p_json) == cfg
    assert load_config(p_yaml) == cfg

    assert split_seed(42, "train", 1) == split_seed(42, "train", 1)
    assert split_seed(42, "train", 1) != split_seed(42, "locked", 1)


def test_homeostasis_symlog_and_l2_norm():
    vals = np.array([-1000.0, -3.5, 0.0, 0.25, 42.0])
    np.testing.assert_allclose(symexp(symlog(vals)), vals, atol=1e-10)

    normer = RunningPercentileNormalizer(decay=0.9, floor=1.0)
    scaled = normer.normalize(np.array([0.0, 10.0, 20.0, 100.0]))
    assert np.all(np.isfinite(scaled))
    assert normer.scale() > 1.0

    rng = make_rng("l2_test")
    mask = np.array([[True, True, False], [False, True, True], [False, False, False]])
    w = rng.normal(size=(3, 3))
    wn = l2_normalize_incoming(w, mask, gain=1.5)
    np.testing.assert_allclose(np.linalg.norm(wn[0]), 1.5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(wn[1]), 1.5, atol=1e-6)
    assert np.all(wn[2] == 0.0)


def test_graph_io_guardrail_and_substrate_tabula_rasa():
    rng = make_rng("topo")
    topo = make_default_topology(sensory_dim=4, motor_dim=2, hidden_count=4, max_nodes=12, rng=rng, density=0.0)
    # Even at density=0, ensure_io_paths guarantees valid I/O connectivity
    assert topo.has_io_paths()

    # Sever a motor node and confirm has_io_paths catches it and ensure_io_paths repairs it
    m0 = int(topo.motor_idx[0])
    topo.adjacency[m0, :] = False
    assert not topo.has_io_paths()
    assert topo.ensure_io_paths(rng) >= 1
    assert topo.has_io_paths()

    cfg = SubstrateConfig(max_nodes=12, sensory_dim=4, motor_dim=2, schema_nodes=0, mode="ctrnn", tabula_rasa=True)
    sub = NeuralSubstrate(topo, cfg)
    sub.reset_lifetime(make_rng("birth1"), batch_size=2)
    w1 = sub.effective_weights().copy()
    sub.reset_lifetime(make_rng("birth2"), batch_size=2)
    w2 = sub.effective_weights().copy()
    assert not np.allclose(w1, w2)
    out = sub.step(np.ones((2, 4)), substeps=2)
    assert out.shape == (2, 2)

    # Switchable LIF mode shares the exact same interface
    cfg_lif = SubstrateConfig(max_nodes=12, sensory_dim=4, motor_dim=2, schema_nodes=0, mode="lif")
    sub_lif = NeuralSubstrate(topo, cfg_lif)
    sub_lif.reset_lifetime(make_rng("lif"), batch_size=2)
    out_lif = sub_lif.step(np.full((2, 4), 2.0), substeps=3)
    assert out_lif.shape == (2, 2)
    assert set(np.unique(out_lif)).issubset({0.0, 1.0})


def test_vectorized_speedup_over_scalar():
    res = benchmark_substrate_vs_scalar(n_nodes=48, steps=200, batch_size=128, seed=11)
    assert res["speedup"] >= 50.0, f"Expected >=50x vectorization speedup, got {res}"


def test_thermal_probe_swap_and_twin_leak_guard():
    # 1. Twin parity: swap and no-swap twins share identical pre-swap observations/outcomes
    for seed in (1, 2, 3):
        w_swap = ThermalProbeSwapWorld(swap=True)
        w_noswap = ThermalProbeSwapWorld(swap=False)
        obs_s = w_swap.reset(seed)
        obs_n = w_noswap.reset(seed)
        np.testing.assert_array_equal(obs_s, obs_n)
        for t in range(w_swap.swap_probe * 8):
            act = 1 if (t % 8 == 1) else 0
            r_s = w_swap.step(act)
            r_n = w_noswap.step(act)
            np.testing.assert_array_equal(r_s.obs, r_n.obs)

    # 2. Oracle vs Habit baselines
    oracle = ThermalProbeOraclePolicy()
    idle = AlwaysIdlePolicy()
    const = ConstantActionPolicy(action=1)
    poke = PeriodicPokePolicy(action=1, period=4)

    oracle_acc, const_acc, poke_acc, idle_miss = [], [], [], []
    for seed in range(10):
        for pol, bucket in ((oracle, oracle_acc), (const, const_acc), (poke, poke_acc), (idle, idle_miss)):
            w = ThermalProbeSwapWorld(swap=True)
            obs = w.reset(seed)
            pol.reset(seed)
            done = False
            while not done:
                res = w.step(pol.act(obs))
                obs = res.obs
                done = res.done
            if pol is idle:
                bucket.append(sum(o == "miss" for o in w.outcomes) / len(w.outcomes))
            else:
                bucket.append(sum(o == "correct" for o in w.outcomes) / len(w.outcomes))

    assert np.mean(oracle_acc) >= 0.90
    assert np.mean(idle_miss) == 1.0
    assert 0.35 <= np.mean(const_acc) <= 0.65
    assert 0.35 <= np.mean(poke_acc) <= 0.65

    # 3. Identical-Twin Opposite-Experience leak guard
    # Stateless/memoryless agent CANNOT pass both twins since observations are identical at decision tick
    stateless = ConstantActionPolicy(action=1)
    pair_res = run_twin_exposure_pair(
        make_agent_fn=lambda: stateless,
        step_agent_fn=lambda ag, obs, mod, forced: ag.act(obs),
        demonstrated_button=0,
        start_cold=True,
    )
    assert not pair_res["pair_passed"]

    # Non-privileged ThermalProbeOraclePolicy DOES pass both twins cleanly
    pair_oracle = run_twin_exposure_pair(
        make_agent_fn=ThermalProbeOraclePolicy,
        step_agent_fn=lambda ag, obs, mod, forced: ag.act(obs),
        demonstrated_button=0,
        start_cold=True,
    )
    assert pair_oracle["pair_passed"]


def test_cognitive_foraging_endurance_and_palimpsest_worlds():
    # Cognitive DMS holds out both DMS and DNMS
    assert DMS_TASK_ID not in TRAIN_TASK_IDS
    assert DNMS_TASK_ID not in TRAIN_TASK_IDS
    w_dms = CognitiveDMSWorld(split="heldout_dms", n_trials=20)
    obs = w_dms.reset(5)
    oracle_dms = DMSOraclePolicy(w_dms)
    done = False
    while not done:
        res = w_dms.step(oracle_dms.act(obs))
        obs = res.obs
        done = res.done
    assert all(w_dms.trial_outcomes)

    # Seasonal Foraging oracle outperforms random
    w_f = SeasonalForagingWorld(grid_size=16, steps_per_season=100, n_seasons=4, random_explore_prob=0.0)
    obs = w_f.reset(1)
    f_oracle = ForagingOraclePolicy(w_f)
    done = False
    while not done:
        res = w_f.step(f_oracle.act(obs))
        obs = res.obs
        done = res.done
    assert w_f.correct_items > w_f.wrong_items
    assert w_f.wall_hits == 0

    # Thermal Endurance runs cleanly
    w_e = ThermalEnduranceWorld(horizon=96)
    obs = w_e.reset(7)
    assert obs.shape == (ThermalEnduranceWorld.obs_dim,)
    r = w_e.step(0)
    assert np.isfinite(r.drive)

    # Palimpsest smoke test using a tiny unbounded linear outer-product memory
    mat = np.zeros((16, 32))
    res_p = run_palimpsest_assay(
        memory_write_fn=lambda k, v: mat.__iadd__(np.outer(v, k)),
        memory_query_fn=lambda q: mat @ q,
        memory_reset_fn=lambda rng: mat.fill(0.0),
        key_dim=32,
        val_dim=16,
        distractor_counts=(10, 50),
        n_trials=3,
        seed=0,
    )
    assert 0.0 <= res_p.accuracies_by_d[50] <= 1.0


def test_pytorch_cpu_baselines():
    torch.set_num_threads(1)
    rnn = SmallRNNPolicy(obs_dim=12, action_dim=3, hidden_dim=16, cell="gru")
    rnn.reset_state()
    a1 = rnn.act(np.zeros(12))
    assert a1 in (0, 1, 2)
    flat = rnn.get_flat_params()
    rnn.set_flat_params(flat * 0.5)
    np.testing.assert_allclose(rnn.get_flat_params(), flat * 0.5, atol=1e-6)

    tfm = TinyCausalTransformerPolicy(obs_dim=12, action_dim=3, d_model=16, nhead=1, d_ff=32, context_len=64)
    tfm.reset_state()
    for _ in range(5):
        a2 = tfm.act(np.ones(12))
        assert a2 in (0, 1, 2)
    seq = torch.randn(2, 10, 12)
    logits = tfm.forward_sequence(seq)
    assert logits.shape == (2, 10, 3)
    loss = logits.sum()
    loss.backward()
