"""Falsifiable Proof-Gate runners (Gates 0-4) with paired ablations and seed-level CIs."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from temper.agent import AgentGenome, TemperAgent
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
from temper.config import CascadeConfig, PlasticityConfig, RunConfig, SubstrateConfig
from temper.evolution import AntitheticOpenAIES, CPUPoolEvaluator, RunStore, pin_cpu_threads
from temper.plasticity import BennaFusiCascade
from temper.rng import split_seed
from temper.substrate import benchmark_substrate_vs_scalar
from temper.worlds import (
    CognitiveDMSWorld,
    SeasonalForagingWorld,
    ThermalProbeConfig,
    ThermalProbeSwapWorld,
    run_palimpsest_assay,
    run_twin_exposure_pair,
)
from .interventions import bootstrap_ci, paired_delta_ci
from .twin_test import evaluate_agent_twin_test


def _eval_thermal_probe_policy(policy_fn, seed: int, swap: bool = True) -> dict[str, float]:
    w = ThermalProbeSwapWorld(swap=swap, config=ThermalProbeConfig(n_probes=32))
    obs = w.reset(seed)
    done = False
    while not done:
        act = policy_fn(obs, w.last_modulator)
        res = w.step(act)
        obs = res.obs
        done = res.done
    n = max(len(w.outcomes), 1)
    correct = sum(o == "correct" for o in w.outcomes)
    wrong = sum(o == "wrong" for o in w.outcomes)
    miss = sum(o == "miss" for o in w.outcomes)
    swap_idx = w.swap_probe
    post = w.outcomes[swap_idx : swap_idx + 8]
    post_acc = sum(o == "correct" for o in post) / max(len(post), 1)
    return {
        "accuracy": correct / n,
        "wrong_rate": wrong / n,
        "miss_rate": miss / n,
        "post_swap_8_acc": post_acc,
    }


def run_gate_0(out_dir: str | Path, root_seed: int = 4042) -> dict[str, Any]:
    """Gate 0: Vectorized CPU throughput, 4-world oracles, anti-cheat habits, Twin-Test leak check."""
    pin_cpu_threads()
    store = RunStore(out_dir)
    t0 = time.perf_counter()

    speed = benchmark_substrate_vs_scalar(n_nodes=48, steps=200, batch_size=128, seed=11)

    # Thermal probe baselines
    oracle = ThermalProbeOraclePolicy()
    const = ConstantActionPolicy(action=1)
    poke = PeriodicPokePolicy(action=1, period=4)
    idle = AlwaysIdlePolicy()
    rand = RandomPolicy(action_dim=3, seed=7)

    thermal_scores: dict[str, list[float]] = {k: [] for k in ("oracle", "const", "poke", "idle_miss", "random")}
    for s in range(12):
        seed = split_seed(root_seed, "locked", "g0_therm", s)
        oracle.reset(seed)
        thermal_scores["oracle"].append(_eval_thermal_probe_policy(lambda o, m: oracle.act(o), seed)["accuracy"])
        thermal_scores["const"].append(_eval_thermal_probe_policy(lambda o, m: const.act(o), seed)["accuracy"])
        poke.reset(seed)
        thermal_scores["poke"].append(_eval_thermal_probe_policy(lambda o, m: poke.act(o), seed)["accuracy"])
        thermal_scores["idle_miss"].append(_eval_thermal_probe_policy(lambda o, m: idle.act(o), seed)["miss_rate"])
        rand.reset(seed)
        thermal_scores["random"].append(_eval_thermal_probe_policy(lambda o, m: rand.act(o), seed)["accuracy"])

    # Cognitive DMS oracle
    dms_acc = []
    for s in range(6):
        w_dms = CognitiveDMSWorld(split="heldout_dms", n_trials=24)
        obs = w_dms.reset(split_seed(root_seed, "locked", "g0_dms", s))
        o_dms = DMSOraclePolicy(w_dms)
        done = False
        while not done:
            res = w_dms.step(o_dms.act(obs))
            obs = res.obs
            done = res.done
        dms_acc.append(float(np.mean(w_dms.trial_outcomes)))

    # Seasonal Foraging oracle vs random
    forg_oracle, forg_rand = [], []
    for s in range(6):
        seed = split_seed(root_seed, "locked", "g0_forg", s)
        wf = SeasonalForagingWorld(grid_size=16, steps_per_season=120, n_seasons=4)
        obs = wf.reset(seed)
        fo = ForagingOraclePolicy(wf)
        done = False
        while not done:
            res = wf.step(fo.act(obs))
            obs = res.obs
            done = res.done
        forg_oracle.append(wf.correct_items / max(wf.correct_items + wf.wrong_items, 1))

        wf2 = SeasonalForagingWorld(grid_size=16, steps_per_season=120, n_seasons=4)
        obs2 = wf2.reset(seed)
        rp = RandomPolicy(3, seed=seed)
        done = False
        while not done:
            res = wf2.step(rp.act(obs2))
            obs2 = res.obs
            done = res.done
        forg_rand.append(wf2.correct_items / max(wf2.correct_items + wf2.wrong_items, 1))

    # Twin-Test leak guard: random newborn reset at cue must score 0% pair pass; oracle passes 100%
    cfg = RunConfig(
        seed=root_seed,
        substrate=SubstrateConfig(max_nodes=24, sensory_dim=12, motor_dim=3, schema_nodes=4),
    )
    blank_genome = AgentGenome.from_vector(np.zeros(AgentGenome.vector_dim(24)), 24)
    twin_newborn_reset = evaluate_agent_twin_test(
        cfg, blank_genome, n_seeds=8, intervention="newborn_reset_at_cue", root_seed=root_seed
    )
    twin_oracle_passed = all(
        run_twin_exposure_pair(
            make_agent_fn=ThermalProbeOraclePolicy,
            step_agent_fn=lambda ag, obs, mod, forced: ag.act(obs),
            demonstrated_button=b,
            start_cold=sc,
        )["pair_passed"]
        for b in (0, 1)
        for sc in (True, False)
    )

    elapsed = time.perf_counter() - t0
    passed = (
        speed["speedup"] >= 40.0
        and float(np.mean(thermal_scores["oracle"])) >= 0.90
        and float(np.mean(dms_acc)) >= 0.95
        and float(np.mean(forg_oracle)) >= 0.90
        and float(np.mean(thermal_scores["idle_miss"])) == 1.0
        and twin_newborn_reset["pair_accuracy"] == 0.0
        and twin_oracle_passed
    )
    summary = {
        "gate": 0,
        "passed": bool(passed),
        "elapsed_s": elapsed,
        "speed_benchmark": speed,
        "thermal": {k: float(np.mean(v)) for k, v in thermal_scores.items()},
        "dms_oracle_acc": float(np.mean(dms_acc)),
        "foraging_oracle_purity": float(np.mean(forg_oracle)),
        "foraging_random_purity": float(np.mean(forg_rand)),
        "twin_newborn_reset_pair_acc": twin_newborn_reset["pair_accuracy"],
        "twin_oracle_passed": twin_oracle_passed,
    }
    store.save_manifest(cfg.to_dict())
    store.save_artifact("gate0_summary", summary)
    store.close()
    return summary


# ---- Gate 1 helpers (Top-level functions for fork multiprocessing) ----

def _gate1_eval_candidate(task: tuple[np.ndarray, int, dict[str, Any]]) -> float:
    theta, cand_seed, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    genome = AgentGenome.from_vector(theta, cfg.substrate.max_nodes)
    twin_scores = []
    # Score on Twin Exposure (both buttons & temps)
    for idx in range(spec["twin_trials"]):
        b = idx % 2
        sc = (idx // 2) % 2 == 0
        bs = split_seed(cand_seed, "twin", idx)

        def _make(bs_=bs):
            return TemperAgent(cfg, genome, intervention="intact", birth_seed=bs_)

        def _step(ag: TemperAgent, obs: np.ndarray, mod: float, forced: bool, btn=b):
            if forced:
                return ag.act(obs, mod, forced_action=1 + btn, record_trace=True, salience=1.0)
            if abs(mod) > 1e-9:
                return ag.act(obs, mod, record_trace=False, salience=1.0)
            return ag.act(obs, 0.0, record_trace=bool(obs[11] > 0.5), salience=0.0)

        res = run_twin_exposure_pair(
            make_agent_fn=_make,
            step_agent_fn=_step,
            demonstrated_button=b,
            start_cold=sc,
            seed=bs,
        )
        # Smooth shaping: credit individual twin accuracy + bonus when BOTH pass
        pair_score = 0.35 * (float(res["correct_a"]) + float(res["correct_b"])) + 0.30 * float(res["pair_passed"])
        twin_scores.append(pair_score)

    # Also score on ThermalProbeSwapWorld (20-probe swap episodes) weighting both full accuracy & post-swap recovery
    swap_scores = []
    for p_idx in range(spec["probe_episodes"]):
        bs = split_seed(cand_seed, "birth", p_idx)
        room_seed = split_seed(cand_seed, "train", p_idx)
        ag = TemperAgent(cfg, genome, intervention="intact", birth_seed=bs)
        w = ThermalProbeSwapWorld(
            swap=True,
            config=ThermalProbeConfig(n_probes=20, swap_min_probe=6, swap_max_probe=12),
        )
        obs = w.reset(room_seed)
        done = False
        while not done:
            act = ag.act(
                obs,
                w.last_modulator,
                record_trace=bool(obs[11] > 0.5),
                salience=abs(w.last_modulator),
            )
            r = w.step(act)
            obs = r.obs
            done = r.done
        acc = sum(o == "correct" for o in w.outcomes) / max(len(w.outcomes), 1)
        post = w.outcomes[w.swap_probe : w.swap_probe + 8]
        post_acc = sum(o == "correct" for o in post) / max(len(post), 1)
        swap_scores.append(0.5 * acc + 0.5 * post_acc)

    return float(0.5 * np.mean(twin_scores) + 0.5 * np.mean(swap_scores))


def _gate1_eval_rnn_candidate(task: tuple[np.ndarray, int, dict[str, Any]]) -> float:
    theta, cand_seed, spec = task
    pol = SmallRNNPolicy(obs_dim=12, action_dim=3, hidden_dim=spec["rnn_hidden"], cell="gru")
    pol.set_flat_params(theta)
    accs = []
    for p_idx in range(spec["probe_episodes"]):
        pol.reset_state()
        w = ThermalProbeSwapWorld(
            swap=True,
            config=ThermalProbeConfig(n_probes=20, swap_min_probe=6, swap_max_probe=12),
        )
        obs = w.reset(split_seed(cand_seed, "train", p_idx))
        done = False
        while not done:
            r = w.step(pol.act(obs))
            obs = r.obs
            done = r.done
        accs.append(sum(o == "correct" for o in w.outcomes) / max(len(w.outcomes), 1))
    return float(np.mean(accs))


def _run_palimpsest_suite(root_seed: int, key_dim: int = 8192, val_dim: int = 8, n_trials: int = 16) -> dict[str, Any]:
    """Compare Benna-Fusi m=5 cascade vs scalar m=1 and forgetting_off on 1,000-distractor Palimpsest."""
    results = {}
    configs = {
        "benna_fusi_m5": CascadeConfig(depth=5, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.001, event_triggered=False, max_bound=2.0),
        "scalar_m1_fast": CascadeConfig(depth=1, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.25, event_triggered=False, max_bound=2.0),
        "scalar_m1_slow": CascadeConfig(depth=1, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.001, event_triggered=False, max_bound=2.0),
        "benna_fusi_no_forget": CascadeConfig(depth=5, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.0, event_triggered=False, max_bound=2.0),
    }
    for name, c_cfg in configs.items():
        # Write gain calibrated for bounded steady-state SNR without clipping
        eta = 0.04 if "slow" in name else 0.20
        cascade = BennaFusiCascade((val_dim, key_dim), c_cfg)
        res = run_palimpsest_assay(
            memory_write_fn=lambda k, v, cas=cascade, lr=eta: cas.apply_update(lr * np.outer(v, k)),
            memory_query_fn=lambda q, cas=cascade: cas.efficacy @ q,
            memory_reset_fn=lambda rng, cas=cascade: cas.reset(np.zeros((val_dim, key_dim))),
            key_dim=key_dim,
            val_dim=val_dim,
            distractor_counts=(10, 100, 500, 1000),
            cue_noise=0.05,
            n_trials=n_trials,
            seed=split_seed(root_seed, "locked", f"pal_{name}"),
        )
        results[name] = {
            "acc": {str(k): v for k, v in res.accuracies_by_d.items()},
            "snr": {str(k): v for k, v in res.snr_by_d.items()},
            "trials_1000": list(res.trial_accs_by_d[1000]),
        }
    return results


def _gate1_foraging_eval_candidate(task: tuple[np.ndarray, int, dict[str, Any]]) -> float:
    theta, cand_seed, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    genome = AgentGenome.from_vector(theta, cfg.substrate.max_nodes)
    scores = []
    for ep in range(2):
        bs = split_seed(cand_seed, "birth", "forg", ep)
        rs = split_seed(cand_seed, "train", "forg", ep)
        ag = TemperAgent(cfg, genome, intervention="intact", birth_seed=bs)
        wf = SeasonalForagingWorld(grid_size=10, n_items_per_color=20, steps_per_season=150, n_seasons=4, random_explore_prob=0.02)
        obs = wf.reset(rs)
        done = False
        while not done:
            act = ag.select_and_record(obs, record_trace=True)
            r = wf.step(act)
            mod = float(r.info["modulator"])
            if not r.info.get("random_action", False) and abs(mod) > 1e-9:
                ag.apply_feedback(mod, salience=abs(mod))
            obs = r.obs
            done = r.done
        total = wf.correct_items + wf.wrong_items
        purity = wf.correct_items / max(total, 1)
        score = (wf.correct_items - wf.wrong_items) + 6.0 * purity - 0.1 * wf.wall_hits
        scores.append(score)
    return float(np.mean(scores))


def _eval_foraging_seasonal(cfg: RunConfig, genome: AgentGenome, seed: int, n_episodes: int = 8) -> dict[str, float]:
    purities, net_scores, wall_rates = [], [], []
    for ep in range(n_episodes):
        bs = split_seed(seed, "locked", "forg_b", ep)
        rs = split_seed(seed, "locked", "forg_r", ep)
        ag = TemperAgent(cfg, genome, intervention="intact", birth_seed=bs)
        wf = SeasonalForagingWorld(grid_size=10, n_items_per_color=20, steps_per_season=150, n_seasons=4, random_explore_prob=0.02)
        obs = wf.reset(rs)
        done = False
        while not done:
            act = ag.select_and_record(obs, record_trace=True)
            r = wf.step(act)
            mod = float(r.info["modulator"])
            if not r.info.get("random_action", False) and abs(mod) > 1e-9:
                ag.apply_feedback(mod, salience=abs(mod))
            obs = r.obs
            done = r.done
        total_items = wf.correct_items + wf.wrong_items
        purities.append(wf.correct_items / max(total_items, 1))
        net_scores.append(float(wf.correct_items - wf.wrong_items))
        wall_rates.append(float(wf.wall_hits))
    return {
        "purity": float(np.mean(purities)),
        "net_items": float(np.mean(net_scores)),
        "wall_hits": float(np.mean(wall_rates)),
    }


def run_gate_1(
    out_dir: str | Path,
    *,
    root_seed: int = 4042,
    n_seeds: int = 4,
    generations: int = 35,
    population: int = 24,
    workers: int = 4,
) -> dict[str, Any]:
    """Gate 1: Tabula-rasa ErrorGatedABCD Twin Test, Swap Recovery, RNN baseline & 1,000-Distractor Palimpsest."""
    pin_cpu_threads()
    t0 = time.perf_counter()
    store = RunStore(out_dir)

    cfg = RunConfig(
        seed=root_seed,
        substrate=SubstrateConfig(
            max_nodes=24,
            sensory_dim=12,
            motor_dim=3,
            schema_nodes=4,
            tabula_rasa=True,
            init_weight_scale=0.15,
            l2_norm=True,
            l2_gain=1.2,
        ),
        cascade=CascadeConfig(depth=5, beta=4.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.01, event_triggered=True),
        plasticity=PlasticityConfig(rule="error_gated_abcd", trace_decay=0.85, quiesce_on_positive=False),
    )
    store.save_manifest(cfg.to_dict())

    dim = AgentGenome.vector_dim(cfg.substrate.max_nodes)
    pool = CPUPoolEvaluator(workers=workers)

    seed_reports = []
    intact_twin_accs = []
    no_plast_twin_accs = []
    reset_twin_accs = []
    intact_swap_accs = []
    rnn_swap_accs = []

    try:
        for s_idx in range(n_seeds):
            es_seed = split_seed(root_seed, "train", "g1_es", s_idx)
            init_mean = AgentGenome.default_init_vector(cfg.substrate.max_nodes, motor_dim=3, wait_action_idx=0)

            es = AntitheticOpenAIES(dim=dim, population=population, sigma=0.16, lr=0.06, seed=es_seed, init_mean=init_mean)
            spec = {"config": cfg.to_dict(), "twin_trials": 4, "probe_episodes": 3}

            for gen in range(generations):
                cands, eps = es.ask()
                tasks = [(cands[i], split_seed(es_seed, "train", gen, i), spec) for i in range(population)]
                fits = np.asarray(pool.map(_gate1_eval_candidate, tasks), dtype=np.float64)
                stats = es.tell(cands, eps, fits)
                store.log_generation(s_idx, gen, stats, es.best_theta.tolist(), es.best_fitness)

            winner = AgentGenome.from_vector(es.mean, cfg.substrate.max_nodes)

            # Locked evaluations for this training seed
            ev_intact = evaluate_agent_twin_test(cfg, winner, n_seeds=12, intervention="intact", root_seed=split_seed(root_seed, "locked", s_idx))
            ev_noplast = evaluate_agent_twin_test(cfg, winner, n_seeds=12, intervention="plasticity_off_before_exposure", root_seed=split_seed(root_seed, "locked", s_idx))
            ev_reset = evaluate_agent_twin_test(cfg, winner, n_seeds=8, intervention="newborn_reset_at_cue", root_seed=split_seed(root_seed, "locked", s_idx))

            intact_twin_accs.append(ev_intact["pair_accuracy"])
            no_plast_twin_accs.append(ev_noplast["pair_accuracy"])
            reset_twin_accs.append(ev_reset["pair_accuracy"])

            # Held-out ThermalProbeSwapWorld evaluation
            swap_scores = []
            for p_i in range(16):
                bs = split_seed(root_seed, "locked", "swap_birth", s_idx, p_i)
                rs = split_seed(root_seed, "locked", "swap_room", s_idx, p_i)
                ag = TemperAgent(cfg, winner, intervention="intact", birth_seed=bs)
                res = _eval_thermal_probe_policy(
                    lambda o, m, a=ag: a.act(o, m, record_trace=bool(o[11] > 0.5), salience=abs(m)),
                    rs,
                    swap=True,
                )
                swap_scores.append(res["accuracy"])
            intact_swap_accs.append(float(np.mean(swap_scores)))

            # Matched ES-trained SmallRNN baseline (trimmed pop/gen budget for fast 4-core CPU check)
            rnn_proto = SmallRNNPolicy(obs_dim=12, action_dim=3, hidden_dim=8, cell="gru")
            rnn_dim = rnn_proto.param_count()
            rnn_pop = min(16, population)
            rnn_gens = min(20, generations)
            rnn_es = AntitheticOpenAIES(dim=rnn_dim, population=rnn_pop, sigma=0.15, lr=0.05, seed=split_seed(root_seed, "train", "rnn", s_idx))
            rnn_spec = {"rnn_hidden": 8, "probe_episodes": 3}
            for gen in range(rnn_gens):
                rcands, reps = rnn_es.ask()
                rtasks = [(rcands[i], split_seed(es_seed, "train", "rnn", gen, i), rnn_spec) for i in range(rnn_pop)]
                rfits = np.asarray(pool.map(_gate1_eval_rnn_candidate, rtasks), dtype=np.float64)
                rnn_es.tell(rcands, reps, rfits)
            rnn_proto.set_flat_params(rnn_es.mean)
            rnn_scores = []
            for p_i in range(16):
                rs = split_seed(root_seed, "locked", "swap_room", s_idx, p_i)
                rnn_proto.reset_state()
                res = _eval_thermal_probe_policy(lambda o, m, p=rnn_proto: p.act(o), rs, swap=True)
                rnn_scores.append(res["accuracy"])
            rnn_swap_accs.append(float(np.mean(rnn_scores)))

            seed_reports.append({
                "seed_idx": s_idx,
                "best_train_fitness": float(es.best_fitness),
                "twin_intact": ev_intact,
                "twin_no_plast": ev_noplast,
                "twin_reset": ev_reset,
                "swap_acc_intact": intact_swap_accs[-1],
                "swap_acc_rnn": rnn_swap_accs[-1],
                "winner_rule": winner.rule_params.__dict__,
            })
    finally:
        pool.close()

    # Sub-gate 1B: 1,000-Distractor Palimpsest across independent trial blocks
    pal_suite = _run_palimpsest_suite(root_seed, key_dim=8192, val_dim=8, n_trials=16)
    m5_trials = np.asarray(pal_suite["benna_fusi_m5"]["trials_1000"], dtype=np.float64)
    m1_trials = np.asarray(pal_suite["scalar_m1_fast"]["trials_1000"], dtype=np.float64)
    pal_m5_1000 = [float(np.mean(blk)) for blk in np.array_split(m5_trials, 4)]
    pal_m1_1000 = [float(np.mean(blk)) for blk in np.array_split(m1_trials, 4)]
    pal_delta_ci = paired_delta_ci(pal_m5_1000, pal_m1_1000, seed=root_seed)

    # Sub-gate 1C: Yaman Seasonal Foraging Polarity Flip (tabula rasa + quiesce_on_positive comparison)
    forg_cfg_q = RunConfig(
        seed=root_seed,
        substrate=SubstrateConfig(max_nodes=20, sensory_dim=10, motor_dim=3, schema_nodes=2, tabula_rasa=True, init_weight_scale=0.15, l2_norm=True),
        cascade=CascadeConfig(depth=3, beta=4.0, forget_rate=0.05, event_triggered=True),
        plasticity=PlasticityConfig(rule="error_gated_abcd", trace_decay=0.0, quiesce_on_positive=True),
    )
    forg_cfg_sym = replace(forg_cfg_q, plasticity=replace(forg_cfg_q.plasticity, quiesce_on_positive=False))
    forg_dim = AgentGenome.vector_dim(20)
    forg_pool = CPUPoolEvaluator(workers=workers)
    forg_q_purities, forg_sym_purities = [], []
    try:
        for f_seed in range(min(2, n_seeds)):
            for f_cfg, bucket in ((forg_cfg_q, forg_q_purities), (forg_cfg_sym, forg_sym_purities)):
                fes_seed = split_seed(root_seed, "train", "forg", f_seed, int(f_cfg.plasticity.quiesce_on_positive))
                init_f = AgentGenome.default_init_vector(20, motor_dim=3, wait_action_idx=None)
                init_f[37 + 18] = 0.35  # gentle initial straight-motion prior (action 1)
                fes = AntitheticOpenAIES(dim=forg_dim, population=20, sigma=0.18, lr=0.06, seed=fes_seed, init_mean=init_f)
                fspec = {"config": f_cfg.to_dict()}
                for fgen in range(min(24, generations)):
                    fcands, feps = fes.ask()
                    ftasks = [(fcands[i], split_seed(fes_seed, "train", fgen, i), fspec) for i in range(20)]
                    ffits = np.asarray(forg_pool.map(_gate1_foraging_eval_candidate, ftasks), dtype=np.float64)
                    fes.tell(fcands, feps, ffits)
                fwinner = AgentGenome.from_vector(fes.mean, 20)
                fev = _eval_foraging_seasonal(f_cfg, fwinner, split_seed(root_seed, "locked", "forg", f_seed), n_episodes=6)
                bucket.append(fev["purity"])
    finally:
        forg_pool.close()

    twin_ci = bootstrap_ci(intact_twin_accs, seed=root_seed)
    twin_delta_ci = paired_delta_ci(intact_twin_accs, no_plast_twin_accs, seed=root_seed)
    swap_ci = bootstrap_ci(intact_swap_accs, seed=root_seed)

    passed = (
        twin_ci["mean"] >= 0.85
        and float(np.mean(no_plast_twin_accs)) <= 0.15
        and float(np.mean(reset_twin_accs)) == 0.0
        and twin_delta_ci["ci_low"] > 0.0
        and swap_ci["mean"] >= 0.65
        and float(np.mean(pal_m5_1000)) >= 0.80
        and pal_delta_ci["ci_low"] > 0.0
        and float(np.mean(forg_q_purities)) > 0.55
    )

    summary = {
        "gate": 1,
        "passed": bool(passed),
        "elapsed_s": time.perf_counter() - t0,
        "twin_intact_ci": twin_ci,
        "twin_no_plast_mean": float(np.mean(no_plast_twin_accs)),
        "twin_newborn_reset_mean": float(np.mean(reset_twin_accs)),
        "twin_causal_delta_ci": twin_delta_ci,
        "swap_intact_ci": swap_ci,
        "swap_rnn_mean": float(np.mean(rnn_swap_accs)),
        "palimpsest_suite": {
            k: {"acc": v["acc"], "snr": v["snr"]} for k, v in pal_suite.items()
        },
        "palimpsest_1000_m5_mean": float(np.mean(pal_m5_1000)),
        "palimpsest_1000_m1_mean": float(np.mean(pal_m1_1000)),
        "palimpsest_m5_vs_m1_ci": pal_delta_ci,
        "foraging_quiesce_pos_purity": float(np.mean(forg_q_purities)),
        "foraging_symmetric_purity": float(np.mean(forg_sym_purities)),
        "seeds": seed_reports,
    }
    store.save_artifact("gate1_summary", summary)
    store.close()
    return summary
