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
from temper.config import CMSConfig, CascadeConfig, DevelopmentConfig, PlasticityConfig, RunConfig, StructuralConfig, SubstrateConfig
from temper.development import NDPGenome, NeuralDevelopmentalProgram, SpontaneousActivityPhase
from temper.evolution import AntitheticOpenAIES, CPUPoolEvaluator, MAPElitesArchive, RunStore, pin_cpu_threads
from temper.memory import ContinuumMemorySystem
from temper.plasticity import BennaFusiCascade
from temper.rng import split_seed
from temper.substrate import NodeRole, benchmark_substrate_vs_scalar, make_default_topology
from temper.world_model import IntrinsicCuriosityModule
from temper.worlds import (
    CognitiveDMSWorld,
    DynamicTaskGenerator,
    SeasonalForagingWorld,
    TRAIN_TASK_IDS,
    TaskDescriptor,
    ThermalEnduranceWorld,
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


def _make_regime_shift_topology(seed: int, max_nodes: int = 24, sensory_dim: int = 12, motor_dim: int = 5) -> Any:
    """Create a sparse neonatal Context-A topology with 7 clean dormant reserve association slots."""
    rng = np.random.default_rng(seed)
    topo = make_default_topology(
        sensory_dim=sensory_dim,
        motor_dim=motor_dim,
        hidden_count=0,
        max_nodes=max_nodes,
        rng=rng,
        density=0.0,
        schema_count=0,
    )
    m_idx, s_idx = topo.motor_idx, topo.sensory_idx
    for m in (m_idx[1], m_idx[2]):
        for s in (s_idx[0], s_idx[2]):
            topo.adjacency[int(m), int(s)] = True
    topo.enforce_structural_constraints()
    topo.ensure_io_paths(rng)
    return topo


def _eval_bottleneck_swap_episode(
    cfg: RunConfig,
    genome: AgentGenome,
    birth_seed: int,
    room_seed: int,
    mode: str = "intact",
) -> dict[str, Any]:
    """Run one 4-Button Dual-Regime Shift lifetime under causal structural intervention."""
    topo = _make_regime_shift_topology(birth_seed, max_nodes=cfg.substrate.max_nodes, motor_dim=5)
    ep_cfg = cfg
    if mode == "growth_only_no_prune":
        ep_cfg = replace(cfg, structural=replace(cfg.structural, prune_fraction=0.0))
    intervention = "structural_off_from_birth" if mode == "structural_off_from_birth" else "intact"

    ag = TemperAgent(ep_cfg, genome, topology=topo, intervention=intervention, birth_seed=birth_seed)
    wrng = np.random.default_rng(split_seed(room_seed, "regime_shift"))
    flip_a, flip_b = bool(wrng.integers(0, 2)), bool(wrng.integers(0, 2))
    map_a = {0: 1, 1: 2} if not flip_a else {0: 2, 1: 1}
    map_b = {0: 3, 1: 4} if not flip_b else {0: 4, 1: 3}
    n_pre, n_post = 12, 36
    pre_ok, post_ok = 0, 0
    for p in range(n_pre + n_post):
        if p == n_pre and mode == "structural_off_at_shift":
            ag.freeze_structural()
        is_hot = int(wrng.integers(0, 2))
        target = (map_a if p < n_pre else map_b)[is_hot]
        obs = np.zeros(12, dtype=np.float64)
        obs[2 if is_hot else 0] = 1.0
        obs[5] = 1.0 if is_hot else -1.0
        obs[7] = 1.0
        obs[11] = 1.0
        ag.reset_for_new_episode_keep_memory()
        act = ag.select_and_record(obs, record_trace=True, substeps=4)
        ok = act == target
        ag.apply_feedback(1.0 if ok else -1.0, salience=1.0)
        if p < n_pre:
            pre_ok += int(ok)
        else:
            post_ok += int(ok)

    pre_acc = pre_ok / n_pre
    post_acc = post_ok / n_post
    counts = dict(ag.structural_controller.counts) if ag.structural_controller is not None else {}
    return {
        "pre_acc": float(pre_acc),
        "post_acc": float(post_acc),
        "full_acc": float((pre_ok + post_ok) / (n_pre + n_post)),
        "mitosis": int(counts.get("mitosis", 0)),
        "prune_edge": int(counts.get("prune_edge", 0)),
        "final_edges": int(ag.topology.active_edge_count),
        "final_active_nodes": int(ag.topology.active_node_count),
    }


def _gate2_eval_candidate(task: tuple[np.ndarray, int, dict[str, Any]]) -> float:
    theta, cand_seed, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    genome = AgentGenome.from_vector(theta, cfg.substrate.max_nodes)
    scores = []
    for p_idx in range(spec["episodes"]):
        bs = split_seed(cand_seed, "birth", "g2", p_idx)
        rs = split_seed(cand_seed, "train", "g2", p_idx)
        res = _eval_bottleneck_swap_episode(cfg, genome, bs, rs, mode="intact")
        scores.append(0.25 * res["pre_acc"] + 0.75 * res["post_acc"] - 0.001 * res["final_edges"])
    return float(np.mean(scores))


def run_gate_2(
    out_dir: str | Path,
    *,
    root_seed: int = 4042,
    n_seeds: int = 4,
    generations: int = 16,
    population: int = 20,
    workers: int = 4,
) -> dict[str, Any]:
    """Gate 2: NDP Size-Invariance & Zero Collapse + SMGrNN Dual-Regime Rewiring."""
    pin_cpu_threads()
    t0 = time.perf_counter()
    store = RunStore(out_dir)

    # Sub-gate 2A: Size-invariant NDP + Spontaneous Activity across 12 seeds (N=24 and N=36)
    dev_cfg = DevelopmentConfig(
        enabled=True,
        embed_dim=8,
        hidden_dim=16,
        mp_steps=2,
        wiring_cost_weight=0.12,
        sa_steps=16,
        edge_threshold=0.48,
    )
    ndp_dim = NDPGenome.vector_dim(dev_cfg)
    ndp_rng = np.random.default_rng(split_seed(root_seed, "init", "ndp"))
    ndp_vec = ndp_rng.normal(0.0, 0.25, size=ndp_dim)
    ndp_genome = NDPGenome.from_vector(ndp_vec, dev_cfg)

    base_genome_24 = AgentGenome.from_vector(AgentGenome.default_init_vector(24, motor_dim=3, wait_action_idx=0), 24)
    cfg_2a = RunConfig(
        seed=root_seed,
        substrate=SubstrateConfig(max_nodes=24, sensory_dim=12, motor_dim=3, schema_nodes=4),
        development=dev_cfg,
    )

    ndp_24_costs, ndp_36_costs = [], []
    ndp_collapses = 0
    for s_idx in range(12):
        srng24 = np.random.default_rng(split_seed(root_seed, "locked", "ndp24", s_idx))
        srng36 = np.random.default_rng(split_seed(root_seed, "locked", "ndp36", s_idx))
        b24 = make_default_topology(12, 3, hidden_count=5, max_nodes=24, rng=srng24, density=0.0, schema_count=4)
        b36 = make_default_topology(12, 3, hidden_count=17, max_nodes=36, rng=srng36, density=0.0, schema_count=4)

        ag24 = TemperAgent(cfg_2a, base_genome_24, topology=b24, birth_seed=split_seed(root_seed, "birth", "ndp24", s_idx), ndp_genome=ndp_genome)
        t36, _ = NeuralDevelopmentalProgram(dev_cfg, ndp_genome).develop(b36, srng36)
        ndp_24_costs.append(ag24.topology.wiring_cost(normalized=True))
        ndp_36_costs.append(t36.wiring_cost(normalized=True))
        if (
            ag24.topology.active_edge_count == 0
            or not ag24.topology.has_io_paths()
            or t36.active_edge_count == 0
            or not t36.has_io_paths()
            or not np.all(np.isfinite(ag24.cascade.efficacy))
        ):
            ndp_collapses += 1

    # Sub-gate 2B: SMGrNN 4-Button Dual-Regime Shift (4 seeds)
    cfg_2b = RunConfig(
        seed=root_seed,
        substrate=SubstrateConfig(
            max_nodes=24,
            sensory_dim=12,
            motor_dim=5,
            schema_nodes=0,
            tabula_rasa=True,
            init_weight_scale=0.08,
            l2_norm=True,
            l2_gain=1.5,
        ),
        cascade=CascadeConfig(depth=5, beta=4.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.01, event_triggered=True),
        plasticity=PlasticityConfig(rule="error_gated_abcd", trace_decay=0.85, quiesce_on_positive=False),
        structural=StructuralConfig(
            enabled=True,
            window=13,
            lambda_ci=1.0,
            var_threshold=0.4,
            min_drive=0.25,
            stability_max_var=2.5,
            prune_interval=5,
            tau_weight=0.25,
            tau_mean_delta=0.10,
            prune_fraction=0.40,
            relay_init_scale=0.02,
            allow_io_edges=True,
            max_edits_per_step=2,
        ),
    )
    store.save_manifest(cfg_2b.to_dict())

    dim = AgentGenome.vector_dim(cfg_2b.substrate.max_nodes)
    pool = CPUPoolEvaluator(workers=workers)
    intact_posts, off_shift_posts, off_birth_posts = [], [], []
    mitosis_means, prune_means, intact_edges, growth_only_edges = [], [], [], []
    seed_reports = []
    try:
        for s_idx in range(n_seeds):
            es_seed = split_seed(root_seed, "train", "g2_es", s_idx)
            init_mean = AgentGenome.default_init_vector(cfg_2b.substrate.max_nodes, motor_dim=5, wait_action_idx=0)
            init_mean[8] = -0.60
            init_mean[11] = 0.20
            es = AntitheticOpenAIES(dim=dim, population=population, sigma=0.08, lr=0.035, seed=es_seed, init_mean=init_mean)
            spec = {"config": cfg_2b.to_dict(), "episodes": 8}
            for gen in range(generations):
                cands, eps = es.ask()
                gen_seed = split_seed(es_seed, "train", gen)
                tasks = [(cands[i], gen_seed, spec) for i in range(population)]
                fits = np.asarray(pool.map(_gate2_eval_candidate, tasks), dtype=np.float64)
                stats = es.tell(cands, eps, fits)
                store.log_generation(s_idx, gen, stats, es.best_theta.tolist(), es.best_fitness)

            winner = AgentGenome.from_vector(es.mean, cfg_2b.substrate.max_nodes)
            per_mode: dict[str, list[dict[str, Any]]] = {
                "intact": [],
                "structural_off_at_shift": [],
                "structural_off_from_birth": [],
                "growth_only_no_prune": [],
            }
            for ep in range(16):
                bs = split_seed(root_seed, "locked", "g2_b", s_idx, ep)
                rs = split_seed(root_seed, "locked", "g2_r", s_idx, ep)
                for mode in per_mode:
                    per_mode[mode].append(_eval_bottleneck_swap_episode(cfg_2b, winner, bs, rs, mode=mode))

            def _mean_key(rows: list[dict[str, Any]], key: str) -> float:
                return float(np.mean([r[key] for r in rows]))

            i_post = _mean_key(per_mode["intact"], "post_acc")
            os_post = _mean_key(per_mode["structural_off_at_shift"], "post_acc")
            ob_post = _mean_key(per_mode["structural_off_from_birth"], "post_acc")
            mit = _mean_key(per_mode["intact"], "mitosis")
            prn = _mean_key(per_mode["intact"], "prune_edge")
            ie = _mean_key(per_mode["intact"], "final_edges")
            ge = _mean_key(per_mode["growth_only_no_prune"], "final_edges")

            intact_posts.append(i_post)
            off_shift_posts.append(os_post)
            off_birth_posts.append(ob_post)
            mitosis_means.append(mit)
            prune_means.append(prn)
            intact_edges.append(ie)
            growth_only_edges.append(ge)
            seed_reports.append({
                "seed_idx": s_idx,
                "intact_post_acc": i_post,
                "off_at_shift_post_acc": os_post,
                "off_from_birth_post_acc": ob_post,
                "mitosis_mean": mit,
                "prune_mean": prn,
                "intact_final_edges": ie,
                "growth_only_final_edges": ge,
            })
    finally:
        pool.close()

    delta_shift_ci = paired_delta_ci(intact_posts, off_shift_posts, seed=root_seed)
    ndp_mean_cost = float(np.mean(ndp_24_costs + ndp_36_costs))
    mean_mitosis = float(np.mean(mitosis_means))
    mean_intact_edges = float(np.mean(intact_edges))
    mean_growth_edges = float(np.mean(growth_only_edges))

    passed = (
        ndp_mean_cost < 0.60
        and float(np.max(ndp_24_costs + ndp_36_costs)) < 0.60
        and ndp_collapses == 0
        and mean_mitosis > 0.0
        and mean_intact_edges < mean_growth_edges
        and delta_shift_ci["ci_low"] > 0.0
    )

    summary = {
        "gate": 2,
        "passed": bool(passed),
        "elapsed_s": time.perf_counter() - t0,
        "ndp_dim": ndp_dim,
        "ndp_wiring_cost_n24_mean": float(np.mean(ndp_24_costs)),
        "ndp_wiring_cost_n36_mean": float(np.mean(ndp_36_costs)),
        "ndp_wiring_cost_max": float(np.max(ndp_24_costs + ndp_36_costs)),
        "ndp_empty_collapses": ndp_collapses,
        "bottleneck_intact_post_ci": bootstrap_ci(intact_posts, seed=root_seed),
        "swap_rewiring_on_mean": float(np.mean(intact_posts)),
        "bottleneck_off_shift_mean": float(np.mean(off_shift_posts)),
        "bottleneck_off_birth_mean": float(np.mean(off_birth_posts)),
        "bottleneck_intact_vs_off_shift_ci": delta_shift_ci,
        "mitosis_mean": mean_mitosis,
        "prune_mean": float(np.mean(prune_means)),
        "intact_final_edges_mean": mean_intact_edges,
        "growth_only_final_edges_mean": mean_growth_edges,
        "seeds": seed_reports,
    }
    store.save_artifact("gate2_summary", summary)
    store.close()
    return summary


def _make_lif_transfer_topology(seed: int, max_nodes: int = 52) -> Any:
    """Create LIF topology with full association/schema -> motor readout fan-in."""
    rng = np.random.default_rng(seed)
    topo = make_default_topology(12, 3, hidden_count=max_nodes - 23, max_nodes=max_nodes, rng=rng, density=0.5, schema_count=8)
    for m in topo.motor_idx:
        topo.adjacency[int(m), topo.association_idx] = True
        topo.adjacency[int(m), topo.schema_idx] = True
    topo.enforce_structural_constraints()
    return topo


def _eval_dms_episode(
    cfg: RunConfig,
    genome: AgentGenome,
    split: str,
    birth_seed: int,
    room_seed: int,
    *,
    n_trials: int = 80,
    intervention: str = "intact",
    task_id_override: int | None = None,
    balanced: bool = False,
) -> float:
    """Universal zero-padded CognitiveDMS adapter evaluating second-half block accuracy."""
    topo = _make_lif_transfer_topology(birth_seed, max_nodes=cfg.substrate.max_nodes)
    ag = TemperAgent(cfg, genome, topology=topo, intervention=intervention, birth_seed=birth_seed)
    w = CognitiveDMSWorld(split=split, n_trials=n_trials)
    obs = w.reset(room_seed)
    if task_id_override is not None:
        w.task_id = int(task_id_override)
        w._sample_trial()
        obs = w._observe()
    targets: list[int] = []
    while True:
        t = w.trial_tick
        obs12 = np.zeros(12, dtype=np.float64)
        obs12[:6] = obs
        act = ag.select_and_record(obs12, allowed_actions=(1, 2), record_trace=(t == 5), substeps=1)
        choice_bin = act - 1
        if t == 5:
            targets.append(int(w.target))
        r = w.step(choice_bin)
        if t == 5 and abs(r.reward) > 1e-9:
            ag.apply_feedback(float(r.reward), salience=abs(r.reward))
        elif t == 5:
            ag.rule.reset()
        if t == 7 and not r.done:
            ag.reset_for_new_episode_keep_memory()
        obs = r.obs
        if r.done:
            break
    half = max(len(w.trial_outcomes) // 2, 1)
    outs = w.trial_outcomes[half:]
    if balanced:
        tgs = targets[half:]
        c0 = [o for o, tg in zip(outs, tgs, strict=True) if tg == 0]
        c1 = [o for o, tg in zip(outs, tgs, strict=True) if tg == 1]
        if c0 and c1:
            return float(0.5 * (np.mean(c0) + np.mean(c1)))
    return float(np.mean(outs))


def _eval_foraging_transfer_episode(
    cfg: RunConfig,
    genome: AgentGenome,
    birth_seed: int,
    room_seed: int,
    *,
    intervention: str = "intact",
) -> dict[str, float]:
    """Evaluate zero-shot foraging purity + schema drift across 4 seasonal flips."""
    topo = _make_lif_transfer_topology(birth_seed, max_nodes=cfg.substrate.max_nodes)
    ag = TemperAgent(cfg, genome, topology=topo, intervention=intervention, birth_seed=birth_seed)
    wf = SeasonalForagingWorld(grid_size=10, n_items_per_color=20, steps_per_season=150, n_seasons=4, random_explore_prob=0.02)
    obs = wf.reset(room_seed)
    done = False
    prev_season = wf.season
    w_s1: np.ndarray | None = None
    while not done:
        obs12 = np.zeros(12, dtype=np.float64)
        obs12[:10] = obs
        act = ag.select_and_record(obs12, record_trace=True, substeps=2)
        r = wf.step(act)
        if wf.season != prev_season:
            if w_s1 is None:
                w_s1 = ag.cascade.efficacy.copy()
            ag.consolidate_boundary()
            prev_season = wf.season
        mod = float(r.info["modulator"])
        if not r.info.get("random_action", False) and abs(mod) > 1e-9:
            ag.apply_feedback(mod, salience=abs(mod))
        obs = r.obs
        done = r.done

    purity = wf.correct_items / max(wf.correct_items + wf.wrong_items, 1)
    drift_ratio = 0.0
    if w_s1 is not None:
        w_end = ag.cascade.efficacy
        is_schema = ag.topology.roles == NodeRole.SCHEMA
        schema_edges = ag.topology.adjacency & (is_schema[:, None] | is_schema[None, :])
        up_edges = ag.topology.adjacency & (~schema_edges)
        s_drift = float(np.mean(np.abs(w_end[schema_edges] - w_s1[schema_edges]))) if np.any(schema_edges) else 0.0
        u_drift = float(np.mean(np.abs(w_end[up_edges] - w_s1[up_edges]))) if np.any(up_edges) else 1e-8
        drift_ratio = s_drift / max(u_drift, 1e-8)
    return {"purity": float(purity), "schema_vs_upstream_drift": drift_ratio, "wall_hits": float(wf.wall_hits)}


_NON_TRIVIAL_TRAIN_TASKS = tuple(t for t in TRAIN_TASK_IDS if t not in (0, 15))


def _apply_plasticity_subspace(base_vec: np.ndarray, sub_vec: np.ndarray) -> np.ndarray:
    """Insert 30-dim pure Hebbian/role-scaling vector (eta_pos, a_pos, eta_neg, a_neg, role_pi, trace_decay)."""
    out = np.asarray(base_vec, dtype=np.float64).copy()
    sub = np.asarray(sub_vec, dtype=np.float64)
    out[0] = sub[0]
    out[1] = sub[1]
    out[6] = sub[2]
    out[7] = sub[3]
    out[12:37] = sub[4:29]
    out[-1] = sub[29]
    return out


def _gate3_eval_candidate(task: tuple[np.ndarray, int, dict[str, Any]]) -> float:
    theta, gen_seed, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    full_theta = _apply_plasticity_subspace(np.asarray(spec["base_vec"], dtype=np.float64), theta)
    genome = AgentGenome.from_vector(full_theta, cfg.substrate.max_nodes)
    rng_t = np.random.default_rng(split_seed(gen_seed, "g3_task"))
    tid = int(rng_t.choice(_NON_TRIVIAL_TRAIN_TASKS))
    neg_tid = 15 ^ tid  # also strictly in _NON_TRIVIAL_TRAIN_TASKS (15^6=9, 15^9=6 excluded)
    scores = []
    # Train STRICTLY on ThermalProbeSwapWorld + negated balanced pair from TRAIN_TASK_IDS
    for ep, cur_tid in enumerate((tid, neg_tid)):
        bs = split_seed(gen_seed, "g3_b", ep)
        rs = split_seed(gen_seed, "g3_t", ep)
        topo = _make_lif_transfer_topology(bs, max_nodes=cfg.substrate.max_nodes)
        ag = TemperAgent(cfg, genome, topology=topo, birth_seed=bs)
        wt = ThermalProbeSwapWorld(swap=True, config=ThermalProbeConfig(n_probes=20, swap_min_probe=6, swap_max_probe=12))
        obs = wt.reset(rs)
        done = False
        while not done:
            act = ag.act(obs, wt.last_modulator, record_trace=bool(obs[11] > 0.5), salience=abs(wt.last_modulator), substeps=1)
            res = wt.step(act)
            obs = res.obs
            done = res.done
        therm_acc = sum(o == "correct" for o in wt.outcomes) / max(len(wt.outcomes), 1)
        dms_acc = _eval_dms_episode(
            cfg,
            genome,
            "train",
            bs + 17,
            rs + 17,
            n_trials=48,
            intervention="intact",
            task_id_override=cur_tid,
            balanced=True,
        )
        scores.append(0.4 * therm_acc + 0.6 * dms_acc)
    return float(np.mean(scores))


def _eval_continual_5room_binding(seed: int) -> dict[str, float]:
    """Compare Benna-Fusi m=5 + CMS/SI vs flat m=1 across a 5-room continual binding stream."""
    rng = np.random.default_rng(seed)
    key_dim, val_dim, n_rooms, keys_per_room = 256, 8, 5, 12

    rooms = []
    for _ in range(n_rooms):
        keys = rng.choice([-1.0, 1.0], size=(keys_per_room, key_dim)) / np.sqrt(key_dim)
        vals = rng.choice([-1.0, 1.0], size=(keys_per_room, val_dim))
        rooms.append((keys, vals))

    # 1. Benna-Fusi m=5 + CMS (SI anchoring at room boundaries)
    bf = BennaFusiCascade((val_dim, key_dim), CascadeConfig(depth=5, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.002, event_triggered=False))
    cms = ContinuumMemorySystem((val_dim, key_dim), CMSConfig(enabled=True, chunk_sizes=(1, 8, 32), si_lambda=0.15))

    def _acc_room0(w_mat: np.ndarray) -> float:
        k0, v0 = rooms[0]
        preds = np.sign(w_mat @ k0.T).T
        return float(np.mean(preds == v0))

    cms_r0_init = 0.0
    for r_idx, (keys, vals) in enumerate(rooms):
        for _pass in range(3):
            for k, v in zip(keys, vals, strict=True):
                dw = 0.22 * np.outer(v, k)
                bf.apply_update(dw)
                cms.step(dw, grad_proxy=-dw)
        if r_idx == 0:
            w_eff = 0.85 * bf.efficacy + 0.15 * cms.composite_weights()
            cms_r0_init = _acc_room0(w_eff)
        cms.consolidate_task_boundary()

    cms_r0_after5 = _acc_room0(0.85 * bf.efficacy + 0.15 * cms.composite_weights())

    # 2. Flat m=1 baseline without CMS/SI
    flat = BennaFusiCascade((val_dim, key_dim), CascadeConfig(depth=1, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.22, event_triggered=False))
    flat_r0_init = 0.0
    for r_idx, (keys, vals) in enumerate(rooms):
        for _pass in range(3):
            for k, v in zip(keys, vals, strict=True):
                flat.apply_update(0.22 * np.outer(v, k))
        if r_idx == 0:
            flat_r0_init = _acc_room0(flat.efficacy)
    flat_r0_after5 = _acc_room0(flat.efficacy)

    return {
        "cms_r0_init": cms_r0_init,
        "cms_r0_after5": cms_r0_after5,
        "cms_drop": cms_r0_init - cms_r0_after5,
        "flat_r0_init": flat_r0_init,
        "flat_r0_after5": flat_r0_after5,
    }


def _eval_icm_noisy_tv_ratio(seed: int) -> float:
    """Measure PyTorch ICM curiosity ratio between novel controllable dynamics and Noisy TV."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    icm = IntrinsicCuriosityModule(obs_dim=12, action_dim=3, latent_dim=8, eta=1.0, beta=0.2, lr=5e-3)
    state = np.zeros(4)
    for _ in range(250):
        act = int(rng.integers(0, 3))
        nxt = np.tanh(state * 0.5 + np.array([act - 1.0, 0.5 * (act == 1), -0.5 * (act == 2), 0.2]))
        icm.observe_transition(
            np.concatenate([state, rng.normal(0.0, 1.0, size=8)]),
            act,
            np.concatenate([nxt, rng.normal(0.0, 1.0, size=8)]),
            train=True,
        )
        state = nxt

    tv_curiosities, surprise_curiosities = [], []
    for _ in range(20):
        act = int(rng.integers(0, 3))
        nxt = np.tanh(state * 0.5 + np.array([act - 1.0, 0.5 * (act == 1), -0.5 * (act == 2), 0.2]))
        obs_a = np.concatenate([state, rng.normal(0.0, 1.0, size=8)])
        obs_tv = np.concatenate([nxt, rng.normal(0.0, 3.0, size=8)])
        obs_surp = np.concatenate([-nxt, rng.normal(0.0, 1.0, size=8)])
        tv_curiosities.append(icm.observe_transition(obs_a, act, obs_tv, train=False)["curiosity"])
        surprise_curiosities.append(icm.observe_transition(obs_a, act, obs_surp, train=False)["curiosity"])
        state = nxt
    return float(np.mean(surprise_curiosities) / max(float(np.mean(tv_curiosities)), 1e-8))


def run_gate_3(
    out_dir: str | Path,
    *,
    root_seed: int = 4042,
    n_seeds: int = 4,
    generations: int = 10,
    population: int = 16,
    workers: int = 4,
) -> dict[str, Any]:
    """Gate 3: Continual 5-Room CMS+SI, Schema Preservation, Zero-Evolution X-Domain Transfer & ICM."""
    pin_cpu_threads()
    t0 = time.perf_counter()
    store = RunStore(out_dir)

    cfg = RunConfig(
        seed=root_seed,
        substrate=SubstrateConfig(
            max_nodes=52,
            sensory_dim=12,
            motor_dim=3,
            schema_nodes=8,
            mode="lif",
            dt=0.45,
            tau=1.0,
            lif_decay=0.75,
            lif_threshold=0.55,
            tabula_rasa=True,
            init_weight_scale=0.9,
            l2_norm=True,
            l2_gain=3.2,
        ),
        cascade=CascadeConfig(depth=5, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.005, event_triggered=True),
        plasticity=PlasticityConfig(rule="error_gated_abcd", trace_decay=0.85, quiesce_on_positive=True),
        cms=CMSConfig(enabled=True, chunk_sizes=(1, 8, 64), si_lambda=0.15, schema_slow_factor=0.1),
    )
    store.save_manifest(cfg.to_dict())

    # Sub-gate 3A (Part 1): 5-Room Continual Binding
    cms_drops, cms_after5, flat_after5 = [], [], []
    for s_idx in range(n_seeds):
        b_res = _eval_continual_5room_binding(split_seed(root_seed, "locked", "5room", s_idx))
        cms_drops.append(b_res["cms_drop"])
        cms_after5.append(b_res["cms_r0_after5"])
        flat_after5.append(b_res["flat_r0_after5"])
    continual_vs_flat_ci = paired_delta_ci(cms_after5, flat_after5, seed=root_seed)

    # Sub-gate 3B (+ 3A Part 2 Schema Drift on Foraging): Evolve ONLY domain-agnostic plasticity on Thermal + DMS train split
    pool = CPUPoolEvaluator(workers=workers)
    dms_intact_accs, dms_no_plast_accs = [], []
    forg_intact_purities, forg_no_plast_purities, schema_drift_ratios = [], [], []
    icm_ratios = []
    seed_reports = []
    try:
        for s_idx in range(n_seeds):
            es_seed = split_seed(root_seed, "train", "g3_es", s_idx)
            base_vec = AgentGenome.default_init_vector(cfg.substrate.max_nodes, motor_dim=3, wait_action_idx=None)
            base_vec[2:6] = 0.0
            base_vec[6] = 0.4
            base_vec[7] = -1.2
            base_vec[8:12] = 0.0
            hrng = np.random.default_rng(split_seed(root_seed, "init", "lif_bias", s_idx))
            base_vec[37 + 12 : 37 + cfg.substrate.max_nodes - 3] = hrng.uniform(-0.6, 0.3, size=cfg.substrate.max_nodes - 15)
            sub_init = np.concatenate([base_vec[[0, 1, 6, 7]], base_vec[12:37], base_vec[-1:]])
            es = AntitheticOpenAIES(dim=30, population=population, sigma=0.03, lr=0.015, seed=es_seed, init_mean=sub_init)
            spec = {"config": cfg.to_dict(), "base_vec": base_vec.tolist()}
            for gen in range(generations):
                cands, eps = es.ask()
                gen_seed = split_seed(es_seed, "train", gen)
                tasks = [(cands[i], gen_seed, spec) for i in range(population)]
                fits = np.asarray(pool.map(_gate3_eval_candidate, tasks), dtype=np.float64)
                stats = es.tell(cands, eps, fits)
                store.log_generation(s_idx, gen, stats, es.best_theta.tolist(), es.best_fitness)

            winner = AgentGenome.from_vector(_apply_plasticity_subspace(base_vec, es.mean), cfg.substrate.max_nodes)

            # Locked zero-evolution transfer to held-out XNOR (DMS)
            d_i, d_np = [], []
            for ep in range(16):
                bs = split_seed(root_seed, "locked", "g3_dms_b", s_idx, ep)
                rs = split_seed(root_seed, "locked", "g3_dms_r", s_idx, ep)
                d_i.append(_eval_dms_episode(cfg, winner, "heldout_dms", bs, rs, n_trials=80, intervention="intact"))
                d_np.append(_eval_dms_episode(cfg, winner, "heldout_dms", bs, rs, n_trials=80, intervention="plasticity_off_before_exposure"))

            # Locked zero-evolution transfer to unseen SeasonalForagingWorld (+ schema drift check)
            f_i, f_np, drifts = [], [], []
            for ep in range(8):
                bs = split_seed(root_seed, "locked", "g3_forg_b", s_idx, ep)
                rs = split_seed(root_seed, "locked", "g3_forg_r", s_idx, ep)
                ri = _eval_foraging_transfer_episode(cfg, winner, bs, rs, intervention="intact")
                rnp = _eval_foraging_transfer_episode(cfg, winner, bs, rs, intervention="plasticity_off_before_exposure")
                f_i.append(ri["purity"])
                f_np.append(rnp["purity"])
                drifts.append(ri["schema_vs_upstream_drift"])

            icm_ratio = _eval_icm_noisy_tv_ratio(split_seed(root_seed, "locked", "icm", s_idx))

            dms_m, dms_np_m = float(np.mean(d_i)), float(np.mean(d_np))
            forg_m, forg_np_m = float(np.mean(f_i)), float(np.mean(f_np))
            drift_m = float(np.mean(drifts))

            dms_intact_accs.append(dms_m)
            dms_no_plast_accs.append(dms_np_m)
            forg_intact_purities.append(forg_m)
            forg_no_plast_purities.append(forg_np_m)
            schema_drift_ratios.append(drift_m)
            icm_ratios.append(icm_ratio)
            seed_reports.append({
                "seed_idx": s_idx,
                "continual_5room_drop": cms_drops[s_idx],
                "schema_vs_upstream_drift_ratio": drift_m,
                "transfer_dms_intact": dms_m,
                "transfer_dms_no_plast": dms_np_m,
                "transfer_foraging_intact": forg_m,
                "transfer_foraging_no_plast": forg_np_m,
                "icm_surprise_vs_noisy_tv_ratio": icm_ratio,
            })
    finally:
        pool.close()

    dms_delta_ci = paired_delta_ci(dms_intact_accs, dms_no_plast_accs, seed=root_seed)
    forg_delta_ci = paired_delta_ci(forg_intact_purities, forg_no_plast_purities, seed=root_seed)
    dms_mean = float(np.mean(dms_intact_accs))
    forg_mean = float(np.mean(forg_intact_purities))
    drop_mean = float(np.mean(cms_drops))
    drift_ratio_mean = float(np.mean(schema_drift_ratios))
    icm_mean = float(np.mean(icm_ratios))

    passed = (
        drop_mean < 0.10
        and continual_vs_flat_ci["ci_low"] > 0.0
        and drift_ratio_mean < 1.0
        and dms_mean > 0.60
        and dms_delta_ci["ci_low"] > 0.0
        and forg_mean > 0.55
        and forg_delta_ci["ci_low"] > 0.0
        and icm_mean > 1.5
    )

    summary = {
        "gate": 3,
        "passed": bool(passed),
        "elapsed_s": time.perf_counter() - t0,
        "continual_5room_drop_mean": drop_mean,
        "continual_5room_cms_after5_mean": float(np.mean(cms_after5)),
        "continual_5room_flat_after5_mean": float(np.mean(flat_after5)),
        "continual_cms_vs_flat_ci": continual_vs_flat_ci,
        "schema_vs_upstream_drift_ratio_mean": drift_ratio_mean,
        "transfer_dms_acc": dms_mean,
        "transfer_dms_ci": bootstrap_ci(dms_intact_accs, seed=root_seed),
        "transfer_dms_no_plast_mean": float(np.mean(dms_no_plast_accs)),
        "transfer_dms_vs_no_plast_ci": dms_delta_ci,
        "transfer_foraging_purity": forg_mean,
        "transfer_foraging_ci": bootstrap_ci(forg_intact_purities, seed=root_seed),
        "transfer_foraging_no_plast_mean": float(np.mean(forg_no_plast_purities)),
        "transfer_foraging_vs_no_plast_ci": forg_delta_ci,
        "icm_surprise_ratio_mean": icm_mean,
        "seeds": seed_reports,
    }
    store.save_artifact("gate3_summary", summary)
    store.close()
    return summary


def _build_gate4_genome(sub16: np.ndarray, base_vec: np.ndarray, max_nodes: int) -> AgentGenome:
    """Decode compact 16-dim Gate 4 evolutionary vector (12 ABCD + 3 motor biases + trace_decay)."""
    vec = np.asarray(base_vec, dtype=np.float64).copy()
    sub = np.asarray(sub16, dtype=np.float64)
    vec[:12] = sub[:12]
    vec[37 + max_nodes - 3 : 37 + max_nodes] = sub[12:15]
    vec[-1] = sub[15]
    return AgentGenome.from_vector(vec, max_nodes)


def _eval_task_descriptor(
    cfg: RunConfig,
    genome: AgentGenome,
    desc: TaskDescriptor,
    birth_seed: int,
    room_seed: int,
) -> float:
    """Evaluate a TemperAgent on a procedural TaskDescriptor across all supported worlds."""
    from collections import deque

    topo = (
        _make_lif_transfer_topology(birth_seed, max_nodes=cfg.substrate.max_nodes)
        if cfg.substrate.mode == "lif"
        else None
    )
    rng_n = np.random.default_rng(split_seed(room_seed, "noise", desc.task_id))

    if desc.domain == "thermal_probe":
        ag = TemperAgent(cfg, genome, topology=topo, intervention="intact", birth_seed=birth_seed)
        w = ThermalProbeSwapWorld(
            swap=desc.swap,
            config=ThermalProbeConfig(
                n_probes=desc.n_trials,
                swap_min_probe=min(desc.swap_min_probe, max(desc.n_trials - 4, 2)),
                swap_max_probe=min(desc.swap_max_probe, max(desc.n_trials - 2, 3)),
            ),
        )
        obs = w.reset(room_seed)
        mod_q: deque[float] = deque([0.0] * max(desc.delay_max, 0))
        substeps = 1 if cfg.substrate.mode == "lif" else 2
        done = False
        while not done:
            noisy_obs = obs.copy()
            if desc.noise_std > 0.0:
                noisy_obs[:8] += rng_n.normal(0.0, desc.noise_std, size=8)
            mod_q.append(float(w.last_modulator))
            delayed_mod = mod_q.popleft() if desc.delay_max > 0 else float(w.last_modulator)
            act = ag.act(
                noisy_obs,
                delayed_mod,
                record_trace=bool(obs[11] > 0.5),
                salience=abs(delayed_mod),
                substeps=substeps,
            )
            r = w.step(act)
            obs = r.obs
            done = r.done
        return float(sum(o == "correct" for o in w.outcomes) / max(len(w.outcomes), 1))

    if desc.domain == "cognitive_dms":
        if desc.task_id == 9002:
            return _eval_dms_episode(cfg, genome, "heldout_dms", birth_seed, room_seed, n_trials=desc.n_trials)
        if desc.task_id == 9003:
            return _eval_dms_episode(cfg, genome, "heldout_dnms", birth_seed, room_seed, n_trials=desc.n_trials)
        tid = int(_NON_TRIVIAL_TRAIN_TASKS[desc.task_id % len(_NON_TRIVIAL_TRAIN_TASKS)])
        neg_tid = 15 ^ tid
        a1 = _eval_dms_episode(
            cfg, genome, "train", birth_seed, room_seed, n_trials=desc.n_trials, task_id_override=tid, balanced=True
        )
        a2 = _eval_dms_episode(
            cfg,
            genome,
            "train",
            birth_seed + 19,
            room_seed + 19,
            n_trials=desc.n_trials,
            task_id_override=neg_tid,
            balanced=True,
        )
        return float(0.5 * (a1 + a2))

    if desc.domain == "foraging":
        ag = TemperAgent(cfg, genome, topology=topo, intervention="intact", birth_seed=birth_seed)
        wf = SeasonalForagingWorld(
            grid_size=10,
            n_items_per_color=20,
            steps_per_season=desc.steps_per_season,
            n_seasons=4,
            random_explore_prob=0.02,
        )
        obs = wf.reset(room_seed)
        done = False
        prev_season = wf.season
        while not done:
            obs12 = np.zeros(12, dtype=np.float64)
            obs12[:10] = obs
            if desc.noise_std > 0.0:
                obs12[:9] += rng_n.normal(0.0, desc.noise_std, size=9)
            act = ag.select_and_record(obs12, record_trace=True, substeps=2)
            r = wf.step(act)
            if wf.season != prev_season:
                ag.consolidate_boundary()
                prev_season = wf.season
            mod = float(r.info["modulator"])
            if not r.info.get("random_action", False) and abs(mod) > 1e-9:
                ag.apply_feedback(mod, salience=abs(mod))
            obs = r.obs
            done = r.done
        return float(wf.correct_items / max(wf.correct_items + wf.wrong_items, 1))

    # thermal_endurance
    ag_end = TemperAgent(cfg, genome, topology=topo, intervention="intact", birth_seed=birth_seed)
    we = ThermalEnduranceWorld(horizon=64, delay_max=desc.delay_max, noise_std=desc.noise_std)
    obs16 = we.reset(room_seed)
    comfort_ticks = 0
    ticks = 0
    survived = True
    done = False
    while not done:
        act = ag_end.act(obs16[:12], we.last_mod, record_trace=True, salience=abs(we.last_mod))
        r = we.step(act)
        ticks += 1
        comfort_ticks += int(bool(r.info["comfort"]))
        survived = bool(r.info["survived"])
        obs16 = r.obs
        done = r.done
    return float(0.5 * float(survived) + 0.5 * (comfort_ticks / max(ticks, 1)))


def _gate4_eval_tasks_candidate(task: tuple[np.ndarray, int, dict[str, Any]]) -> tuple[float, float, float]:
    sub16, gen_seed, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    base_vec = np.asarray(spec["base_vec"], dtype=np.float64)
    genome = _build_gate4_genome(sub16, base_vec, cfg.substrate.max_nodes)
    descs = [TaskDescriptor(**d) for d in spec["descriptors"]]
    tag_b, tag_r = spec.get("seed_tags", ("b", "r"))
    include_task_id = bool(spec.get("include_task_id", True))
    per_task = []
    for idx, desc in enumerate(descs):
        if include_task_id:
            bs = split_seed(gen_seed, tag_b, idx, desc.task_id)
            rs = split_seed(gen_seed, tag_r, idx, desc.task_id)
        else:
            bs = split_seed(gen_seed, tag_b, idx)
            rs = split_seed(gen_seed, tag_r, idx)
        per_task.append(_eval_task_descriptor(cfg, genome, desc, bs, rs))
    sm_sc = [per_task[i] for i, d in enumerate(descs) if d.domain != "cognitive_dms"]
    cg_sc = [per_task[i] for i, d in enumerate(descs) if d.domain == "cognitive_dms"]
    fit = float(np.mean(per_task))
    bx = float(np.mean(sm_sc)) if sm_sc else fit
    by = float(np.mean(cg_sc)) if cg_sc else fit
    return fit, bx, by


def _gate4_eval_probe(task: tuple[np.ndarray, TaskDescriptor, int, dict[str, Any]]) -> float:
    sub16, desc, seed_i, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    base_vec = np.asarray(spec["base_vec"], dtype=np.float64)
    genome = _build_gate4_genome(sub16, base_vec, cfg.substrate.max_nodes)
    return _eval_task_descriptor(
        cfg,
        genome,
        desc,
        split_seed(seed_i, "b", desc.task_id),
        split_seed(seed_i, "r", desc.task_id),
    )


def _gate4_eval_dev_cand(task: tuple[np.ndarray, int, int, dict[str, Any]]) -> float:
    sub16, s_idx, root_seed, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    base_vec = np.asarray(spec["base_vec"], dtype=np.float64)
    genome = _build_gate4_genome(sub16, base_vec, cfg.substrate.max_nodes)
    descs = [TaskDescriptor(**d) for d in spec["descriptors"]]
    scores = [
        _eval_task_descriptor(
            cfg,
            genome,
            d,
            split_seed(root_seed, "dv", s_idx, k, d.task_id),
            split_seed(root_seed, "dr", s_idx, k, d.task_id),
        )
        for k in range(4)
        for d in descs
    ]
    return float(np.mean(scores))


def _gate4_eval_ood_ep(task: tuple[np.ndarray, dict[str, Any], int, int, dict[str, Any]]) -> float:
    sub16, desc_dict, birth_seed, room_seed, spec = task
    cfg = RunConfig.from_dict(spec["config"])
    base_vec = np.asarray(spec["base_vec"], dtype=np.float64)
    genome = _build_gate4_genome(sub16, base_vec, cfg.substrate.max_nodes)
    return _eval_task_descriptor(cfg, genome, TaskDescriptor(**desc_dict), birth_seed, room_seed)


def run_gate_4(
    out_dir: str | Path,
    *,
    root_seed: int = 4042,
    n_seeds: int = 4,
    generations: int = 16,
    population: int = 16,
    workers: int = 4,
) -> dict[str, Any]:
    """Gate 4: Goldilocks DTG + MAP-Elites QD Autocurriculum vs Static Uniform Curriculum on OOD Worlds."""
    pin_cpu_threads()
    t0 = time.perf_counter()
    store = RunStore(out_dir)

    cfg = RunConfig(
        seed=root_seed,
        substrate=SubstrateConfig(
            max_nodes=52,
            sensory_dim=12,
            motor_dim=3,
            schema_nodes=8,
            mode="lif",
            dt=0.45,
            tau=1.0,
            lif_decay=0.75,
            lif_threshold=0.55,
            tabula_rasa=True,
            init_weight_scale=0.9,
            l2_norm=True,
            l2_gain=3.2,
        ),
        cascade=CascadeConfig(depth=5, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.005, event_triggered=True),
        plasticity=PlasticityConfig(rule="error_gated_abcd", trace_decay=0.85, quiesce_on_positive=True),
        cms=CMSConfig(enabled=True, chunk_sizes=(1, 8, 64), si_lambda=0.15, schema_slow_factor=0.1),
    )
    store.save_manifest(cfg.to_dict())

    static_descs = [
        TaskDescriptor(
            task_id=-(i + 1),
            domain="thermal_probe",
            swap=True,
            swap_min_probe=6,
            swap_max_probe=12,
            delay_max=0,
            noise_std=0.0,
            n_trials=20,
        )
        for i in range(3)
    ]
    ood_suite = [
        TaskDescriptor(
            task_id=9001,
            domain="thermal_probe",
            swap=True,
            swap_min_probe=6,
            swap_max_probe=10,
            delay_max=2,
            noise_std=0.65,
            n_trials=24,
        ),
        TaskDescriptor(task_id=9002, domain="cognitive_dms", n_trials=80),  # strictly held-out XNOR
        TaskDescriptor(task_id=9003, domain="cognitive_dms", n_trials=80),  # strictly held-out XOR (DNMS)
        TaskDescriptor(task_id=9004, domain="foraging", steps_per_season=120, noise_std=0.0),
    ]

    pool = CPUPoolEvaluator(workers=workers)
    dtg_oods, static_oods, qd_coverages, dtg_accepts = [], [], [], []
    seed_reports = []
    try:
        for s_idx in range(n_seeds):
            es_seed_dtg = split_seed(root_seed, "dtg", s_idx)
            es_seed_stat = split_seed(root_seed, "stat", s_idx)

            base_vec = AgentGenome.default_init_vector(cfg.substrate.max_nodes, motor_dim=3, wait_action_idx=None)
            hrng = np.random.default_rng(split_seed(root_seed, "init_b", s_idx))
            base_vec[37 + 12 : 37 + cfg.substrate.max_nodes - 3] = hrng.uniform(
                -0.6, 0.3, size=cfg.substrate.max_nodes - 15
            )
            # Identical zero-plasticity neutral start used symmetrically by DTG+QD and Static Curriculum
            init16 = np.zeros(16, dtype=np.float64)
            init16[15] = 0.5

            dtg_es = AntitheticOpenAIES(
                dim=16, population=population, sigma=0.14, lr=0.07, seed=es_seed_dtg, init_mean=init16
            )
            stat_es = AntitheticOpenAIES(
                dim=16, population=population, sigma=0.14, lr=0.07, seed=es_seed_stat, init_mean=init16
            )

            dtg = DynamicTaskGenerator(min_score=0.20, max_score=0.80, seed=split_seed(root_seed, "td", s_idx))
            archive = MAPElitesArchive(bins_x=6, bins_y=6, range_x=(0.40, 0.85), range_y=(0.45, 0.88))
            probe_rng = np.random.default_rng(split_seed(root_seed, "prb", s_idx))
            base_list = base_vec.tolist()

            for gen in range(generations):
                # 1. DTG proposes 8 multi-domain candidate tasks, scores on 4 probes, picks domain-balanced top_k=3 Goldilocks tasks
                cands_desc = dtg.propose_candidates(
                    8,
                    domains=("thermal_probe", "cognitive_dms", "cognitive_dms", "foraging"),
                    noise_levels=(0.0, 0.15, 0.35),
                )
                probes = [dtg_es.mean]
                for _ in range(3):
                    cell = archive.sample(probe_rng)
                    probes.append(cell.theta if cell is not None else dtg_es.mean + probe_rng.normal(0.0, 0.15, size=16))

                probe_seed = split_seed(root_seed, "prb", s_idx, gen)
                probe_spec = {"config": cfg.to_dict(), "base_vec": base_list}
                probe_tasks = [(p, d, probe_seed, probe_spec) for d in cands_desc for p in probes]
                probe_flat = np.asarray(pool.map(_gate4_eval_probe, probe_tasks), dtype=np.float64)
                scores_matrix = probe_flat.reshape(len(cands_desc), len(probes))
                selected = dtg.score_and_select(cands_desc, scores_matrix, top_k=3, max_per_domain=2)
                if not selected:
                    means = scores_matrix.mean(axis=1)
                    order = np.argsort(np.abs(means - 0.60))[:3]
                    selected = [cands_desc[int(i)] for i in order]

                # 2. Evaluate DTG ES population on selected Goldilocks tasks & populate 2D MAP-Elites archive
                cands_dtg, eps_dtg = dtg_es.ask()
                gen_seed = split_seed(root_seed, "tr", s_idx, gen)
                spec_dtg = {
                    "config": cfg.to_dict(),
                    "base_vec": base_list,
                    "descriptors": [d.to_dict() for d in selected],
                    "seed_tags": ("b", "r"),
                    "include_task_id": True,
                }
                res_dtg = pool.map(
                    _gate4_eval_tasks_candidate, [(cands_dtg[i], gen_seed, spec_dtg) for i in range(population)]
                )
                fits_dtg = np.asarray([r[0] for r in res_dtg], dtype=np.float64)
                stats_dtg = dtg_es.tell(cands_dtg, eps_dtg, fits_dtg)
                store.log_generation(s_idx, gen, stats_dtg, dtg_es.best_theta.tolist(), dtg_es.best_fitness)

                for i, (fit_i, bx_i, by_i) in enumerate(res_dtg):
                    archive.add(cands_dtg[i], fit_i, bx_i, by_i, metadata={"gen": gen})

                # 3. Matched Static Uniform Curriculum ES (noiseless, zero-delay thermal swap only)
                cands_st, eps_st = stat_es.ask()
                spec_st = {
                    "config": cfg.to_dict(),
                    "base_vec": base_list,
                    "descriptors": [d.to_dict() for d in static_descs],
                    "seed_tags": ("sb", "sr"),
                    "include_task_id": False,
                }
                res_st = pool.map(
                    _gate4_eval_tasks_candidate, [(cands_st[i], gen_seed, spec_st) for i in range(population)]
                )
                fits_st = np.asarray([r[0] for r in res_st], dtype=np.float64)
                stat_es.tell(cands_st, eps_st, fits_st)

            # In-distribution generalist selection (zero OOD leakage)
            archive_cells = sorted(archive.grid.values(), key=lambda c: -min(c.behavior))[:4]
            dtg_pool = [dtg_es.mean] + [c.theta for c in archive_cells]
            dev_descs = [
                TaskDescriptor(
                    task_id=5001,
                    domain="thermal_probe",
                    swap=True,
                    swap_min_probe=6,
                    swap_max_probe=12,
                    delay_max=1,
                    noise_std=0.20,
                    n_trials=20,
                ),
                TaskDescriptor(task_id=5002, domain="cognitive_dms", n_trials=48),
                TaskDescriptor(task_id=5003, domain="foraging", steps_per_season=100, noise_std=0.0),
            ]
            dev_spec = {"config": cfg.to_dict(), "base_vec": base_list, "descriptors": [d.to_dict() for d in dev_descs]}
            dev_scores = np.asarray(
                pool.map(_gate4_eval_dev_cand, [(cand, s_idx, root_seed, dev_spec) for cand in dtg_pool]),
                dtype=np.float64,
            )
            dtg_champ_sub = dtg_pool[int(np.argmax(dev_scores))]
            stat_champ_sub = stat_es.mean

            # Locked held-out OOD comparison across all 4 OOD worlds (parallelized paired episodes)
            ood_spec = {"config": cfg.to_dict(), "base_vec": base_list}
            ood_tasks = []
            for desc in ood_suite:
                d_dict = desc.to_dict()
                for ep in range(8):
                    bs = split_seed(root_seed, "ob", s_idx, desc.task_id, ep)
                    rs = split_seed(root_seed, "or", s_idx, desc.task_id, ep)
                    ood_tasks.append((dtg_champ_sub, d_dict, bs, rs, ood_spec))
                    ood_tasks.append((stat_champ_sub, d_dict, bs, rs, ood_spec))
            ood_flat = np.asarray(pool.map(_gate4_eval_ood_ep, ood_tasks), dtype=np.float64).reshape(len(ood_suite), 8, 2)
            dtg_ep_scores = [float(np.mean(ood_flat[d_i, :, 0])) for d_i in range(len(ood_suite))]
            stat_ep_scores = [float(np.mean(ood_flat[d_i, :, 1])) for d_i in range(len(ood_suite))]

            d_ood = float(np.mean(dtg_ep_scores))
            s_ood = float(np.mean(stat_ep_scores))
            qd_cov = archive.coverage()
            acc_cnt = len(dtg.accepted_tasks)

            dtg_oods.append(d_ood)
            static_oods.append(s_ood)
            qd_coverages.append(qd_cov)
            dtg_accepts.append(acc_cnt)
            seed_reports.append({
                "seed_idx": s_idx,
                "dtg_ood_mean": d_ood,
                "static_ood_mean": s_ood,
                "dtg_ood_breakdown": dtg_ep_scores,
                "static_ood_breakdown": stat_ep_scores,
                "qd_coverage": qd_cov,
                "qd_score": archive.qd_score(),
                "dtg_accepted": acc_cnt,
                "dtg_rejected": dtg.rejected_count,
            })
    finally:
        pool.close()

    delta_ood_ci = paired_delta_ci(dtg_oods, static_oods, seed=root_seed)
    qd_cov_mean = float(np.mean(qd_coverages))
    dtg_acc_total = int(sum(dtg_accepts))
    passed = delta_ood_ci["ci_low"] > 0.0 and qd_cov_mean > 0.15 and dtg_acc_total > 0

    summary = {
        "gate": 4,
        "passed": bool(passed),
        "elapsed_s": time.perf_counter() - t0,
        "dtg_ood_mean": float(np.mean(dtg_oods)),
        "dtg_ood_ci": bootstrap_ci(dtg_oods, seed=root_seed),
        "static_ood_mean": float(np.mean(static_oods)),
        "dtg_vs_static_ood_ci": delta_ood_ci,
        "qd_coverage_mean": qd_cov_mean,
        "dtg_accepted_total": dtg_acc_total,
        "seeds": seed_reports,
    }
    store.save_artifact("gate4_summary", summary)
    store.close()
    return summary
