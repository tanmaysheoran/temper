"""Level 0: Isolated neural primitive verification suite (Section 11 & Stage 2).

Validates every neural primitive independently BEFORE full organism integration:
  1. Spiking dynamics stability (LIF & AdEx, non-silent, non-epileptic, STP facilitation/depression)
  2. Local STDP / three-factor plasticity directional correctness
  3. Working memory delayed match-to-sample across empty & distractor delays + reset control
  4. Fast episodic memory comparison across ALL 6 binding rules (0/1/2/5/10 shots + erasure control)
  5. Multi-action temporal eligibility bank under delayed & interleaved consequences
  6. Independent predictive population accuracy
  7. Spiking Motor WTA competition & silence-paralysis check
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .config import DEFAULT_GENOME_V2, FAST_MEMORY_RULES
from .dynamics import SpikingPopulation
from .eligibility import TemporalEligibilityBank
from .memory import OUTCOME_DIM, DualMemorySystem
from .organism import CONTEXT_DIM, CUE_DIM, NeuralOrganismV2


def test_dynamics_stability(seed: int = 101) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for n_type in ("lif", "adex"):
        pop = SpikingPopulation(64, np.random.default_rng(seed), neuron_type=n_type, density_rec=0.12)
        rates = []
        u_vals, x_vals = [], []
        for t in range(40):
            curr = np.full(64, 0.55 if t < 30 else 0.0)
            spk = pop.step(curr, modulator=0.5)
            rates.append(float(spk.mean()))
            u_vals.append(float(pop.stp_u.mean()))
            x_vals.append(float(pop.stp_x.mean()))
        finite = bool(np.all(np.isfinite(pop.v)) and np.all(np.isfinite(pop.W)))
        mean_active_rate = float(np.mean(rates[:30]))
        stp_modulated = bool(max(u_vals) > pop.stp_u0 + 0.02 and min(x_vals) < 0.98)
        results[n_type] = {
            "finite": finite,
            "mean_active_firing_rate": mean_active_rate,
            "silent_after_input_off": float(np.mean(rates[35:])),
            "stp_facilitation_peak": float(max(u_vals)),
            "stp_depression_min": float(min(x_vals)),
            "stp_modulated": stp_modulated,
            "passed": bool(finite and 0.02 < mean_active_rate < 0.85 and stp_modulated),
        }
    return results


def test_working_memory(seed: int = 202, trials: int = 20) -> dict[str, Any]:
    """Delayed match-to-sample: present stimulus A or B -> remove stimulus for delay ticks -> recall from WM."""
    rng = np.random.default_rng(seed)
    cues = np.zeros((2, CONTEXT_DIM), dtype=float)
    cues[0, :4] = [1.0, 1.0, 0.0, 0.0]
    cues[1, :4] = [0.0, 0.0, 1.0, 1.0]
    distractor = np.zeros(CONTEXT_DIM, dtype=float)
    distractor[4:8] = [0.5, -0.5, 0.5, -0.5]

    out: dict[str, Any] = {}
    for cond, delay, use_dist, do_reset in (
        ("delay_2_clean", 2, False, False),
        ("delay_4_clean", 4, False, False),
        ("delay_4_distractor", 4, True, False),
        ("delay_4_wm_reset_control", 4, False, True),
    ):
        hits = []
        for tr in range(trials):
            org = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=seed + tr, n_actions=5)
            # Measure prototypes directly from clean presentation
            protos = []
            for label in (0, 1):
                org.reset_episode()
                obs_p = {"state": np.array([24.0, 0.0, 0.0, 1.0, 1.0]), "context": cues[label], "action_features": None}
                org._sensory_encode_and_step(obs_p["state"], obs_p["context"], 0, 0.0)
                protos.append(org.read_working_memory().copy())

            target = int(rng.integers(0, 2))
            org.reset_episode()
            obs_stim = {"state": np.array([24.0, 0.0, 0.0, 1.0, 1.0]), "context": cues[target], "action_features": None}
            org._sensory_encode_and_step(obs_stim["state"], obs_stim["context"], 0, 0.0)
            for d in range(delay):
                c_in = distractor if (use_dist and d == 1) else np.zeros(CONTEXT_DIM)
                org._sensory_encode_and_step(np.array([24.0, 0.0, 0.0, 1.0, 1.0]), c_in, 0, 0.0)
                if do_reset and d == 1:
                    org.reset_working_memory()
            recalled = org.read_working_memory()
            sims = [float(recalled @ p) for p in protos]
            pred = int(np.argmax(sims)) if max(sims) > 1e-6 else int(rng.integers(0, 2))
            hits.append(int(pred == target))
        out[cond] = {"accuracy": float(np.mean(hits)), "trials": trials}
    out["passed"] = bool(out["delay_2_clean"]["accuracy"] >= 0.85 and out["delay_4_wm_reset_control"]["accuracy"] <= 0.70)
    return out


def test_fast_memory_comparison(seed: int = 303, trials: int = 30) -> dict[str, Any]:
    """Compare ALL 6 fast episodic memory mechanisms across 0/1/2/5/10 shots + weight erasure."""
    rng = np.random.default_rng(seed)
    levels = (0, 1, 2, 5, 10)
    summary: dict[str, Any] = {}
    for r_idx, rule_name in enumerate(FAST_MEMORY_RULES):
        scores = {str(lv): [] for lv in levels}
        erased_scores = []
        for tr in range(trials):
            mem = DualMemorySystem(CUE_DIM, 128, 128, np.random.default_rng(seed + tr), fast_rule=r_idx, slow_enabled=False)
            cue = rng.normal(0.0, 1.0, size=CUE_DIM)
            cue /= max(1e-9, float(np.linalg.norm(cue)))
            label = int(rng.integers(0, 4))
            outcome = np.zeros(OUTCOME_DIM, dtype=float)
            if label == 0:
                outcome[0] = -1.8
            elif label == 1:
                outcome[0] = 1.6
            elif label == 2:
                outcome[1] = 1.0
            else:
                outcome[2] = 1.0
            tie = rng.permutation(4)
            for n_shot in range(max(levels) + 1):
                if n_shot > 0:
                    mem.learn(cue, outcome, weight=1.0)
                if n_shot in levels:
                    # Query with slightly shifted/noisy context cue
                    noisy_cue = cue + rng.normal(0.0, 0.06, size=CUE_DIM)
                    pred, fam = mem.predict(noisy_cue)
                    sc = np.array([-pred[0], pred[0], pred[1], pred[2]])
                    cands = np.isclose(sc, sc.max(), atol=1e-6)
                    dec = next(int(i) for i in tie if cands[i])
                    scores[str(n_shot)].append(int(dec == label and (n_shot == 0 or (sc.max() > 0.08 and fam > 0.1))))
            mem.erase_fast()
            pred_e, _ = mem.predict(cue)
            sc_e = np.array([-pred_e[0], pred_e[0], pred_e[1], pred_e[2]])
            cands_e = np.isclose(sc_e, sc_e.max(), atol=1e-6)
            dec_e = next(int(i) for i in tie if cands_e[i])
            erased_scores.append(int(dec_e == label))
        summary[rule_name] = {
            **{f"shots_{k}": float(np.mean(v)) for k, v in scores.items()},
            "erased_accuracy": float(np.mean(erased_scores)),
        }
    return summary


def test_multi_action_eligibility(seed: int = 404, trials: int = 20) -> dict[str, Any]:
    """Validate multi-action temporal eligibility under delayed & interleaved events."""
    from .envs import eval_level4_delayed_interleaved

    res: dict[str, Any] = {}
    for delay, inter in ((0, False), (3, False), (3, True), (5, True)):
        recalls, choices = [], []
        for tr in range(trials):
            org = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=seed + tr, n_actions=5)
            m = eval_level4_delayed_interleaved(org, "development", tr, delay=delay, interleaved=inter)
            recalls.append(m["recall_accuracy"])
            choices.append(m["ac_choice_accuracy"])
        key = f"d{delay}_{'interleaved' if inter else 'wait'}"
        res[key] = {"recall": float(np.mean(recalls)), "ac_choice": float(np.mean(choices))}
    # Verify ablation (disable_eligibility) hurts delayed causality
    abl_recalls = []
    for tr in range(trials):
        org_no_el = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=seed + tr, n_actions=5, interventions={"disable_eligibility": True})
        m = eval_level4_delayed_interleaved(org_no_el, "development", tr, delay=3, interleaved=False)
        abl_recalls.append(m["recall_accuracy"])
    res["ablation_no_elig_d3"] = {"recall": float(np.mean(abl_recalls))}
    res["passed"] = bool(res["d3_wait"]["recall"] >= 0.85 and res["d3_wait"]["recall"] > res["ablation_no_elig_d3"]["recall"] + 0.30)
    return res


def test_motor_wta_and_prediction(seed: int = 505, trials: int = 20) -> dict[str, Any]:
    """Verify predictive population accuracy AND spiking motor WTA competition + silence paralysis."""
    from .envs import ProceduralRoom

    pred_maes, wta_hits, silent_waits, disconn_waits = [], [], [], []
    for tr in range(trials):
        org = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=seed + tr, n_actions=5)
        mp = [0, 1, 2, 3]
        room = ProceduralRoom(seed + tr, {"initial": 44.0, "ambient": 32.0, "mapping": mp})
        # Teach AC (button 1) once
        before = room.obs
        after, r = room.step(1)
        true_dt = float(after["state"][0] - before["state"][0])
        org.observe(before, 1, after, r)
        # Predictive readout accuracy
        room2 = ProceduralRoom(seed + 1000 + tr, {"initial": 44.0, "ambient": 32.0, "mapping": mp})
        org.reset_episode()
        pred, fam = org.predict(room2.obs, 1)
        pred_maes.append(abs(float(pred[0]) - true_dt))
        # Motor WTA choice should pick AC (button 1) when hot
        chosen = org.choose(room2.obs)
        wta_hits.append(int(chosen == 1 and org.last_motor_counts[1] > 0))

        # Causal check: disable spiking -> MUST be paralyzed (0 spikes, action 0)
        org_sil = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=seed + tr, n_actions=5, interventions={"disable_spiking": True})
        org_sil.restore(org.state())
        org_sil.reset_episode()
        c_sil = org_sil.choose(room2.obs)
        silent_waits.append(int(c_sil == 0 and org_sil.last_motor_counts.sum() == 0))

        # Causal check: disconnect motor -> MUST be paralyzed (0 spikes, action 0)
        org_dc = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=seed + tr, n_actions=5, interventions={"disconnect_motor": True})
        org_dc.restore(org.state())
        org_dc.reset_episode()
        c_dc = org_dc.choose(room2.obs)
        disconn_waits.append(int(c_dc == 0 and org_dc.last_motor_counts.sum() == 0))

    return {
        "prediction_mae_degC": float(np.mean(pred_maes)),
        "motor_wta_ac_selection": float(np.mean(wta_hits)),
        "disable_spiking_paralyzed": float(np.mean(silent_waits)),
        "disconnect_motor_paralyzed": float(np.mean(disconn_waits)),
        "passed": bool(np.mean(wta_hits) >= 0.85 and np.mean(silent_waits) == 1.0 and np.mean(disconn_waits) == 1.0),
    }


def run_level0_suite(seed: int = 2026) -> dict[str, Any]:
    """Run all Level 0 isolated primitive verification tests."""
    dyn = test_dynamics_stability(seed)
    wm = test_working_memory(seed + 1)
    fmem = test_fast_memory_comparison(seed + 2)
    elig = test_multi_action_eligibility(seed + 3)
    wta = test_motor_wta_and_prediction(seed + 4)
    all_ok = bool(dyn["lif"]["passed"] and dyn["adex"]["passed"] and wm["passed"] and elig["passed"] and wta["passed"])
    return {
        "all_passed": all_ok,
        "dynamics": dyn,
        "working_memory": wm,
        "fast_memory_comparison": fmem,
        "eligibility": elig,
        "motor_wta_and_prediction": wta,
    }
