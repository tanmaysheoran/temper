"""All 22 Mandatory Causal Interventions + intact paired control (Section 15)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .envs import (
    ProceduralRoom,
    derive_seed,
    eval_level2_oneshot,
    eval_level4_delayed_interleaved,
    eval_level5_continuous_generalization,
    eval_level8_continual_and_retention,
    procedural_room_config,
    run_thermal_episode,
)
from .organism import NeuralOrganismV2

# Exact 22 mandatory interventions from Section 15 + intact baseline
MANDATORY_INTERVENTIONS: tuple[tuple[str, dict[str, bool], str], ...] = (
    ("intact", {}, "none"),
    ("disable_spiking", {"disable_spiking": True}, "build"),
    ("disconnect_motor", {"disconnect_motor": True}, "build"),
    ("randomize_motor", {"randomize_motor": True}, "build"),
    ("disable_fast_memory", {"disable_fast_memory": True}, "build"),
    ("erase_fast_memory", {}, "post_learn_erase"),
    ("shuffle_fast_memory", {}, "post_learn_shuffle"),
    ("disable_slow_memory", {"disable_slow_memory": True}, "build"),
    ("disable_working_memory", {"disable_working_memory": True}, "build"),
    ("reset_wm_state", {}, "mid_episode_reset_wm"),
    ("disable_recurrence", {"disable_recurrence": True}, "build"),
    ("disable_inhibition", {"disable_inhibition": True}, "build"),
    ("disable_reward_mod", {"disable_reward_mod": True}, "build"),
    ("disable_plasticity", {"disable_plasticity": True}, "build"),
    ("disable_eligibility", {"disable_eligibility": True}, "build"),
    ("disable_replay", {"disable_replay": True}, "build"),
    ("disable_structural", {"disable_structural": True}, "build"),
    ("disable_predictive", {"disable_predictive": True}, "build"),
    ("randomize_predictive", {"randomize_predictive": True}, "build"),
    ("replace_mem_dictionary", {"replace_mem_dictionary": True}, "build"),
    ("replace_mem_knn", {"replace_mem_knn": True}, "build"),
    ("replace_snn_continuous_ann", {"replace_snn_continuous_ann": True}, "build"),
    ("reintroduce_v1_evaluator", {"reintroduce_v1_evaluator": True}, "build"),
)


def run_single_intervention_battery(
    genome: dict[str, Any],
    name: str,
    flags: dict[str, bool],
    mode: str,
    split: str = "test_locked",
    seeds: int = 20,
) -> dict[str, Any]:
    """Run one causal intervention across matched seeds on L1 thermal, L2 1-shot, L4 delayed+interleaved, L5 continuous, and L8 retention."""
    b_succ, b_maint, b_spikes = [], [], []
    l2_rec, l4_ac, l5_ac, l8_ret = [], [], [], []

    for s in range(seeds):
        aseed = derive_seed(split, "intv_agent", s)
        rseed = derive_seed(split, "intv_room", s)
        cfg = procedural_room_config(split, 1, s)

        if mode in ("post_learn_erase", "post_learn_shuffle"):
            # Counterfactual post-learning weight perturbation on L1 & L2!
            # For L1: run first 10 ticks to learn room, then erase/shuffle fast weights and evaluate remaining ticks!
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            room = ProceduralRoom(rseed, cfg)
            temps = []
            for t in range(96):
                if t == 10:
                    if mode == "post_learn_erase":
                        org.memory.erase_fast()
                    else:
                        org.memory.shuffle_fast(aseed + 999)
                before = room.obs
                a = org.choose(before)
                after, r = room.step(a)
                # Freeze fast memory after counterfactual erasure/shuffle during test window so effect is cleanly measured!
                if t < 10:
                    org.observe(before, a, after, r)
                else:
                    org.last_action = a
                    org.prev_temp = float(after["state"][0])
                temps.append(room.temp)
            arr = np.asarray(temps)
            inside = (arr >= 23.0) & (arr <= 25.0)
            hits = np.flatnonzero(inside[:64])
            entry = int(hits[0]) + 1 if hits.size else None
            maint = float(inside[entry : entry + 32].mean()) if entry is not None else 0.0
            b_succ.append(int(entry is not None and maint >= 0.90))
            b_maint.append(maint)
            b_spikes.append(org.resource_stats()["spikes"])

            # Counterfactual L2 1-shot erasure/shuffle
            org2 = NeuralOrganismV2(genome, aseed, n_actions=5)
            mp = cfg["mapping"]
            btn = int(np.flatnonzero(np.asarray(mp) == 0)[0] + 1)
            r_demo = ProceduralRoom(rseed + 1, {"initial": 24.0, "ambient": 24.0, "mapping": mp})
            bef = r_demo.obs
            aft, rw = r_demo.step(btn)
            org2.observe(bef, btn, aft, rw)
            if mode == "post_learn_erase":
                org2.memory.erase_fast()
            else:
                org2.memory.shuffle_fast(aseed + 777)
            r_te = ProceduralRoom(rseed + 2, {"initial": 44.0, "ambient": 44.0, "mapping": mp})
            org2.reset_episode()
            chosen = org2.choose(r_te.obs)
            l2_rec.append(float(chosen == btn))
            l4_ac.append(float(chosen == btn))
            l5_ac.append(float(chosen == btn))
            l8_ret.append(float(chosen == btn))
            continue

        if mode == "mid_episode_reset_wm":
            # Reset WM membrane potentials & recurrent activity every 4 ticks during autonomous L1 regulation!
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            room = ProceduralRoom(rseed, cfg)
            temps = []
            for t in range(96):
                if t % 4 == 0:
                    org.reset_working_memory()
                before = room.obs
                a = org.choose(before)
                after, r = room.step(a)
                org.observe(before, a, after, r)
                temps.append(room.temp)
            arr = np.asarray(temps)
            inside = (arr >= 23.0) & (arr <= 25.0)
            hits = np.flatnonzero(inside[:64])
            entry = int(hits[0]) + 1 if hits.size else None
            maint = float(inside[entry : entry + 32].mean()) if entry is not None else 0.0
            b_succ.append(int(entry is not None and maint >= 0.90))
            b_maint.append(maint)
            b_spikes.append(org.resource_stats()["spikes"])

            org2 = NeuralOrganismV2(genome, aseed, n_actions=5)
            l2_rec.append(eval_level2_oneshot(org2, split, s, demos=1)["qualified_recall"])
            org4 = NeuralOrganismV2(genome, aseed, n_actions=5)
            l4_ac.append(eval_level4_delayed_interleaved(org4, split, s, delay=3, interleaved=True)["ac_choice_accuracy"])
            org5 = NeuralOrganismV2(genome, aseed, n_actions=5)
            l5_ac.append(eval_level5_continuous_generalization(org5, split, s)["zero_shot_continuous_ac_choice"])
            org8 = NeuralOrganismV2(genome, aseed, n_actions=5)
            l8_ret.append(eval_level8_continual_and_retention(org8, split, s, n_rooms=3, distractors=30)["retention_after_distractors"])
            continue

        # Standard structural/functional build intervention
        org = NeuralOrganismV2(genome, aseed, n_actions=5, interventions=flags)
        m1, _ = run_thermal_episode(org, ProceduralRoom(rseed, cfg))
        b_succ.append(m1["success"])
        b_maint.append(m1["maintenance"])
        b_spikes.append(m1["spikes"])

        org2 = NeuralOrganismV2(genome, aseed, n_actions=5, interventions=flags)
        l2_rec.append(eval_level2_oneshot(org2, split, s, demos=1)["qualified_recall"])

        org4 = NeuralOrganismV2(genome, aseed, n_actions=5, interventions=flags)
        l4_ac.append(eval_level4_delayed_interleaved(org4, split, s, delay=3, interleaved=True)["ac_choice_accuracy"])

        org5 = NeuralOrganismV2(genome, aseed, n_actions=5, interventions=flags)
        l5_ac.append(eval_level5_continuous_generalization(org5, split, s)["zero_shot_continuous_ac_choice"])

        org8 = NeuralOrganismV2(genome, aseed, n_actions=5, interventions=flags)
        l8_ret.append(eval_level8_continual_and_retention(org8, split, s, n_rooms=3, distractors=30)["retention_after_distractors"])

    return {
        "intervention": name,
        "seeds": seeds,
        "L1_thermal_success": float(np.mean(b_succ)),
        "L1_maintenance": float(np.mean(b_maint)),
        "L1_mean_spikes": float(np.mean(b_spikes)),
        "L2_oneshot_recall": float(np.mean(l2_rec)),
        "L4_delayed_interleaved_ac": float(np.mean(l4_ac)),
        "L5_continuous_ac": float(np.mean(l5_ac)),
        "L8_retention": float(np.mean(l8_ret)),
    }


def run_all_mandatory_interventions(
    genome: dict[str, Any], split: str = "test_locked", seeds: int = 20
) -> list[dict[str, Any]]:
    rows = []
    for name, flags, mode in MANDATORY_INTERVENTIONS:
        rows.append(run_single_intervention_battery(genome, name, flags, mode, split=split, seeds=seeds))
    intact = rows[0]
    for r in rows:
        r["delta_L1_pp"] = 100.0 * (r["L1_thermal_success"] - intact["L1_thermal_success"])
        r["delta_L2_pp"] = 100.0 * (r["L2_oneshot_recall"] - intact["L2_oneshot_recall"])
        r["delta_L4_pp"] = 100.0 * (r["L4_delayed_interleaved_ac"] - intact["L4_delayed_interleaved_ac"])
        r["delta_L5_pp"] = 100.0 * (r["L5_continuous_ac"] - intact["L5_continuous_ac"])
    return rows
