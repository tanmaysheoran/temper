"""Identical-Twin Opposite-Experience evaluation harness with paired interventions."""

from __future__ import annotations

import numpy as np

from temper.agent import AgentGenome, InterventionType, TemperAgent
from temper.config import RunConfig
from temper.rng import split_seed
from temper.worlds.thermal import run_twin_exposure_pair


def evaluate_agent_twin_test(
    config: RunConfig,
    genome: AgentGenome,
    *,
    n_seeds: int = 16,
    intervention: InterventionType = "intact",
    root_seed: int = 9001,
) -> dict[str, float]:
    """Evaluate a TemperAgent genome across (n_seeds x 2 buttons x 2 start_temps) twin pairs."""
    pairs = []
    passed = 0
    total = 0
    for s_idx in range(n_seeds):
        birth_seed = split_seed(root_seed, "twin", s_idx)
        for btn in (0, 1):
            for start_cold in (True, False):

                def _make(bs=birth_seed, iv=intervention):
                    # Newborn reset at cue tests leakage: resets lifetime weights right before free choice
                    return TemperAgent(config, genome, intervention="intact" if iv == "newborn_reset_at_cue" else iv, birth_seed=bs)

                def _step(ag: TemperAgent, obs: np.ndarray, mod: float, forced: bool, b=btn, iv=intervention, bs=birth_seed):
                    if forced:
                        return ag.act(obs, mod, forced_action=1 + b, record_trace=True, salience=1.0)
                    if abs(mod) > 1e-9:
                        # Feedback tick: apply modulator to the forced-press trace without overwriting trace
                        return ag.act(obs, mod, record_trace=False, salience=1.0)
                    in_win = obs[11] > 0.5
                    if iv == "newborn_reset_at_cue" and in_win:
                        ag.reset_lifetime(bs)
                    return ag.act(obs, 0.0, record_trace=in_win, salience=0.0)

                res = run_twin_exposure_pair(
                    make_agent_fn=_make,
                    step_agent_fn=_step,
                    demonstrated_button=btn,
                    start_cold=start_cold,
                    seed=birth_seed,
                )
                pairs.append(res)
                total += 1
                if res["pair_passed"]:
                    passed += 1

    return {
        "pair_accuracy": passed / max(total, 1),
        "passed": passed,
        "total": total,
        "correct_a_rate": float(np.mean([p["correct_a"] for p in pairs])),
        "correct_b_rate": float(np.mean([p["correct_b"] for p in pairs])),
    }
