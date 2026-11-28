"""NeuroGenesis V2: Modular 8-Population Neural-Native Autonomous Organism.

Populations (Section 4):
  1. Sensory encoding (spiking LIF/AdEx)
  2. Recurrent working memory (spiking E/I + Tsodyks-Markram STP + bistable pools)
  3. Fast episodic memory (6 comparable local synaptic binding rules)
  4. Slow semantic memory (salience-gated consolidation + offline replay)
  5. Predictive population (local predictive coding + recurrent rollout + dendritic compatibility)
  6. Homeostatic / value population (innate thermal, energy, activity, novelty, uncertainty drives)
  7. Motor / action population (spiking lateral-inhibition WTA competition)
  8. Neuromodulatory population (DA, NE, ACh, 5-HT)

Autonomy levels (Section 5):
  - Level 3 (default, primary V2): Fully neural-native action selection via Predictive x Value
    dendritic energy compatibility driving the Spiking Motor WTA population; ZERO external
    action ranking, ZERO Python parity array, ZERO single-slot pending variable.
  - Level 2: Neural predictive population + continuous softmax/argmax readout (diagnostic intermediate).
  - Level 1: V2 memory + multi-action eligibility with V1-style external evaluator (causal comparison).
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from .config import DEFAULT_GENOME_V2, FAST_MEMORY_RULES, NEURON_TYPES, sanitize_genome_v2
from .dynamics import SpikingPopulation
from .eligibility import TemporalEligibilityBank
from .language import AcousticLanguageCortex
from .memory import OUTCOME_DIM, DualMemorySystem

CUE_DIM = 32
FEAT_DIM = 16
CONTEXT_DIM = 8


def _default_action_features(n_actions: int) -> np.ndarray:
    """Fixed orthogonal panel-position sensory signatures for buttons 0..n_actions-1.

    Encodes only physical button location on the panel; contains ZERO effect labels.
    """
    feats = np.zeros((n_actions, FEAT_DIM), dtype=float)
    for a in range(n_actions):
        # Spread orthogonal 2-hot sensory signature across 16 channels
        c1 = (2 * a) % FEAT_DIM
        c2 = (2 * a + 1) % FEAT_DIM
        feats[a, c1] = 1.0
        feats[a, c2] = 0.75
    return feats


class NeuralOrganismV2:
    """Complete 8-population locally learning neural organism."""

    def __init__(
        self,
        genome: dict[str, Any] | None,
        seed: int,
        n_actions: int = 5,
        interventions: dict[str, bool] | None = None,
    ) -> None:
        self.g = sanitize_genome_v2(genome)
        self.seed = int(seed)
        self.n_actions = int(n_actions)
        self.flags = dict(interventions or {})
        self.autonomy_level = int(self.flags.get("autonomy_level", self.g.get("autonomy_level", 3)))
        if self.flags.get("reintroduce_v1_evaluator", False):
            self.autonomy_level = 1

        self.rng = np.random.default_rng(self.seed)
        child_seeds = self.rng.integers(0, 2**32 - 1, size=8)

        n_type = NEURON_TYPES[int(self.g["neuron_type"]) % len(NEURON_TYPES)]
        cont_mode = bool(self.flags.get("replace_snn_continuous_ann", False))
        no_spk = bool(self.flags.get("disable_spiking", False))
        no_rec = bool(self.flags.get("disable_recurrence", False))
        no_inh = bool(self.flags.get("disable_inhibition", False))
        no_plast = bool(self.flags.get("disable_plasticity", False))
        no_struct = bool(self.flags.get("disable_structural", False))

        common_spk = dict(
            neuron_type=n_type,
            exc_fraction=self.g["exc_fraction"],
            threshold=self.g["threshold"],
            membrane_decay=self.g["membrane_decay"],
            adaptation_inc=self.g["adaptation_inc"],
            adaptation_decay=self.g["adaptation_decay"],
            refractory=self.g["refractory"],
            stp_u=self.g["stp_u"],
            stp_tau_f=self.g["stp_tau_f"],
            stp_tau_d=self.g["stp_tau_d"],
            inhibition_strength=self.g["inhibition_strength"],
            weight_scale=self.g["weight_scale"],
            max_delay=self.g["max_delay"],
            stdp_rate=self.g["stdp_rate"],
            stdp_window=self.g["stdp_window"],
            structural_rate=self.g["structural_rate"],
            prune_threshold=self.g["prune_threshold"],
            continuous_mode=cont_mode,
            disable_spiking=no_spk,
            disable_recurrence=no_rec,
            disable_inhibition=no_inh,
            disable_plasticity=no_plast,
            disable_structural=no_struct,
        )

        # 1. Sensory encoding population (spiking LIF/AdEx; smooth RF phase decoding)
        self.n_sensory = int(self.g["n_sensory"])
        sens_spk = dict(common_spk, refractory=0)
        self.sensory = SpikingPopulation(
            self.n_sensory, np.random.default_rng(child_seeds[0]),
            density_rec=0.04, **sens_spk,
        )
        self.nt_rf = max(8, (self.n_sensory * 2) // 5)
        self.nv_rf = max(6, self.n_sensory // 3)
        self.temp_centers = np.linspace(8.0, 52.0, self.nt_rf)
        self.vel_centers = np.linspace(-3.0, 3.0, self.nv_rf)

        # 2. Recurrent working memory population (spiking E/I + STP + bistable pools)
        self.n_wm = int(self.g["n_wm"])
        self.wm = SpikingPopulation(
            self.n_wm, np.random.default_rng(child_seeds[1]),
            density_rec=self.g["density_rec"], **common_spk,
        )
        # Configure structured recurrent micro-pools inside WM (genuine recurrent synapses!)
        self._configure_wm_microcircuits(np.random.default_rng(child_seeds[2]))

        # Feedforward Sensory -> WM plastic synaptic matrix (keep WM bistable toggle pools isolated from sensory crosstalk!)
        ff_rng = np.random.default_rng(child_seeds[3])
        ff_mask = ff_rng.random((self.n_sensory, self.n_wm)) < float(self.g["density_ff"])
        self.W_sens_wm = np.where(
            ff_mask,
            ff_rng.uniform(0.1, 0.9, size=(self.n_sensory, self.n_wm)) * self.g["inter_module_gain"] / np.sqrt(max(1, self.n_sensory * self.g["density_ff"])),
            0.0,
        )
        if self.n_toggle_pools > 0:
            self.W_sens_wm[:, self.wm_toggle_e] = 0.0
            self.W_sens_wm[:, self.wm_toggle_i] = 0.0

        # 3 & 4. Fast episodic + Slow semantic associative memory
        self.n_fast = int(self.g["n_fast"])
        self.n_slow = int(self.g["n_slow"])
        self.memory = DualMemorySystem(
            CUE_DIM, self.n_fast, self.n_slow, np.random.default_rng(child_seeds[4]),
            fast_rule=int(self.g["fast_rule"]),
            bandwidth_k=int(self.g["bandwidth_k"]),
            binding_rate=float(self.g["binding_rate"]),
            memory_decay=float(self.g["memory_decay"]),
            consolidation_rate=float(self.g["consolidation_rate"]),
            hopfield_beta=float(self.g["hopfield_beta"]),
            fast_enabled=not bool(self.flags.get("disable_fast_memory", False)),
            slow_enabled=not bool(self.flags.get("disable_slow_memory", False)),
            replay_enabled=not bool(self.flags.get("disable_replay", False)),
            disable_plasticity=no_plast,
        )
        # Optional memory replacement interventions (Section 15)
        self.ext_mem_mode = (
            "dictionary" if self.flags.get("replace_mem_dictionary", False)
            else ("knn" if self.flags.get("replace_mem_knn", False) else None)
        )
        self.ext_dict: dict[tuple, np.ndarray] = {}
        self.ext_knn_keys: list[np.ndarray] = []
        self.ext_knn_vals: list[np.ndarray] = []

        # 5. Predictive population (n_pred units: distributed latent prediction + local error)
        self.n_pred = int(self.g["n_pred"])
        pred_rng = np.random.default_rng(child_seeds[5])
        self.pred_proj_in = pred_rng.normal(0.0, 1.0 / np.sqrt(OUTCOME_DIM + 4), size=(OUTCOME_DIM + 4, self.n_pred))
        self.pred_activity = np.zeros(self.n_pred, dtype=float)
        self.last_pred_error = np.zeros(OUTCOME_DIM, dtype=float)
        self.last_pred_outcomes = np.zeros((self.n_actions, OUTCOME_DIM), dtype=float)
        self.last_pred_fam = np.zeros(self.n_actions, dtype=float)

        # 6. Homeostatic / Value population (n_value units driven by sensory spikes)
        self.n_value = int(self.g["n_value"])
        self.value_activity = np.zeros(self.n_value, dtype=float)

        # 7. Motor / Action WTA spiking population (n_motor >= n_actions)
        self.n_motor = max(self.n_actions, int(self.g["n_motor"]))
        self.motor = SpikingPopulation(
            self.n_motor, np.random.default_rng(child_seeds[6]),
            density_rec=0.0, **common_spk,
        )
        self.motor_group = np.arange(self.n_motor) % self.n_actions
        self._configure_motor_wta()

        # Direct plastic sensorimotor pathway: (Sensory + WM) -> Motor (three-factor R-STDP)
        sm_rng = np.random.default_rng(child_seeds[7])
        sm_in = self.n_sensory + self.n_wm
        self.W_sm_mask = sm_rng.random((sm_in, self.n_motor)) < float(self.g["density_ff"])
        self.W_sm = np.where(
            self.W_sm_mask,
            sm_rng.normal(0.0, 0.15 * self.g["weight_scale"], size=(sm_in, self.n_motor)),
            0.0,
        )
        self.elig_sm = np.zeros_like(self.W_sm)

        # 8. Neuromodulatory population (n_mod units encoding DA, NE, ACh, 5-HT)
        self.n_mod = int(self.g["n_mod"])
        self.mod_activity = np.zeros(self.n_mod, dtype=float)
        self.neuromod = {"DA": 0.0, "NE": 0.0, "ACh": 0.5, "5HT": 0.0}

        # Multi-action temporal eligibility trace bank (Section 8)
        self.eligibility = TemporalEligibilityBank(
            self.n_actions, CUE_DIM,
            fast_decay=float(self.g["elig_fast_decay"]),
            med_decay=float(self.g["elig_med_decay"]),
            slow_decay=float(self.g["elig_slow_decay"]),
            elig_mix=float(self.g["elig_mix"]),
            disabled=bool(self.flags.get("disable_eligibility", False)),
        )

        # 9. Optional Acoustic Language Cortex (opt-in; deterministic independent seed preserves V2 RNG!)
        self.enable_language = bool(self.flags.get("enable_language", self.g.get("enable_language", False)))
        if self.enable_language:
            lang_rng = np.random.default_rng((self.seed * 2654435761 + 1013904223) & 0xFFFFFFFF)
            self.language: AcousticLanguageCortex | None = AcousticLanguageCortex(
                lang_rng,
                n_auditory=int(self.g["n_auditory"]),
                n_lexicon=int(self.g["n_lexicon"]),
                n_vocal=int(self.g["n_vocal"]),
                k_lex=int(self.g["lang_k"]),
                neuron_type=n_type,
                lex_lr=float(self.g["lang_lex_lr"]),
                seq_lr=float(self.g["lang_seq_lr"]),
                vocal_diva_lr=float(self.g["lang_vocal_diva_lr"]),
                vocal_rl_lr=float(self.g["lang_vocal_rl_lr"]),
                consolidation_rate=float(self.g["consolidation_rate"]),
                body_dim=5,
                feedback_mode=str(self.flags.get("lang_feedback_mode", self.g.get("lang_feedback_mode", "baseline"))),
                common_spk=common_spk,
                disable_language=bool(self.flags.get("disable_language", False)),
                disable_plasticity=no_plast,
            )
            # Sparse bridge from Language STG assemblies -> Working Memory stimulus ensemble
            bridge_dim = max(1, len(self.wm_stim_ids))
            self.W_lang_wm = lang_rng.normal(0.0, 0.35 / np.sqrt(max(1, int(self.g["lang_k"]))), size=(self.language.n_lexicon, bridge_dim))
        else:
            self.language = None
            self.W_lang_wm = np.empty((0, 0), dtype=float)

        # Lightweight stats & episode transient tracking
        self.steps = 0
        self.stats: dict[str, Any] = {"ops": 0, "motor_spikes": 0, "silent_decisions": 0}
        self.last_event: dict[str, Any] = {}
        self.last_motor_counts = np.zeros(self.n_actions, dtype=float)
        self.last_motor_drive = np.zeros(self.n_actions, dtype=float)
        self.reset_episode()

    def _configure_wm_microcircuits(self, rng: np.random.Generator) -> None:
        """Partition WM into 3 functional spiking recurrent sub-ensembles:
        - Stimulus/context buffer (persistent attractor cells)
        - Thermal-drift reverberator (positive/negative velocity cells)
        - Action-state bistable E/I flip-flop micro-pools (replaces Python parity!)
        """
        n = self.n_wm
        # Allocate 2 neurons per action (1 persistent E cell, 1 reset I interneuron) at end of WM
        n_toggle_slots = min(max(0, n - 8), 2 * self.n_actions)
        self.wm_toggle_e = np.arange(n - n_toggle_slots, n, 2, dtype=np.int32)
        self.wm_toggle_i = np.arange(n - n_toggle_slots + 1, n, 2, dtype=np.int32)
        self.n_toggle_pools = min(len(self.wm_toggle_e), len(self.wm_toggle_i), self.n_actions)
        self.wm_toggle_e = self.wm_toggle_e[: self.n_toggle_pools]
        self.wm_toggle_i = self.wm_toggle_i[: self.n_toggle_pools]

        rem = max(4, n - n_toggle_slots)
        self.wm_stim_ids = np.arange(0, max(2, rem // 2), dtype=np.int32)
        self.wm_vel_ids = np.arange(len(self.wm_stim_ids), rem, dtype=np.int32)

        # Wire gentle persistent self-recurrence on stimulus & toggle-E cells (respected by disable_recurrence!)
        if not self.wm.disable_recurrence:
            # Stimulus persistence ring (sustained reverberation across delay ticks)
            for idx in self.wm_stim_ids:
                partner = int(self.wm_stim_ids[(idx + 1) % len(self.wm_stim_ids)])
                if partner != idx:
                    self.wm.mask[idx, partner] = True
                    self.wm.excitatory[idx] = True
                    self.wm.W[idx, partner] = 0.55 * self.wm.threshold_base
                    self.wm.axon_delay[idx] = 1
            # Bistable toggle micro-pools: E_a self-excites via short recurrent loop; I_a inhibits E_a
            for a in range(self.n_toggle_pools):
                e_id = int(self.wm_toggle_e[a])
                i_id = int(self.wm_toggle_i[a])
                self.wm.excitatory[e_id] = True
                self.wm.excitatory[i_id] = False if not self.wm.disable_inhibition else True
                self.wm.axon_delay[e_id] = 1
                self.wm.axon_delay[i_id] = 1
                # Suppress cross-talk into toggle pools from random background cells
                self.wm.W[:, e_id] = 0.0
                self.wm.W[:, i_id] = 0.0
                self.wm.mask[:, e_id] = False
                self.wm.mask[:, i_id] = False
        self.wm.refresh_edges()

        # Fixed stimulus projection matrix into wm_stim_ids (for Level 0 WM + Level 6 context)
        self.W_ctx_wm = rng.normal(0.0, 0.75, size=(CONTEXT_DIM, len(self.wm_stim_ids)))
        # Continuous reverberatory state of WM bistable pools (maintained strictly through WM recurrent dynamics!)
        self.wm_bistable = np.zeros(self.n_actions, dtype=float)
        self.wm_stim_trace = np.zeros(len(self.wm_stim_ids), dtype=float)
        self.wm_vel_trace = 0.0

    def _configure_motor_wta(self) -> None:
        """Wire within-assembly excitation and across-assembly lateral inhibition in Motor WTA."""
        self.motor.mask.fill(False)
        self.motor.W.fill(0.0)
        if self.motor.disable_recurrence:
            return
        w_exc = 0.25 * self.motor.threshold_base
        w_inh = 0.0 if self.motor.disable_inhibition else float(self.g["motor_wta_inhib"]) * self.motor.threshold_base / max(1.0, self.n_motor / self.n_actions)
        for i in range(self.n_motor):
            self.motor.axon_delay[i] = 1
            for j in range(self.n_motor):
                if i == j:
                    continue
                if self.motor_group[i] == self.motor_group[j]:
                    self.motor.mask[i, j] = True
                    self.motor.W[i, j] = w_exc
                elif w_inh > 0.0:
                    self.motor.mask[i, j] = True
                    self.motor.W[i, j] = -w_inh
        self.motor.refresh_edges()

    def reset_episode(self) -> None:
        """Reset transient neural dynamics & working memory for a new room (keeps learned synaptic weights!)."""
        self.sensory.reset_transient()
        self.wm.reset_transient()
        self.motor.reset_transient()
        self.eligibility.reset_episode()
        self.wm_bistable.fill(0.0)
        self.wm_stim_trace.fill(0.0)
        self.wm_vel_trace = 0.0
        self.homeo_integrator = 0.0
        self.homeo_integrator = 0.0
        self.pred_activity.fill(0.0)
        self.last_pred_error.fill(0.0)
        self.value_activity.fill(0.0)
        self.mod_activity.fill(0.0)
        self.neuromod = {"DA": 0.0, "NE": 0.0, "ACh": 0.5, "5HT": 0.0}
        self.prev_temp: float | None = None
        self.last_dtemp = 0.0
        self.last_action = 0
        self.last_obs_vec = np.zeros(5, dtype=float)
        self.last_context = np.zeros(CONTEXT_DIM, dtype=float)
        self.last_action_features = _default_action_features(self.n_actions)
        self.last_discomfort = 0.0
        self.last_event = {}
        self.v1_parity = np.zeros(self.n_actions, dtype=float)  # Used ONLY if autonomy_level == 1 (V1 evaluator intervention)
        self.v1_integral = 0.0
        self.v1_slope = 0.0

    def reset_working_memory(self) -> None:
        """Explicit intervention (Section 15 / 22): wipe membrane potentials & recurrent WM activity mid-episode."""
        self.wm.reset_transient()
        self.wm_bistable.fill(0.0)
        self.wm_stim_trace.fill(0.0)
        self.wm_vel_trace = 0.0
        self.homeo_integrator = 0.0

    def _parse_obs(self, obs: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unpack either V1-style 4-float array or V2 structured observation dict."""
        if isinstance(obs, dict):
            base = np.asarray(obs["state"], dtype=float)
            if base.size == 4:
                base = np.append(base, 1.0)  # default vent=open (1.0)
            ctx = np.asarray(obs.get("context", np.zeros(CONTEXT_DIM)), dtype=float)
            if ctx.size < CONTEXT_DIM:
                ctx = np.pad(ctx, (0, CONTEXT_DIM - ctx.size))
            else:
                ctx = ctx[:CONTEXT_DIM]
            feats = obs.get("action_features")
            if feats is None:
                af = _default_action_features(self.n_actions)
            else:
                af = np.asarray(feats, dtype=float)
                if af.shape != (self.n_actions, FEAT_DIM):
                    out_af = np.zeros((self.n_actions, FEAT_DIM), dtype=float)
                    r = min(self.n_actions, af.shape[0])
                    c = min(FEAT_DIM, af.shape[1])
                    out_af[:r, :c] = af[:r, :c]
                    af = out_af
            return base[:5].copy(), ctx.copy(), af.copy()

        arr = np.asarray(obs, dtype=float).ravel()
        if arr.size == 4:
            arr = np.append(arr, 1.0)
        elif arr.size < 5:
            arr = np.pad(arr, (0, 5 - arr.size))
        return arr[:5].copy(), np.zeros(CONTEXT_DIM, dtype=float), _default_action_features(self.n_actions)

    def _sensory_encode_and_step(
        self, state5: np.ndarray, ctx: np.ndarray, toggle_action: int, mod_da: float, dtemp_override: float | None = None
    ) -> tuple[float, float, float]:
        """Drive Sensory & Working Memory spiking populations and decode population-vector neural readouts."""
        temp, light, sound, power, vent = state5
        dtemp = float(self.last_dtemp) if dtemp_override is None else float(dtemp_override)

        # Build sensory external current vector (Gaussian RFs for T and dT, channels for binary/context)
        s_curr = np.zeros(self.n_sensory, dtype=float)
        t_sigma = max(2.8, 44.0 / max(4, self.nt_rf) * 0.95)
        v_sigma = max(0.38, 6.0 / max(4, self.nv_rf) * 0.95)
        s_curr[: self.nt_rf] = 1.65 * self.sensory.threshold_base * np.exp(-0.5 * ((temp - self.temp_centers) / t_sigma) ** 2)
        s_curr[self.nt_rf : self.nt_rf + self.nv_rf] = 1.65 * self.sensory.threshold_base * np.exp(-0.5 * ((dtemp - self.vel_centers) / v_sigma) ** 2)
        rem_start = self.nt_rf + self.nv_rf
        rem_n = self.n_sensory - rem_start
        if rem_n > 0:
            aux = np.array([light, sound, power, vent, 1.0, *ctx[:4]], dtype=float)
            s_curr[rem_start:] = 1.15 * self.sensory.threshold_base * np.resize(aux, rem_n)

        # Integrate sensory spiking population over 4 micro-ticks (primary sensory RFs use fixed/homeostatic encoding)
        self.sensory.v.fill(0.0)
        spk_acc = np.zeros(self.n_sensory, dtype=float)
        for _ in range(4):
            spk_acc += self.sensory.step(s_curr, modulator=0.0, learn=False)
        s_rate = spk_acc / 4.0

        # Decode temperature & velocity STRICTLY from Sensory spiking population activity!
        # Sub-threshold membrane currents supplement spike counts only when neurons are actively spiking!
        temp_act = s_rate[: self.nt_rf]
        temp_sum = float(temp_act.sum())
        sens_gate = float(np.clip(temp_sum / 0.15, 0.0, 1.0))
        if temp_sum > 1e-6:
            # Weighted population vector using spikes + subthreshold RF membrane activity (gated by spikes)
            rf_w = temp_act + 0.18 * np.maximum(0.0, self.sensory.v[: self.nt_rf])
            decoded_temp = float((rf_w @ self.temp_centers) / max(1e-9, float(rf_w.sum())))
        else:
            decoded_temp = 24.0

        vel_act = s_rate[self.nt_rf : self.nt_rf + self.nv_rf]
        vel_sum = float(vel_act.sum())
        if vel_sum > 1e-6:
            vr_w = vel_act + 0.18 * np.maximum(0.0, self.sensory.v[self.nt_rf : self.nt_rf + self.nv_rf])
            decoded_vel = float((vr_w @ self.vel_centers) / max(1e-9, float(vr_w.sum())))
        else:
            decoded_vel = 0.0

        # Drive Working Memory spiking population (unless disabled!)
        if self.flags.get("disable_working_memory", False):
            self.wm.reset_transient()
            self.wm_bistable.fill(0.0)
            self.wm_stim_trace.fill(0.0)
            self.wm_vel_trace = 0.0
            wm_vel = 0.0
        else:
            wm_curr = s_rate @ self.W_sens_wm
            if len(self.wm_stim_ids) > 0:
                ctx_drive = np.maximum(0.0, ctx @ self.W_ctx_wm)
                rec_keep = 0.0 if self.wm.disable_recurrence else (0.72 * self.wm_stim_trace)
                wm_curr[self.wm_stim_ids] += sens_gate * (1.2 * ctx_drive + rec_keep)

            if len(self.wm_vel_ids) > 0:
                half_v = max(1, len(self.wm_vel_ids) // 2)
                pos_ids = self.wm_vel_ids[:half_v]
                neg_ids = self.wm_vel_ids[half_v:]
                wm_curr[pos_ids] += sens_gate * max(0.0, decoded_vel) * 1.2
                wm_curr[neg_ids] += sens_gate * max(0.0, -decoded_vel) * 1.2

            # Bistable toggle micro-pools: ONLY receive recurrent self-drive + single-pulse motor efference!
            for a in range(1, self.n_toggle_pools):
                e_id = int(self.wm_toggle_e[a])
                i_id = int(self.wm_toggle_i[a])
                wm_curr[e_id] = 0.0
                wm_curr[i_id] = 0.0
                if not self.wm.disable_recurrence and self.wm_bistable[a] > 0.4:
                    wm_curr[e_id] += 1.45 * self.wm.threshold_base
                if toggle_action == a:
                    # Ensure strong motor efference burst reaches ready toggle pool without refractory drop
                    self.wm.refrac[e_id] = 0
                    self.wm.refrac[i_id] = 0
                    self.wm.adapt[e_id] = 0.0
                    self.wm.adapt[i_id] = 0.0
                    if self.wm_bistable[a] < 0.4:
                        self.wm.v[e_id] = max(0.0, self.wm.v[e_id])
                        wm_curr[e_id] += 2.6 * self.wm.threshold_base
                    elif not self.wm.disable_inhibition:
                        # Shunting inhibition clamps persistent cell back to resting potential (0.0)
                        wm_curr[i_id] += 2.6 * self.wm.threshold_base
                        self.wm.v[e_id] = 0.0
                        wm_curr[e_id] = -0.3 * self.wm.threshold_base

            wm_spk = self.wm.step(wm_curr, modulator=mod_da, learn=(dtemp_override is not None))

            if len(self.wm_stim_ids) > 0:
                stp_gain = float(np.mean(self.wm.stp_u[self.wm_stim_ids] * self.wm.stp_x[self.wm_stim_ids]))
                decay_s = 0.25 if self.wm.disable_recurrence else float(np.clip(0.84 + 0.14 * stp_gain, 0.5, 0.96))
                self.wm_stim_trace = decay_s * self.wm_stim_trace + 0.45 * wm_spk[self.wm_stim_ids]
                self.wm_stim_trace = np.clip(self.wm_stim_trace, 0.0, 1.5)

            # Read bistable state cleanly from actual E/I pool spikes (and decay if recurrence broken!)
            for a in range(1, self.n_toggle_pools):
                e_id = int(self.wm_toggle_e[a])
                i_id = int(self.wm_toggle_i[a])
                if self.wm.disable_spiking or self.wm.disable_recurrence:
                    self.wm_bistable[a] = 0.0
                elif toggle_action == a:
                    if wm_spk[i_id] > 0.2 and not self.wm.disable_inhibition:
                        self.wm_bistable[a] = 0.0
                    elif wm_spk[e_id] > 0.2:
                        self.wm_bistable[a] = 1.0
                else:
                    # Sustain cleanly via active E spikes/refraction without spurious drift
                    if self.wm_bistable[a] > 0.4 and (wm_spk[e_id] > 0.2 or self.wm.refrac[e_id] > 0):
                        self.wm_bistable[a] = 1.0
                    else:
                        self.wm_bistable[a] *= 0.96

            wm_active = float(np.clip(self.wm.rate.sum() / 0.12, 0.0, 1.0))
            if self.wm.disable_spiking or self.wm.disable_recurrence:
                self.wm_vel_trace = 0.0
            else:
                self.wm_vel_trace = 0.10 * self.wm_vel_trace + 0.90 * (decoded_vel * sens_gate * (0.5 + 0.5 * wm_active))
            wm_vel = float(self.wm_vel_trace)

        self.stats["ops"] += int(self.n_sensory * self.n_wm * self.g["density_ff"])
        return decoded_temp, wm_vel, sens_gate

    def _build_cue(self, state5: np.ndarray, ctx: np.ndarray, action_feat: np.ndarray, wm_gate: float = 1.0) -> np.ndarray:
        """Assemble 32-D neural cue vector from sensory affordance features, context, & state."""
        temp, light, sound, power, vent = state5
        cue = np.zeros(CUE_DIM, dtype=float)
        # [0:16]: Sensory affordance features (fixed panel signature OR Level 5 continuous features)
        cue[:FEAT_DIM] = 1.35 * action_feat
        # [16:24]: Context signature (Level 6/8 context-dependent causality + WM sustained context)
        wm_ctx = np.zeros(CONTEXT_DIM, dtype=float)
        if not self.flags.get("disable_working_memory", False) and len(self.wm_stim_ids) > 0:
            # Project WM trace back into context space so persistent WM context works after cue offset
            wm_ctx = np.tanh((self.wm_stim_trace @ self.W_ctx_wm.T) / max(1.0, len(self.wm_stim_ids) * 0.25)) * wm_gate
        eff_ctx = ctx + 0.35 * wm_ctx
        cue[16:24] = 2.20 * eff_ctx
        # [24:28]: Enabling context bits (power, vent, light, sound) - strongly represented for L6/L7!
        cue[24] = 2.10 * (2.0 * power - 1.0)
        cue[25] = 2.10 * (2.0 * vent - 1.0)
        cue[26] = 0.12 * light
        cue[27] = 0.12 * sound
        # [28:32]: Mild thermal & velocity context (small weight preserves cross-temp 1-shot transfer!)
        cue[28] = 0.16 * float(np.tanh((temp - 24.0) / 14.0))
        cue[29] = 0.12 * float(np.tanh(self.wm_vel_trace))
        cue[30] = 0.50  # constant bias neuron
        cue[31] = 0.10 * float(np.tanh(self.last_discomfort / 100.0))
        return cue

    def _mem_predict_batch(self, cues: np.ndarray, state5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict via neural DualMemorySystem OR intervention replacement (dictionary / kNN)."""
        if self.ext_mem_mode == "dictionary":
            outs = np.zeros((cues.shape[0], OUTCOME_DIM), dtype=float)
            fams = np.zeros(cues.shape[0], dtype=float)
            for a in range(cues.shape[0]):
                key = (a, int(state5[3] >= 0.5), int(state5[4] >= 0.5), tuple(np.round(cues[a, 16:20], 1)))
                if key in self.ext_dict:
                    outs[a] = self.ext_dict[key]
                    fams[a] = 1.0
            return outs, fams
        if self.ext_mem_mode == "knn":
            outs = np.zeros((cues.shape[0], OUTCOME_DIM), dtype=float)
            fams = np.zeros(cues.shape[0], dtype=float)
            if not self.ext_knn_keys:
                return outs, fams
            K = np.stack(self.ext_knn_keys)
            V = np.stack(self.ext_knn_vals)
            kn = np.maximum(1e-9, np.linalg.norm(K, axis=1))
            for a in range(cues.shape[0]):
                cn = max(1e-9, float(np.linalg.norm(cues[a])))
                sims = (K @ cues[a]) / (kn * cn)
                top = np.argsort(sims)[-3:]
                w = np.maximum(0.0, sims[top] - 0.55)
                if w.sum() > 1e-6:
                    outs[a] = (w[:, None] * V[top]).sum(axis=0) / w.sum()
                    fams[a] = float(np.clip((sims[top[-1]] - 0.55) / 0.40, 0.0, 1.0))
            return outs, fams
        return self.memory.predict_batch(cues)

    def _mem_learn(self, action: int, cue: np.ndarray, state5: np.ndarray, outcome: np.ndarray, weight: float, salience: float) -> float:
        if self.flags.get("disable_plasticity", False):
            return 0.0
        if self.ext_mem_mode == "dictionary":
            key = (int(action), int(state5[3] >= 0.5), int(state5[4] >= 0.5), tuple(np.round(cue[16:20], 1)))
            old = self.ext_dict.get(key, np.zeros(OUTCOME_DIM))
            self.ext_dict[key] = (1.0 - weight) * old + weight * outcome[:OUTCOME_DIM]
            return float(np.sum(np.abs(self.ext_dict[key] - old)))
        if self.ext_mem_mode == "knn":
            self.ext_knn_keys.append(cue.copy())
            self.ext_knn_vals.append(outcome[:OUTCOME_DIM].copy())
            if len(self.ext_knn_keys) > 256:
                self.ext_knn_keys.pop(0)
                self.ext_knn_vals.pop(0)
            return float(np.sum(np.abs(outcome[:OUTCOME_DIM])))
        return self.memory.learn(cue, outcome, weight=weight, salience=salience)

    def _update_value_and_neuromod(
        self, decoded_temp: float, sens_gate: float, mean_fam: float, reward: float, pred_err_norm: float
    ) -> None:
        """Compute Homeostatic/Value population & 4 Neuromodulators (DA, NE, ACh, 5-HT)."""
        t_err = (decoded_temp - 24.0) * sens_gate
        hot_drive = float(np.tanh(max(0.0, t_err) / 4.5))
        cold_drive = float(np.tanh(max(0.0, -t_err) / 4.5))
        comfort_drive = float(np.exp(-0.5 * (t_err / 1.15) ** 2)) * sens_gate
        energy_drive = float(np.clip(self.motor.rate.mean() + self.wm.rate.mean(), 0.0, 1.0))
        novelty_drive = float(np.clip(1.0 - mean_fam, 0.0, 1.0))

        base_drives = np.array([hot_drive, cold_drive, comfort_drive, energy_drive, novelty_drive], dtype=float)
        self.value_activity = np.resize(base_drives, self.n_value)

        # Neuromodulators (zeroed DA/NE if disable_reward_mod!)
        no_mod = bool(self.flags.get("disable_reward_mod", False))
        da = 0.0 if no_mod else float(self.g["da_gain"] * np.tanh(reward / 18.0))
        ne = 0.0 if no_mod else float(np.clip((pred_err_norm - self.g["ne_threshold"]) * 2.5, 0.0, 2.0))
        ach = float(np.clip((1.0 - comfort_drive) * (0.20 + 0.80 * novelty_drive), 0.02, 1.0))
        serotonin = float(self.g["serotonin_quiescence"] * comfort_drive)
        self.neuromod = {"DA": da, "NE": ne, "ACh": ach, "5HT": serotonin}
        self.mod_activity = np.resize(np.array([da, ne, ach, serotonin]), self.n_mod)

    def predict(self, obs: Any, action: int) -> tuple[np.ndarray, float]:
        """Query the organism's neural memory + predictive population for an action (readout only)."""
        state5, ctx, af = self._parse_obs(obs)
        a = int(action)
        cue = self._build_cue(state5, ctx, af[a])
        if self.flags.get("disable_predictive", False):
            return np.zeros(OUTCOME_DIM, dtype=float), 0.0
        if self.flags.get("randomize_predictive", False):
            return self.rng.normal(0.0, 1.0, size=OUTCOME_DIM), float(self.rng.uniform(0.0, 1.0))
        outs, fams = self._mem_predict_batch(cue[None, :], state5)
        out = outs[0]
        fam = float(fams[0])
        # Update predictive population latent representation
        pred_in = np.r_[out, state5[:4] / 25.0]
        self.pred_activity = np.tanh(pred_in @ self.pred_proj_in)
        return out, fam

    def read_working_memory(self) -> np.ndarray:
        """Readout of the spiking recurrent WM stimulus sub-ensemble (used in Level 0 WM assays)."""
        if self.flags.get("disable_working_memory", False) or self.wm.disable_spiking:
            return np.zeros(CONTEXT_DIM, dtype=float)
        if len(self.wm_stim_ids) == 0:
            return np.zeros(CONTEXT_DIM, dtype=float)
        return np.tanh((self.wm_stim_trace @ self.W_ctx_wm.T) / max(1.0, len(self.wm_stim_ids) * 0.25))

    def choose(self, obs: Any) -> int:
        """Select action via the 8-population neural-native pathway (or intermediate autonomy mode)."""
        state5, ctx, af = self._parse_obs(obs)
        self.last_obs_vec = state5.copy()
        self.last_context = ctx.copy()
        self.last_action_features = af.copy()

        # 1. Run Sensory & Working Memory spiking populations (toggle_action=0 here; toggle occurs ONCE in observe!)
        decoded_temp, wm_vel, sens_gate = self._sensory_encode_and_step(
            state5, ctx, 0, self.neuromod["DA"]
        )

        # 2. Construct neural cues for all candidate motor action assemblies
        cues = np.stack([self._build_cue(state5, ctx, af[a]) for a in range(self.n_actions)])

        # 3. Query Fast + Slow Memory -> Predictive Population
        if self.flags.get("disable_predictive", False):
            pred_out = np.zeros((self.n_actions, OUTCOME_DIM), dtype=float)
            pred_fam = np.zeros(self.n_actions, dtype=float)
        elif self.flags.get("randomize_predictive", False):
            pred_out = self.rng.normal(0.0, 1.2, size=(self.n_actions, OUTCOME_DIM))
            pred_fam = self.rng.uniform(0.0, 1.0, size=self.n_actions)
        else:
            pred_out, pred_fam = self._mem_predict_batch(cues, state5)

        self.last_pred_outcomes = pred_out.copy()
        self.last_pred_fam = pred_fam.copy()

        # 4. Update Homeostatic/Value & Neuromodulatory populations
        mean_fam = float(np.mean(pred_fam[1:])) if self.n_actions > 1 else 0.0
        self._update_value_and_neuromod(decoded_temp, sens_gate, mean_fam, self.neuromod["DA"], float(np.linalg.norm(self.last_pred_error)))

        # 5. Compute Predictive Population activity + WM toggle dendritic modulation
        t_err = (decoded_temp - 24.0) * sens_gate
        # Hypothalamic homeostatic slow integrator (requires active Sensory + WM; zeroed when disabled!)
        if self.flags.get("disable_working_memory", False) or self.flags.get("disable_spiking", False) or self.wm.disable_recurrence:
            self.homeo_integrator = 0.0
        else:
            self.homeo_integrator = float(np.clip(0.84 * self.homeo_integrator + 0.16 * np.clip(t_err, -2.0, 2.0), -1.1, 1.1))
        wm_mod = float(self.g["wm_toggle_mod"])
        toggle_sign = 1.0 - 2.0 * wm_mod * self.wm_bistable[: self.n_actions]
        eff_dt = pred_out[:, 0] * toggle_sign
        eff_dt[0] = 0.0  # Wait assembly exerts zero button impulse
        horizon = float(self.g["pred_horizon"])

        # Energy-based compatibility between predicted sensory state and desired internal state (Section 9)
        pred_future_err = t_err + self.homeo_integrator + horizon * (wm_vel + eff_dt)
        compat = -np.abs(pred_future_err) + 0.03 * np.tanh(pred_out[:, 5] / 15.0)

        # Recurrent predictive settling (rollout_depth >= 1) for compositional tasks (Level 7)
        # Purely driven by predicted state vector feeding back into Memory -> Predictive!
        rollout_depth = 0 if (self.wm.disable_recurrence or self.flags.get("disable_predictive", False)) else int(self.g["rollout_depth"])
        if rollout_depth >= 1 and not self.flags.get("randomize_predictive", False):
            # Detect actions predicted to change enabling context channels (power/vent)
            for a in range(1, self.n_actions):
                if pred_fam[a] < 0.25:
                    continue
                d_enabling = pred_out[a, 3:5] * toggle_sign[a]
                if np.max(np.abs(d_enabling)) > 0.30:
                    s_next = state5.copy()
                    s_next[0] = decoded_temp + eff_dt[a]
                    s_next[1:5] = np.clip(state5[1:5] + pred_out[a, 1:5] * toggle_sign[a], 0.0, 1.0)
                    cues2 = np.stack([self._build_cue(s_next, ctx, af[b]) for b in range(self.n_actions)])
                    out2, fam2 = self._mem_predict_batch(cues2, s_next)
                    # Best downstream compatibility reachable after neural state transition
                    best_c2 = -1e9
                    for b in range(1, self.n_actions):
                        if b == a or fam2[b] < 0.25:
                            continue
                        err2 = t_err + horizon * (wm_vel + eff_dt[a] + out2[b, 0])
                        c2 = -abs(err2) - 0.18
                        if c2 > best_c2:
                            best_c2 = c2
                    if best_c2 > compat[a]:
                        compat[a] = best_c2

        # Update predictive population continuous neural activity from winning anticipated pattern
        best_p = int(np.argmax(compat))
        self.pred_activity = np.tanh(np.r_[pred_out[best_p], state5[:4] / 25.0] @ self.pred_proj_in)
        self.stats["ops"] += self.pred_proj_in.size

        # Autonomy Level 1: V1 external evaluator intervention (Section 15 comparison only!)
        if self.autonomy_level == 1:
            imp = np.where(self.v1_parity > 0, -pred_out[:, 0], pred_out[:, 0])
            imp[0] = 0.0
            fc = state5[0] + 1.25 * (self.v1_slope + imp)
            sc = -np.abs(fc - 24.0 + self.v1_integral)
            sc[1:] -= 0.12
            urg = min(1.0, max(0.0, abs(state5[0] - 24.0) - 0.65) / 4.35)
            sc[1:] += urg * 1.15 * (1.0 - np.clip(pred_fam[1:], 0.0, 1.0))
            sc += self.rng.uniform(0.0, 0.04, self.n_actions)
            action = int(np.argmax(sc))
            self.last_motor_drive = sc.copy()
            self.last_motor_counts = (np.arange(self.n_actions) == action).astype(float)
            self.last_action = action
            self.last_event = {
                "autonomy_level": 1, "chosen": action, "recall_dT": pred_out[:, 0].tolist(),
                "familiarity": pred_fam.tolist(), "neuromod": dict(self.neuromod),
            }
            return action

        # Compute total neural drive into each Motor action assembly
        urgency = float(np.clip((abs(t_err) - 0.60) / 4.0, 0.0, 1.0)) * sens_gate
        # If the organism ALREADY has a known beneficial action that markedly reduces discomfort
        # over Waiting, attenuate exploratory curiosity (exploit known relief vs explore unknown!)
        best_known_gain = float(np.max(compat[1:] - compat[0])) if self.n_actions > 1 else 0.0
        explore_suppress = 0.12 if best_known_gain > 0.45 else 1.0
        ach_curiosity = np.zeros(self.n_actions, dtype=float)
        ach_curiosity[1:] = explore_suppress * urgency * (0.95 + 0.65 * self.g["ach_explore"]) * (1.0 - np.clip(pred_fam[1:], 0.0, 1.0))
        quiescence = np.zeros(self.n_actions, dtype=float)
        quiescence[0] = 0.14 + 0.55 * self.neuromod["5HT"]

        # Direct spiking sensorimotor contribution (Sensory + WM rates -> Motor)
        sm_in = np.r_[self.sensory.rate, self.wm.rate]
        sm_raw = sm_in @ self.W_sm  # [n_motor]
        sm_by_action = np.bincount(self.motor_group, weights=sm_raw, minlength=self.n_actions) / np.maximum(
            1, np.bincount(self.motor_group, minlength=self.n_actions)
        )
        self.stats["ops"] += int(np.count_nonzero(self.W_sm_mask))

        total_drive = self.g["dendritic_gain"] * compat + ach_curiosity + quiescence + 0.12 * sm_by_action

        # Autonomy Level 2: Diagnostic continuous neural predictive readout (bypasses spiking Motor WTA)
        if self.autonomy_level == 2:
            if self.flags.get("disconnect_motor", False) or self.flags.get("disable_spiking", False):
                action = 0
            elif self.flags.get("randomize_motor", False):
                action = int(self.rng.integers(self.n_actions))
            else:
                noisy = total_drive + self.rng.normal(0.0, 0.05 + 0.25 * self.g["ach_explore"] * urgency, self.n_actions)
                action = int(np.argmax(noisy))
            self.last_motor_drive = total_drive.copy()
            self.last_motor_counts = (np.arange(self.n_actions) == action).astype(float)
            self.last_action = action
            self.last_event = {
                "autonomy_level": 2, "chosen": action, "motor_drive": total_drive.tolist(),
                "recall_dT": pred_out[:, 0].tolist(), "familiarity": pred_fam.tolist(),
                "neuromod": dict(self.neuromod),
            }
            return action

        # Autonomy Level 3 (PRIMARY V2): Spiking Motor Winner-Take-All (WTA) Competition!
        # Map assembly drives into spiking currents via cortical divisive normalization,
        # gated strictly by active sensory/neural drive (so disconnected/silent motor stays silent!).
        self.last_motor_drive = total_drive.copy()
        motor_counts = np.zeros(self.n_actions, dtype=float)
        settle = int(self.g["settle_steps"])

        if self.flags.get("disconnect_motor", False):
            # Disconnecting motor neurons zeroes all incoming currents -> zero spikes -> paralyzed!
            m_curr = np.zeros(self.n_motor, dtype=float)
        elif self.flags.get("randomize_motor", False):
            m_curr = self.rng.uniform(0.5, 2.2, size=self.n_motor) * self.motor.threshold_base
        else:
            d_mean = float(np.mean(total_drive))
            d_std = float(np.std(total_drive))
            z = (total_drive - d_mean) / (d_std + 0.22)
            # Center currents around threshold so top-compatible assemblies cross threshold first
            # while suppressed assemblies remain subthreshold under lateral inhibition.
            # Multiply by sens_gate so a silenced sensory population cannot drive spurious motor firing!
            eff_gate = sens_gate if not self.flags.get("disable_spiking", False) else 0.0
            assembly_curr = eff_gate * self.motor.threshold_base * (0.95 + 0.72 * z)
            m_curr = assembly_curr[self.motor_group]

        # Reset motor transient voltage before each WTA competition window (preserving motor synapses & stats)
        self.motor.v.fill(0.0)
        self.motor.refrac.fill(0)
        self.motor.spike_buf.fill(0.0)
        noise_scale = (0.04 + 0.35 * self.g["ach_explore"] * urgency * (0.2 + 0.8 * self.neuromod["ACh"])) * self.motor.threshold_base
        if self.flags.get("disconnect_motor", False) or self.flags.get("disable_spiking", False):
            noise_scale = 0.0

        for _ in range(settle):
            jitter = self.rng.normal(0.0, noise_scale, size=self.n_motor) if noise_scale > 0 else 0.0
            mspk = self.motor.step(m_curr + jitter, modulator=0.0, learn=False)
            motor_counts += np.bincount(self.motor_group, weights=mspk, minlength=self.n_actions)

        self.last_motor_counts = motor_counts.copy()
        total_mspk = float(motor_counts.sum())
        self.stats["motor_spikes"] += int(total_mspk)

        if total_mspk <= 1e-6:
            # Paralyzed / silent motor population cannot initiate button presses!
            self.stats["silent_decisions"] += 1
            action = 0
        else:
            # Generic WTA decoder: highest motor assembly spike count wins (tie-break by final membrane potential)
            max_c = float(motor_counts.max())
            tied = np.flatnonzero(np.isclose(motor_counts, max_c, atol=1e-6))
            if tied.size == 1:
                action = int(tied[0])
            else:
                v_by_a = np.bincount(self.motor_group, weights=self.motor.v, minlength=self.n_actions)
                action = int(tied[np.argmax(v_by_a[tied])])

        self.last_action = action
        self.last_event = {
            "autonomy_level": 3,
            "chosen": action,
            "motor_spikes": motor_counts.tolist(),
            "motor_drive": total_drive.tolist(),
            "recall_dT": pred_out[:, 0].tolist(),
            "familiarity": pred_fam.tolist(),
            "wm_bistable": self.wm_bistable[: self.n_actions].tolist(),
            "decoded_temp": decoded_temp,
            "wm_vel": wm_vel,
            "neuromod": dict(self.neuromod),
        }
        return action

    def observe(self, before: Any, action: int, after: Any, reward: float) -> None:
        """Apply purely local synaptic plasticity, multi-action eligibility credit, and offline replay."""
        b5, b_ctx, b_af = self._parse_obs(before)
        a5, a_ctx, _ = self._parse_obs(after)
        act = int(action)
        self.steps += 1
        self.prev_temp = float(b5[0])
        self.last_discomfort = float((a5[0] - 24.0) ** 2)

        # 1. Sensory transition & baseline-subtracted thermal innovation (predictive coding error)
        raw_delta = a5 - b5
        baseline_slope = float(self.v1_slope if self.autonomy_level == 1 else self.wm_vel_trace)
        innov = np.zeros(OUTCOME_DIM, dtype=float)
        innov[:5] = raw_delta
        innov[0] = float(raw_delta[0] - baseline_slope)
        innov[5] = float(reward)

        # Prior toggle state BEFORE registering this action (from WM bistable spiking pool!)
        if self.autonomy_level == 1:
            prior_toggle = float(self.v1_parity[act])
            if act > 0:
                self.v1_parity[act] = 1.0 - prior_toggle
        else:
            prior_toggle = float(self.wm_bistable[act]) if act < len(self.wm_bistable) else 0.0
        toggle_sign = 1.0 - 2.0 * float(self.g["wm_toggle_mod"]) * prior_toggle
        # Keep sign cleanly in {-1, +1} when bistable pool is strongly ON/OFF
        if prior_toggle > 0.5:
            toggle_sign = -1.0
        elif prior_toggle < 0.2:
            toggle_sign = 1.0

        # 2. Register action into Multi-Action Temporal Eligibility Bank (NEVER overwrites previous actions!)
        cue_before = self._build_cue(b5, b_ctx, b_af[act])
        self.eligibility.register_action(act, cue_before, toggle_sign, baseline_slope)

        # 3. Compute Neuromodulatory surprise (NE) & dopamine (DA) from sensory innovation
        nonthermal_event = bool(np.any(np.abs(raw_delta[1:5]) > 0.25))
        thermal_surprise = abs(innov[0])
        ne_mag = thermal_surprise + (1.5 if nonthermal_event else 0.0)
        ne_burst = float(max(0.0, ne_mag - float(self.g["ne_threshold"])))
        if self.flags.get("disable_reward_mod", False):
            da = 0.0
        else:
            da = float(self.g["da_gain"] * np.tanh(reward / 18.0))
        self.neuromod["DA"] = da
        self.neuromod["NE"] = float(np.clip(ne_burst * 2.0, 0.0, 2.0))

        # 4. Multi-action Rescorla-Wagner / local predictive error credit assignment across ALL active traces
        candidates = self.eligibility.active_candidates(ne_burst)
        formed_actions: list[int] = []
        if candidates and not self.flags.get("disable_plasticity", False):
            # Trigger update on lag 0 (immediate feedback) OR whenever NE sensory surprise fires!
            has_lag0 = any(c["lag"] == 0 for c in candidates)
            if ne_burst > 0.0 or (has_lag0 and act > 0):
                # Collective multi-trace prediction across active eligible cues (Rescorla-Wagner!)
                cand_cues = np.stack([c["cue"] for c in candidates])
                cand_preds, cand_fams = self._mem_predict_batch(cand_cues, b5)
                weights = np.array([c["weight"] for c in candidates], dtype=float)
                signs = np.array([c["sign"] for c in candidates], dtype=float)

                # Signed collective thermal & sensory prediction
                pred_sum = np.zeros(OUTCOME_DIM, dtype=float)
                for idx_c, c in enumerate(candidates):
                    p = cand_preds[idx_c].copy()
                    p[:5] *= signs[idx_c]
                    pred_sum += weights[idx_c] * p

                # Sensory prediction error
                pred_err = innov - pred_sum
                self.last_pred_error = pred_err.copy()

                # Update each active eligible trace locally using its signed error target!
                for idx_c, c in enumerate(candidates):
                    c_act = c["action"]
                    w = c["weight"]
                    # If only quiet tick at lag 0 (delayed effect not arrived yet!), apply very gentle update
                    # so we don't wipe out delayed causality before the effect lands!
                    if ne_burst <= 0.0 and c["lag"] == 0:
                        if self.eligibility.lag_salience[0] < 0.25:
                            continue
                        w_eff = 0.12 * w
                    else:
                        w_eff = min(1.0, w * (1.25 if len(candidates) > 1 else 1.0))

                    # Target for this candidate: true weighted Rescorla-Wagner residual error
                    local_target = cand_preds[idx_c].copy()
                    signed_err = pred_err.copy()
                    signed_err[:5] *= c["sign"]
                    if len(candidates) == 1 and ne_burst > 0.0:
                        direct = innov.copy()
                        direct[:5] *= c["sign"]
                        local_target = direct
                    else:
                        # If this candidate already reliably explains a non-thermal channel (light/sound)
                        # and has low thermal evidence, avoid leaking cross-modality thermal noise onto it.
                        if nonthermal_event and abs(innov[0]) < 0.15:
                            signed_err[0] = -cand_preds[idx_c, 0] * c["sign"]
                        local_target += min(1.0, 1.25 * w) * signed_err

                    self._mem_learn(c_act, c["cue"], b5, local_target, weight=w_eff, salience=1.0 + ne_burst)
                    formed_actions.append(c_act)

                self.eligibility.update_timing_and_precision(candidates, ne_burst, innov[0], nonthermal_event)
            else:
                self.eligibility.update_timing_and_precision(candidates, 0.0, innov[0], nonthermal_event)
        else:
            self.last_pred_error = innov.copy()

        # 5. Direct three-factor R-STDP plasticity on Sensorimotor pathway (Sensory + WM -> Motor)
        if not self.flags.get("disable_plasticity", False) and not self.flags.get("disable_spiking", False):
            sm_pre = np.r_[self.sensory.rate, self.wm.rate]
            sm_post = (self.motor_group == act).astype(float)
            self.elig_sm = 0.82 * self.elig_sm + np.outer(sm_pre, sm_post) * self.W_sm_mask
            if abs(da) > 1e-4:
                dW_sm = float(self.g["stdp_rate"]) * da * self.elig_sm * self.W_sm_mask
                self.W_sm = np.clip(self.W_sm + dW_sm, -1.5, 1.5)

        # 6. Step Sensory & WM post-transition ONCE with toggle_action=act and actual dtemp!
        self.last_dtemp = float(raw_delta[0])
        self._sensory_encode_and_step(a5, a_ctx, act, da, dtemp_override=self.last_dtemp)
        self.prev_temp = float(a5[0])

        # Maintain V1-style scalar traces ONLY for autonomy_level == 1 intervention comparison
        self.v1_slope = float(a5[0] - b5[0])
        self.v1_integral = float(np.clip(0.88 * self.v1_integral + 0.18 * np.clip(a5[0] - 24.0, -2.0, 2.0), -1.2, 1.2))

        # 7. Periodic offline semantic consolidation replay (Section 7.3)
        replay_freq = max(1, int(self.g["replay_freq"]))
        if self.steps % replay_freq == 0:
            self.memory.offline_replay(steps=2)

        self.last_event = {
            **self.last_event,
            "formation": formed_actions,
            "reward": float(reward),
            "pred_error_norm": float(np.linalg.norm(self.last_pred_error)),
            "eligibility": self.eligibility.trace_summary().tolist(),
            "lag_salience": self.eligibility.lag_salience.tolist(),
        }

    def observe_instruction(self, obs: Any, action: int, grounded_outcome: np.ndarray) -> None:
        """Level 9: Grounded sensory demonstration without physical motor execution."""
        state5, ctx, af = self._parse_obs(obs)
        act = int(action)
        cue = self._build_cue(state5, ctx, af[act])
        out = np.zeros(OUTCOME_DIM, dtype=float)
        g_arr = np.asarray(grounded_outcome, dtype=float).ravel()
        out[: min(OUTCOME_DIM, g_arr.size)] = g_arr[: min(OUTCOME_DIM, g_arr.size)]
        self._mem_learn(act, cue, state5, out, weight=1.0, salience=1.5)
        self.last_event = {"instruction": act, "formation": [act]}

    # Compatible alias with V1 probes
    instruction = observe_instruction

    def hear_acoustics(
        self,
        coch_seq: np.ndarray,
        *,
        learn: bool = True,
        learn_sequence: bool = True,
        salience: float = 1.0,
    ) -> dict[str, Any]:
        """Process raw continuous [T, 24] cochleagram frames through the 9th brain region (Language Cortex)."""
        if self.language is None:
            raise RuntimeError("Acoustic Language Cortex is not enabled on this organism (set enable_language=True)")
        body_state = self.value_activity[:5] if self.value_activity.size >= 5 else np.zeros(5, dtype=float)
        res = self.language.hear_cochleagram(
            coch_seq,
            learn=learn,
            learn_sequence=learn_sequence,
            salience=salience,
            body_state=body_state,
        )
        # Bridge active lexical assembly into Working Memory stimulus trace & shared Neuromodulation
        if not self.flags.get("disable_working_memory", False) and self.W_lang_wm.size > 0 and len(self.wm_stim_ids) > 0:
            z = res["z"]
            idx = np.flatnonzero(z > 1e-6)
            if idx.size > 0:
                lang_drive = np.maximum(0.0, z[idx] @ self.W_lang_wm[idx])
                self.wm_stim_trace = np.clip(0.70 * self.wm_stim_trace + 0.30 * lang_drive, 0.0, 1.5)
        self.neuromod["NE"] = float(np.clip(res["surprise_ne"], 0.0, 2.0))
        self.neuromod["ACh"] = float(np.clip(0.15 + 0.85 * (1.0 - res["familiarity"]), 0.05, 1.0))
        self.mod_activity = np.resize(
            np.array([self.neuromod["DA"], self.neuromod["NE"], self.neuromod["ACh"], self.neuromod["5HT"]]),
            self.n_mod,
        )
        if learn and (self.language.stats["utterances_heard"] % max(4, int(self.g["replay_freq"])) == 0):
            self.language.offline_consolidation_replay(steps=2)
        return res

    def vocalize(
        self,
        *,
        prompt_recent: bool = True,
        external_warmth: float | None = None,
        external_warmth_fn: Any = None,
        learn: bool = True,
        explore_boost: float = 1.0,
        use_fft_self_cochlea: bool = False,
    ) -> dict[str, Any]:
        """Execute a vocal motor babble/response via the spiking Vocal Motor Cortex + DIVA self-hearing loop."""
        if self.language is None:
            raise RuntimeError("Acoustic Language Cortex is not enabled on this organism (set enable_language=True)")
        res = self.language.vocalize_and_learn(
            prompt_recent=prompt_recent,
            external_warmth=external_warmth,
            external_warmth_fn=external_warmth_fn,
            learn=learn,
            explore_boost=explore_boost,
            use_fft_self_cochlea=use_fft_self_cochlea,
        )
        self.neuromod["DA"] = float(np.clip(res.get("total_da", 0.0), -1.0, 2.0))
        self.mod_activity = np.resize(
            np.array([self.neuromod["DA"], self.neuromod["NE"], self.neuromod["ACh"], self.neuromod["5HT"]]),
            self.n_mod,
        )
        return res

    def resource_stats(self) -> dict[str, Any]:
        """Exact transparent accounting of spiking neurons, continuous units, memory units, and ops."""
        spiking_neurons = self.n_sensory + self.n_wm + self.n_motor
        continuous_units = self.n_pred + self.n_value + self.n_mod
        mem_units = (self.n_fast if self.memory.fast_enabled else 0) + (self.n_slow if self.memory.slow_enabled else 0)
        spiking_synapses = (
            self.sensory.synapse_count()
            + self.wm.synapse_count()
            + self.motor.synapse_count()
            + int(np.count_nonzero(self.W_sens_wm))
            + int(np.count_nonzero(self.W_sm_mask))
        )
        mem_train, mem_fixed = self.memory.parameter_count()
        spikes = int(self.sensory.stats["spikes"] + self.wm.stats["spikes"] + self.motor.stats["spikes"])
        circuit_ops = int(self.sensory.stats["ops"] + self.wm.stats["ops"] + self.motor.stats["ops"] + self.stats["ops"])
        mem_ops = int(self.memory.stats["ops"])
        updates = int(self.sensory.stats["updates"] + self.wm.stats["updates"] + self.motor.stats["updates"] + self.memory.stats["updates"])
        w_chg = float(self.sensory.stats["weight_change"] + self.wm.stats["weight_change"] + self.motor.stats["weight_change"] + self.memory.stats["weight_change"])
        rewires = int(self.sensory.stats["rewires"] + self.wm.stats["rewires"] + self.motor.stats["rewires"])
        lang_extra: dict[str, Any] = {}
        if self.language is not None:
            lang_extra = self.language.resource_stats()
            spiking_neurons += int(lang_extra["language_spiking_neurons"])
            spiking_synapses += int(lang_extra["language_synapses"]) + int(self.W_lang_wm.size)
            spikes += int(lang_extra["language_spikes"])
            circuit_ops += int(lang_extra["language_ops"])
            w_chg += float(lang_extra["language_weight_change"])
        return {
            "total_units": spiking_neurons + continuous_units + mem_units,
            "spiking_neurons": spiking_neurons,
            "continuous_units": continuous_units,
            "memory_units": mem_units,
            "spiking_synapses": spiking_synapses,
            "trainable_parameters": spiking_synapses + mem_train,
            "fixed_projection_parameters": mem_fixed + self.pred_proj_in.size,
            "spikes": spikes,
            "motor_spikes": int(self.stats["motor_spikes"]),
            "silent_decisions": int(self.stats["silent_decisions"]),
            "ops": circuit_ops + mem_ops,
            "circuit_ops": circuit_ops,
            "memory_ops": mem_ops,
            "updates": updates,
            "weight_change": w_chg,
            "rewires": rewires,
            "replay_events": int(self.memory.stats["replay"]),
            "fast_rule": self.memory.fast_rule_name,
            "neuron_type": NEURON_TYPES[int(self.g["neuron_type"]) % len(NEURON_TYPES)],
            **lang_extra,
        }

    def detail(self) -> dict[str, Any]:
        """Full-resolution neural state snapshot for dashboard & trace recording."""
        # Concatenate spiking populations into unified view [Sensory(0), WM(1), Motor(2)]
        pops = (self.sensory, self.wm, self.motor)
        offsets = [0, self.n_sensory, self.n_sensory + self.n_wm]
        membranes = np.concatenate([p.v for p in pops])
        spikes = np.concatenate([p.spikes for p in pops])
        rates = np.concatenate([p.rate for p in pops])
        excit = np.concatenate([p.excitatory for p in pops])
        adapt = np.concatenate([p.adapt for p in pops])
        stp_u = np.concatenate([p.stp_u for p in pops])
        stp_x = np.concatenate([p.stp_x for p in pops])
        modules = np.concatenate([np.full(p.n, idx, dtype=np.int8) for idx, p in enumerate(pops)])

        # Sparse edge lists across spiking pops + feedforward Sensory->WM
        pre_l, post_l, w_l = [], [], []
        for idx, (p, off) in enumerate(zip(pops, offsets)):
            r, c = np.nonzero(p.mask)
            if r.size:
                pre_l.append(r.astype(np.int32) + off)
                post_l.append(c.astype(np.int32) + off)
                w_l.append(p.W[r, c])
        r_ff, c_ff = np.nonzero(np.abs(self.W_sens_wm) > 1e-8)
        if r_ff.size:
            pre_l.append(r_ff.astype(np.int32))
            post_l.append(c_ff.astype(np.int32) + offsets[1])
            w_l.append(self.W_sens_wm[r_ff, c_ff])

        pre = np.concatenate(pre_l) if pre_l else np.empty(0, dtype=np.int32)
        post = np.concatenate(post_l) if post_l else np.empty(0, dtype=np.int32)
        weight = np.concatenate(w_l) if w_l else np.empty(0, dtype=float)
        arrivals = spikes[pre] if pre.size else np.empty(0, dtype=bool)

        return {
            "membrane": membranes,
            "spikes": spikes,
            "rates": rates,
            "excitatory": excit,
            "adaptation": adapt,
            "stp_u": stp_u,
            "stp_x": stp_x,
            "module": modules,
            "pre": pre,
            "post": post,
            "weight": weight,
            "arrivals": arrivals,
            "eligibility": self.eligibility.trace_summary().copy(),
            "lag_salience": self.eligibility.lag_salience.copy(),
            "wm_bistable": self.wm_bistable[: self.n_actions].copy(),
            "wm_stim_trace": self.wm_stim_trace.copy(),
            "fast_act": self.memory.last_fast_act.copy(),
            "slow_act": self.memory.last_slow_act.copy(),
            "pred_activity": self.pred_activity.copy(),
            "pred_outcomes": self.last_pred_outcomes.copy(),
            "pred_familiarity": self.last_pred_fam.copy(),
            "value_activity": self.value_activity.copy(),
            "motor_counts": self.last_motor_counts.copy(),
            "motor_drive": self.last_motor_drive.copy(),
            "neuromod": np.array([self.neuromod["DA"], self.neuromod["NE"], self.neuromod["ACh"], self.neuromod["5HT"]], dtype=float),
        }

    def state(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for prefix, mod in (("s_", self.sensory), ("w_", self.wm), ("m_", self.motor), ("mem_", self.memory), ("el_", self.eligibility)):
            for k, v in mod.state().items():
                out[prefix + k] = v
        out.update({
            "W_sens_wm": self.W_sens_wm.copy(),
            "W_ctx_wm": self.W_ctx_wm.copy(),
            "W_sm": self.W_sm.copy(),
            "W_sm_mask": self.W_sm_mask.copy(),
            "elig_sm": self.elig_sm.copy(),
            "pred_proj_in": self.pred_proj_in.copy(),
            "wm_bistable": self.wm_bistable.copy(),
            "wm_stim_trace": self.wm_stim_trace.copy(),
            "wm_vel_trace": np.array(self.wm_vel_trace),
            "steps": np.array(self.steps, dtype=np.int64),
            "stats": np.array(json.dumps(self.stats)),
            "rng": np.array(json.dumps(self.rng.bit_generator.state)),
            "genome": np.array(json.dumps(self.g)),
        })
        if self.language is not None:
            for k, v in self.language.state().items():
                out["lang_" + k] = v
            out["W_lang_wm"] = self.W_lang_wm.copy()
        return out

    def restore(self, data: dict[str, Any], keys_filter: set[str] | None = None) -> None:
        def _sub(prefix: str) -> dict[str, Any]:
            return {
                k[len(prefix):]: v for k, v in data.items()
                if k.startswith(prefix) and (keys_filter is None or k in keys_filter)
            }

        s_d, w_d, m_d, mem_d, el_d = _sub("s_"), _sub("w_"), _sub("m_"), _sub("mem_"), _sub("el_")
        if s_d:
            self.sensory.restore(s_d)
        if w_d:
            self.wm.restore(w_d)
        if m_d:
            self.motor.restore(m_d)
        if mem_d:
            self.memory.restore(mem_d)
        if el_d:
            self.eligibility.restore(el_d)
        if self.language is not None:
            lang_d = _sub("lang_")
            if lang_d:
                self.language.restore(lang_d)
            if "W_lang_wm" in data and (keys_filter is None or "W_lang_wm" in keys_filter):
                self.W_lang_wm = np.asarray(data["W_lang_wm"]).copy()
        for k in ("W_sens_wm", "W_ctx_wm", "W_sm", "W_sm_mask", "elig_sm", "pred_proj_in", "wm_bistable", "wm_stim_trace"):
            if k in data and (keys_filter is None or k in keys_filter):
                setattr(self, k, np.asarray(data[k]).copy())
        if "wm_vel_trace" in data and (keys_filter is None or "wm_vel_trace" in keys_filter):
            self.wm_vel_trace = float(data["wm_vel_trace"])
        if "steps" in data and (keys_filter is None or "steps" in keys_filter):
            self.steps = int(data["steps"])
        if "stats" in data and (keys_filter is None or "stats" in keys_filter):
            self.stats = json.loads(str(data["stats"]))
        if "rng" in data and (keys_filter is None or "rng" in keys_filter):
            self.rng.bit_generator.state = json.loads(str(data["rng"]))
