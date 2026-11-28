"""NeuroGenesis V2 — 9th Brain Region: Spiking Acoustic Language Cortex.

Implements a tokenizer-free, zero-backpropagation biological auditory-language-vocal circuit:
  1. A1 (Primary Auditory Spiking Cortex):
     Tonotopic spiking LIF/AdEx population processing continuous 24-band cochleagram frames
     plus cochlear onset/offset transient channels, with local Oja/Hebbian RF refinement.
  2. STG (Temporal Sequence & Self-Organizing Lexical Cortex):
     Multi-timescale synaptic-trace integration (onset-depressed, early-mid, late-mid,
     offset-sustained) feeding a sparse k-WTA competitive spiking assembly pool with
     intrinsic homeostatic thresholds and Slow Semantic metaplastic consolidation.
     Forms its own internal representations of letters/syllables/words with ZERO labels.
  3. Predictive Sequence Cortex:
     Local error-correcting Hebbian/delta transition synapses predicting both the next
     internal assembly and the next expected acoustic trajectory, generating NE surprise.
  4. Vocal Motor Cortex & DIVA Auditory-Motor Babbling Loop:
     Spiking vocal motor population driving a continuous multi-gesture vocal tract
     (4 articulatory gesture slots x [8 articulatory params + duration/gate]).
     Learns to speak strictly by:
       (a) Self-hearing babbling (DIVA auditory-motor inverse binding from efference copy)
       (b) Intrinsic auditory self-match resonance (DA RPE vs Slow Semantic attractors)
       (c) Optional scalar caregiver social warmth (three-factor R-STDP / exploratory RL)
     ZERO motor target labels, ZERO word IDs, ZERO backpropagation.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from .acoustics import (
    ARTIC_DIM,
    COCHLEA_BANDS,
    articulatory_to_cochleagram,
    synthesize_waveform,
    waveform_to_cochleagram,
)
from .dynamics import SpikingPopulation

AUD_IN_DIM = 3 * COCHLEA_BANDS  # 24 sustained + 24 onset + 24 offset
N_TEMP_POOLS = 4  # onset, early-mid, late-mid, offset temporal windows
# Auditory trajectory feature vector: 4 temporal cochleagram pools (96) + 24 onset-peak + 8 duration/energy/voicing stats = 128
AUD_REPR_DIM = N_TEMP_POOLS * COCHLEA_BANDS + COCHLEA_BANDS + 8

VOCAL_SLOTS = 4
SLOT_DIM = ARTIC_DIM + 2  # [8 artic params, gate_active, duration_norm]
MOTOR_CMD_DIM = VOCAL_SLOTS * SLOT_DIM  # 40 continuous vocal-tract parameters


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v)


def decode_motor_to_articulatory(motor_cmd: np.ndarray) -> np.ndarray:
    """Convert a 40-D continuous vocal-tract motor command into a smooth [T, 8] articulatory trajectory."""
    m = np.clip(np.asarray(motor_cmd, dtype=float).ravel(), 0.0, 1.0)
    if m.size != MOTOR_CMD_DIM:
        m = np.resize(m, MOTOR_CMD_DIM)
    slots = m.reshape(VOCAL_SLOTS, SLOT_DIM)

    frames: list[np.ndarray] = []
    # Slot 0 is active if its gate exceeds vocalization threshold; subsequent slots gate sequentially
    for s in range(VOCAL_SLOTS):
        gate = float(slots[s, ARTIC_DIM])
        if s == 0 and gate < 0.22:
            # Truly quiet / silent turn
            return np.zeros((2, ARTIC_DIM), dtype=float)
        if s > 0 and gate < 0.34:
            continue
        dur = max(2, min(6, int(round(2.0 + 3.5 * float(slots[s, ARTIC_DIM + 1])))))
        vec = slots[s, :ARTIC_DIM].copy()
        # Enforce physical vocal coupling: vocal energy bounded by gate; quiet vocalization has low voicing/frication
        vec[7] = float(np.clip(vec[7] * (0.35 + 0.65 * gate), 0.0, 1.0))
        if vec[7] < 0.14:
            vec[0] *= 0.2
            vec[5] *= 0.2
        for _ in range(dur):
            frames.append(vec.copy())

    if not frames:
        return np.zeros((2, ARTIC_DIM), dtype=float)

    traj = np.stack(frames, axis=0)
    if traj.shape[0] >= 3:
        smooth = traj.copy()
        smooth[1:-1] = 0.22 * traj[:-2] + 0.56 * traj[1:-1] + 0.22 * traj[2:]
        traj[:, 1:7] = smooth[:, 1:7]
    return np.clip(traj, 0.0, 1.0)


class AcousticLanguageCortex:
    """9th brain region of NeuroGenesis V2: spiking auditory, lexical, predictive, and vocal motor cortex.

    Supports three distinct feedback-loop architectures for head-to-head comparison:
      - ``baseline``     : Current V2 DIVA self-hearing + intrinsic self-match only (no correctness loop).
      - ``positive_da``  : Adds a VTA Dopamine Indicator (D1 Go-pathway) that fires a positive
                           reinforcement & self-anchor feedback loop whenever output is correct/improving.
      - ``dual_pos_neg`` : Adds BOTH D1 Go positive dopamine (DA+) AND D2 No-Go Lateral Habenula
                           negative feedback (DA-) with repulsive motor traces & targeted ACh escape
                           bursts to actively push away from bad articulatory basins.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        n_auditory: int = 72,
        n_lexicon: int = 192,
        n_vocal: int = 64,
        k_lex: int = 6,
        neuron_type: str = "adex",
        lex_lr: float = 0.28,
        seq_lr: float = 0.35,
        vocal_diva_lr: float = 0.22,
        vocal_rl_lr: float = 0.38,
        consolidation_rate: float = 0.06,
        body_dim: int = 5,
        feedback_mode: str = "baseline",
        common_spk: dict[str, Any] | None = None,
        disable_language: bool = False,
        disable_plasticity: bool = False,
    ) -> None:
        self.rng = rng
        self.n_auditory = max(24, int(n_auditory))
        self.n_lexicon = max(48, int(n_lexicon))
        self.n_vocal = max(24, int(n_vocal))
        self.k_lex = max(3, min(self.n_lexicon // 6, int(k_lex)))
        self.lex_lr = float(np.clip(lex_lr, 0.02, 0.8))
        self.seq_lr = float(np.clip(seq_lr, 0.02, 0.9))
        self.vocal_diva_lr = float(np.clip(vocal_diva_lr, 0.01, 0.7))
        self.vocal_rl_lr = float(np.clip(vocal_rl_lr, 0.02, 0.9))
        self.consolidation_rate = float(np.clip(consolidation_rate, 0.005, 0.5))
        self.body_dim = max(1, int(body_dim))
        self.feedback_mode = str(feedback_mode) if feedback_mode in ("baseline", "positive_da", "dual_pos_neg") else "baseline"
        self.disabled = bool(disable_language)
        self.disable_plasticity = bool(disable_plasticity)

        child_seeds = self.rng.integers(0, 2**32 - 1, size=5)
        spk_cfg = dict(common_spk or {})
        spk_cfg.setdefault("neuron_type", neuron_type)
        spk_cfg.setdefault("exc_fraction", 0.80)
        spk_cfg.setdefault("threshold", 1.0)
        spk_cfg.setdefault("membrane_decay", 0.65)
        spk_cfg.setdefault("adaptation_inc", 0.12)
        spk_cfg.setdefault("adaptation_decay", 0.75)
        spk_cfg.setdefault("refractory", 0)
        spk_cfg.setdefault("inhibition_strength", 0.35)
        spk_cfg.setdefault("weight_scale", 0.45)
        spk_cfg.setdefault("max_delay", 3)
        spk_cfg.setdefault("stdp_rate", 0.025)
        spk_cfg.setdefault("stdp_window", 5.0)
        spk_cfg.setdefault("structural_rate", 0.01)
        spk_cfg.setdefault("prune_threshold", 0.03)
        spk_cfg["disable_plasticity"] = self.disable_plasticity

        # 1. Primary Auditory Spiking Cortex (A1) — tonotopically initialized receptive fields
        a1_cfg = dict(spk_cfg, refractory=0)
        self.auditory = SpikingPopulation(
            self.n_auditory, np.random.default_rng(child_seeds[0]), density_rec=0.08, **a1_cfg
        )
        self.W_coch_a1 = self._init_tonotopic_weights(np.random.default_rng(child_seeds[1]))
        # Readout projection from A1 spikes back into cochlea-like feature modulation
        self.W_a1_pool = np.random.default_rng(child_seeds[2]).normal(
            0.0, 1.0 / np.sqrt(self.n_auditory), size=(self.n_auditory, COCHLEA_BANDS)
        )

        # 2. STG / Self-Organizing Sparse Lexical Cortex (spiking competitive layer)
        stg_cfg = dict(spk_cfg, refractory=0, inhibition_strength=max(0.45, float(spk_cfg.get("inhibition_strength", 0.45))))
        self.stg = SpikingPopulation(
            self.n_lexicon, np.random.default_rng(child_seeds[3]), density_rec=0.04, **stg_cfg
        )
        # Competitive signed contrast receptive fields (unit-normalized rows; zero pre-labeled phonemes!)
        raw_stg = self.rng.normal(0.0, 1.0, size=(self.n_lexicon, AUD_REPR_DIM))
        self.W_stg_in = raw_stg / np.maximum(1e-9, np.linalg.norm(raw_stg, axis=1, keepdims=True))
        # Running cortical adaptation baseline (subtracts common speech mean -> sharp phonetic contrast!)
        self.aud_mean = np.zeros(AUD_REPR_DIM, dtype=float)
        self.aud_mean_count = 0
        # Intrinsic homeostatic firing thresholds & Slow Semantic consolidation counters
        self.stg_thresh = np.zeros(self.n_lexicon, dtype=float)
        self.stg_usage = np.zeros(self.n_lexicon, dtype=float)
        self.stg_consolidation = np.zeros(self.n_lexicon, dtype=float)
        # Auditory generative prototype per assembly (stores UNCENTERED 4-seg cochleagram + full contrast repr)
        self.W_lex_aud = np.zeros((self.n_lexicon, AUD_REPR_DIM), dtype=float)
        self.W_lex_coch4 = np.zeros((self.n_lexicon, N_TEMP_POOLS * COCHLEA_BANDS), dtype=float)
        # Body/somatic grounding weights (links lexical assemblies to organism's Value drives, e.g. hot/cold/comfort)
        self.W_lex_body = np.zeros((self.n_lexicon, self.body_dim), dtype=float)

        # 3. Predictive Sequence Cortex (local delta transitions with metaplastic consolidation)
        self.W_seq_z = np.zeros((self.n_lexicon, self.n_lexicon), dtype=float)
        self.W_seq_aud = np.zeros((self.n_lexicon, AUD_REPR_DIM), dtype=float)
        self.W_seq_coch4 = np.zeros((self.n_lexicon, N_TEMP_POOLS * COCHLEA_BANDS), dtype=float)
        self.seq_evidence = np.zeros(self.n_lexicon, dtype=float)
        self.W_ctx_z = np.zeros((self.n_lexicon, self.n_lexicon), dtype=float)
        self.W_ctx_aud = np.zeros((self.n_lexicon, AUD_REPR_DIM), dtype=float)

        # 4. Vocal Motor Spiking Cortex & DIVA Auditory-Motor Pathway (Arcuate Fasciculus)
        voc_cfg = dict(spk_cfg, refractory=0)
        self.vocal = SpikingPopulation(
            self.n_vocal, np.random.default_rng(child_seeds[4]), density_rec=0.06, **voc_cfg
        )
        # Fixed sparse motor readout from vocal spiking population to 40-D articulatory muscle space
        self.W_voc_proj_in = self.rng.normal(0.0, 0.55, size=(MOTOR_CMD_DIM, self.n_vocal))
        self.W_voc_proj_out = np.linalg.pinv(self.W_voc_proj_in)
        # Plastic Arcuate Fasciculus: STG auditory assembly -> 40-D vocal motor plan (D1 Go)
        self.W_lex_vocal = np.zeros((self.n_lexicon, MOTOR_CMD_DIM), dtype=float)
        # D2 No-Go repulsive motor trace (used in dual_pos_neg negative feedback loop!)
        self.W_lex_nogo = np.zeros((self.n_lexicon, MOTOR_CMD_DIM), dtype=float)
        self.nogo_strength = np.zeros(self.n_lexicon, dtype=float)
        self.miss_streak = np.zeros(self.n_lexicon, dtype=np.int32)
        self.vocal_motor_conf = np.zeros(self.n_lexicon, dtype=float)
        self.vocal_best_score = np.zeros(self.n_lexicon, dtype=float)
        self.vocal_match_baseline = np.full(self.n_lexicon, 0.15, dtype=float)
        # Live feedback-loop indicator state (readable by dashboard / arena telemetry!)
        self.last_da_positive = 0.0
        self.last_da_negative = 0.0
        self.last_net_valence = 0.0
        # Spontaneous vocalization salience (which heard assemblies bubble up spontaneously during quiet time)
        self.spont_salience = np.zeros(self.n_lexicon, dtype=float)
        self.vocal_practice_count = 0
        self.global_da_baseline = 0.20

        # Online transient state (working memory & last utterance traces)
        self.prev_coch = np.zeros(COCHLEA_BANDS, dtype=float)
        self.last_z = np.zeros(self.n_lexicon, dtype=float)
        self.last_aud_repr = np.zeros(AUD_REPR_DIM, dtype=float)
        self.last_coch4 = np.zeros(N_TEMP_POOLS * COCHLEA_BANDS, dtype=float)
        self.wm_trace_z = np.zeros(self.n_lexicon, dtype=float)
        self.last_pred_z = np.zeros(self.n_lexicon, dtype=float)
        self.last_pred_aud = np.zeros(AUD_REPR_DIM, dtype=float)
        self.last_pred_coch4 = np.zeros(N_TEMP_POOLS * COCHLEA_BANDS, dtype=float)
        self.last_surprise_ne = 0.0
        self.last_familiarity = 0.0
        self.last_vocal_cmd = np.zeros(MOTOR_CMD_DIM, dtype=float)
        self.last_vocal_artic = np.zeros((2, ARTIC_DIM), dtype=float)
        self.last_vocal_coch = np.zeros((2, COCHLEA_BANDS), dtype=float)
        self.has_seq_prev = False

        # Replay buffer of salient heard acoustic representations (hippocampal-cortical offline replay)
        self._replay_cap = 160
        self._replay_aud = np.zeros((self._replay_cap, AUD_REPR_DIM), dtype=float)
        self._replay_coch4 = np.zeros((self._replay_cap, N_TEMP_POOLS * COCHLEA_BANDS), dtype=float)
        self._replay_z = np.zeros((self._replay_cap, self.n_lexicon), dtype=float)
        self._replay_sal = np.zeros(self._replay_cap, dtype=float)
        self._replay_ptr = 0
        self._replay_count = 0

        self.stats: dict[str, Any] = {
            "utterances_heard": 0,
            "frames_processed": 0,
            "vocalizations": 0,
            "diva_updates": 0,
            "rl_updates": 0,
            "da_positive_bursts": 0,
            "da_negative_bursts": 0,
            "nogo_repulsions": 0,
            "seq_updates": 0,
            "replay_steps": 0,
            "ops": 0,
            "weight_change": 0.0,
        }

    def _init_tonotopic_weights(self, rng: np.random.Generator) -> np.ndarray:
        """Biologically tonotopic A1 initialization: sustained, onset, and offset cochlear channels."""
        W = np.zeros((AUD_IN_DIM, self.n_auditory), dtype=float)
        n_sust = self.n_auditory // 2
        n_on = self.n_auditory // 4
        n_off = self.n_auditory - n_sust - n_on
        bands = np.arange(COCHLEA_BANDS, dtype=float)

        # Sustained frequency-tuned cells (0..n_sust)
        centers_s = np.linspace(0.0, COCHLEA_BANDS - 1.0, n_sust)
        for j, c in enumerate(centers_s):
            W[:COCHLEA_BANDS, j] = np.exp(-0.5 * ((bands - c) / 1.8) ** 2)
        # Onset-tuned cells (n_sust..n_sust+n_on) — sensitive to plosives & consonant attacks
        centers_on = np.linspace(0.0, COCHLEA_BANDS - 1.0, n_on)
        for j, c in enumerate(centers_on):
            W[COCHLEA_BANDS : 2 * COCHLEA_BANDS, n_sust + j] = 1.25 * np.exp(-0.5 * ((bands - c) / 2.0) ** 2)
        # Offset-tuned cells
        centers_off = np.linspace(0.0, COCHLEA_BANDS - 1.0, n_off)
        for j, c in enumerate(centers_off):
            W[2 * COCHLEA_BANDS :, n_sust + n_on + j] = 1.10 * np.exp(-0.5 * ((bands - c) / 2.0) ** 2)

        # Add slight sparse broad spectro-temporal mixing
        W += rng.uniform(0.0, 0.08, size=W.shape)
        W /= np.maximum(1e-9, np.linalg.norm(W, axis=0, keepdims=True))
        return W

    def reset_sequence_context(self) -> None:
        """Clear working-memory sequence carry-over at an episode / conversation break (preserves learned weights!)."""
        self.prev_coch.fill(0.0)
        self.last_z.fill(0.0)
        self.wm_trace_z.fill(0.0)
        self.last_pred_z.fill(0.0)
        self.last_pred_aud.fill(0.0)
        self.has_seq_prev = False
        self.auditory.reset_transient()
        self.stg.reset_transient()

    def _extract_auditory_repr(
        self,
        coch_seq: np.ndarray,
        *,
        learn_a1: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Stream raw [T, 24] cochleagram frames through spiking A1 with divisive spectral-contrast
        normalization (cancels speaker spectral tilt/loudness while sharpening formant peaks & onsets).

        Returns:
            aud_contrast: 128-D speaker-invariant signed contrast vector for STG pattern separation.
            coch_4seg: 96-D nonnegative 4-segment cochleagram summary for acoustic prediction/decoding.
            info: spiking diagnostics.
        """
        c = np.atleast_2d(np.asarray(coch_seq, dtype=float))
        frame_e = c.mean(axis=1)
        active_idx = np.flatnonzero(frame_e > 0.035)
        if active_idx.size > 0:
            c = c[active_idx[0] : active_idx[-1] + 1]
        T = c.shape[0]
        if T == 0:
            return (
                np.zeros(AUD_REPR_DIM, dtype=float),
                np.zeros(N_TEMP_POOLS * COCHLEA_BANDS, dtype=float),
                {"a1_spikes": 0.0, "duration": 0.0, "mean_energy": 0.0},
            )

        # Biological A1 spectral-contrast lateral inhibition + tonotopic receptive-field smoothing:
        # Mild adjacent-band pooling ([0.18, 0.64, 0.18]) grants natural vocal-tract scale tolerance
        # across deep bass (0.87x) and bright soprano (1.14x) personas without erasing F1/F2/F3 formants!
        band_pos = np.linspace(-1.0, 1.0, COCHLEA_BANDS)
        utt_mean = c.mean(axis=0)
        slope = float(np.dot(utt_mean - utt_mean.mean(), band_pos) / (np.dot(band_pos, band_pos) + 1e-9))
        c_adapt = np.clip(c - 0.55 * slope * band_pos[None, :], 0.0, 1.5)
        c_smooth = c_adapt.copy()
        c_smooth[:, 1:-1] = 0.18 * c_adapt[:, :-2] + 0.64 * c_adapt[:, 1:-1] + 0.18 * c_adapt[:, 2:]
        c_centered = c_smooth - c_smooth.mean(axis=1, keepdims=True)
        c_rms = np.maximum(0.08, np.sqrt(np.mean(c_centered * c_centered, axis=1, keepdims=True)))
        c_contrast = c_centered / c_rms

        # Reset fast A1 membrane state at utterance onset so onset detectors fire cleanly
        self.auditory.v.fill(0.0)
        self.auditory.adapt.fill(0.0)
        self.auditory.refrac.fill(0)
        prev = np.zeros(COCHLEA_BANDS, dtype=float)

        a1_rates = np.zeros((T, self.n_auditory), dtype=float)
        onset_trace = np.zeros(COCHLEA_BANDS, dtype=float)
        total_spk = 0.0

        for t in range(T):
            frame = c_adapt[t]
            onset = np.maximum(0.0, frame - prev)
            offset = np.maximum(0.0, prev - frame)
            aud_in = np.concatenate([frame, 1.9 * onset, 1.2 * offset])
            curr = 1.65 * (aud_in @ self.W_coch_a1)
            spk = self.auditory.step(curr, modulator=0.0, learn=False)
            total_spk += float(spk.sum())
            a1_rates[t] = 0.65 * spk + 0.35 * np.clip(self.auditory.v / max(0.2, self.auditory.threshold_base), 0.0, 1.0)
            onset_trace = np.maximum(onset_trace * 0.82, onset)

            if learn_a1 and not self.disable_plasticity and (t % 3 == 0):
                active_a1 = np.flatnonzero(spk > 0.5)
                if active_a1.size > 0:
                    w_sub = self.W_coch_a1[:, active_a1]
                    proj = aud_in @ w_sub
                    dw = 0.0020 * (aud_in[:, None] - w_sub * proj[None, :])
                    w_new = np.maximum(0.0, w_sub + dw)
                    w_new /= np.maximum(1e-9, np.linalg.norm(w_new, axis=0, keepdims=True))
                    self.W_coch_a1[:, active_a1] = w_new
                    self.stats["weight_change"] += float(np.sum(np.abs(dw)))
            prev = frame

        self.prev_coch = prev.copy()
        self.stats["frames_processed"] += int(T)
        self.stats["ops"] += int(T * (AUD_IN_DIM * self.n_auditory + self.auditory.synapse_count()))

        # Nonnegative 4-segment cochleagram summary (for acoustic generative replay & interpreter decoding)
        edges = np.linspace(0, T, N_TEMP_POOLS + 1)
        raw_pools = []
        contrast_pools = []
        a1_proj = (a1_rates @ self.W_a1_pool)  # [T, 24]
        a1_proj = a1_proj - a1_proj.mean(axis=1, keepdims=True)
        a1_proj /= np.maximum(0.25, np.linalg.norm(a1_proj, axis=1, keepdims=True))
        blended_c = 0.85 * c_contrast + 0.15 * a1_proj

        for p_i in range(N_TEMP_POOLS):
            lo = int(np.floor(edges[p_i]))
            hi = max(lo + 1, int(np.ceil(edges[p_i + 1])))
            raw_pools.append(c[lo : min(T, hi)].mean(axis=0))
            contrast_pools.append(blended_c[lo : min(T, hi)].mean(axis=0))

        coch_4seg = np.concatenate(raw_pools)  # [96] nonnegative

        # Signed onset contrast (sharp consonant onset vs rest of utterance!)
        onset_c = onset_trace - onset_trace.mean()
        onset_c /= max(0.08, float(np.linalg.norm(onset_c)))

        # Relative spectro-temporal landmark ratios (speaker-invariant: high/low contrast, onset/offset delta, duration)
        mean_spec = c.mean(axis=0)
        tot_e = max(1e-5, float(mean_spec.sum()))
        low_r = float(mean_spec[:7].sum()) / tot_e
        mid_r = float(mean_spec[7:16].sum()) / tot_e
        high_r = float(mean_spec[16:].sum()) / tot_e
        first_hi = float(c[0, 14:].mean() - c[0, :8].mean())
        last_hi = float(c[-1, 14:].mean() - c[-1, :8].mean())
        first_lo = float(c[0, :6].mean() - c[0, 10:18].mean())
        onset_burst = float(onset_trace.max() - onset_trace.mean())
        dur_feat = float(np.tanh((T - 7.0) / 6.0))
        meta = np.array(
            [dur_feat, low_r - 0.33, mid_r - 0.37, high_r - 0.30, onset_burst, first_hi, last_hi, first_lo],
            dtype=float,
        )

        # Weight onset & early-mid temporal windows strongly to separate rhyming letters (B/D/P/T/C/G/Z/V)
        repr_raw = np.concatenate([
            1.45 * contrast_pools[0],
            1.20 * contrast_pools[1],
            1.00 * contrast_pools[2],
            1.10 * contrast_pools[3],
            1.35 * onset_c,
            1.40 * meta,
        ])
        if learn_a1 and not self.disable_plasticity and self.aud_mean_count < 600:
            # Critical-period background adaptation: stabilizes once early acoustic baseline is learned
            # so new domains (e.g. words after alphabets) do not drift the sensory coordinate frame!
            self.aud_mean_count += 1
            alpha_m = max(0.002, 1.0 / min(300, self.aud_mean_count))
            self.aud_mean = (1.0 - alpha_m) * self.aud_mean + alpha_m * repr_raw
        repr_centered = repr_raw - (0.75 * self.aud_mean if self.aud_mean_count >= 5 else 0.0)
        repr_norm = _normalize(repr_centered)
        return repr_norm, coch_4seg, {
            "a1_spikes": total_spk,
            "duration": float(T),
            "mean_energy": float(c.mean()),
        }

    def _activate_stg(self, aud_repr: np.ndarray, *, recruit_novel: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
        """Map contrast-normalized auditory trajectory onto a sparse k-WTA spiking STG assembly.

        Uses Dentate-Gyrus / STG novelty recruitment: sounds whose cosine similarity to existing
        consolidated assemblies is below 0.90 recruit fresh sparse assemblies (preventing rhyming
        sounds like S vs X or B vs D from collapsing onto the same neurons), while repeated sounds
        lock reliably onto their consolidated assembly.
        """
        if float(np.dot(aud_repr, aud_repr)) < 1e-8:
            return np.zeros(self.n_lexicon, dtype=float), np.empty(0, dtype=np.int32), 0.0

        raw_sim = self.W_stg_in @ aud_repr
        cons_mask = self.stg_consolidation > 0.12
        if np.any(cons_mask):
            best_cons_sim = float(np.max(raw_sim[cons_mask]))
            familiarity = float(np.clip((best_cons_sim - 0.50) / 0.44, 0.0, 1.0))
        else:
            best_cons_sim = 0.0
            familiarity = 0.0

        # High-resolution novelty recruitment: if no consolidated unit matches >= 0.87, push
        # drive away from already-occupied consolidated units so novel phonemes/words claim fresh cells!
        if recruit_novel and best_cons_sim < 0.87:
            nov = float(np.clip((0.88 - best_cons_sim) / 0.30, 0.0, 1.0))
            occupied_pen = np.where(cons_mask, 0.46 + 0.22 * np.minimum(3.0, self.stg_consolidation), 0.0)
            drive = raw_sim - nov * (occupied_pen + 0.35 * np.maximum(0.0, self.stg_thresh))
        elif np.count_nonzero(cons_mask) >= self.k_lex:
            # Recall mode: silent/unpotentiated synapses cannot out-compete consolidated Slow Semantic assemblies!
            drive = np.where(cons_mask, raw_sim - 0.01 * self.stg_thresh, -2.0)
        else:
            drive = raw_sim - 0.015 * self.stg_thresh

        # Step STG spiking population for genuine spiking lateral competition
        self.stg.v.fill(0.0)
        self.stg.refrac.fill(0)
        d_z = (drive - float(drive.mean())) / (float(drive.std()) + 1e-5)
        stg_curr = np.maximum(0.0, 0.75 + 0.65 * d_z) * self.stg.threshold_base
        spk = self.stg.step(stg_curr, modulator=0.0, learn=False)

        score = drive + 0.02 * spk
        idx = np.argpartition(score, -self.k_lex)[-self.k_lex :]
        s_top = score[idx]
        # Sharp sparse k-WTA competition minimizes cross-letter/cross-word synaptic interference
        vals = np.exp(np.clip(11.0 * (s_top - float(s_top.max())), -18.0, 0.0))
        vals /= max(1e-9, float(np.linalg.norm(vals)))

        z = np.zeros(self.n_lexicon, dtype=float)
        z[idx] = vals
        self.stats["ops"] += int(self.n_lexicon * AUD_REPR_DIM // 4)
        return z, idx.astype(np.int32), familiarity

    def _learn_stg_and_sequence(
        self,
        aud_repr: np.ndarray,
        coch_4seg: np.ndarray,
        z: np.ndarray,
        idx: np.ndarray,
        familiarity: float,
        *,
        learn_sequence: bool = True,
        salience: float = 1.0,
        body_state: np.ndarray | None = None,
    ) -> float:
        """Apply purely local STG prototype plasticity, Slow Semantic consolidation, and sequence prediction error."""
        if self.disable_plasticity or idx.size == 0:
            return 0.0

        # 1. Local predictive sequence error (compare current utterance against what prev_z anticipated!)
        ne_surprise = 0.0
        if self.has_seq_prev:
            pred_z = self.last_pred_z
            pred_aud = self.last_pred_aud
            pred_coch4 = self.last_pred_coch4
            err_z = z - pred_z
            err_aud = aud_repr - pred_aud
            err_coch4 = coch_4seg - pred_coch4
            ne_surprise = float(np.clip(np.linalg.norm(err_aud), 0.0, 2.0))

            if learn_sequence:
                prev_idx = np.flatnonzero(self.last_z > 1e-6)
                if prev_idx.size > 0:
                    p_act = self.last_z[prev_idx]
                    # Metaplastic sequence consolidation: smooths out single-speaker noise over long horizons
                    # while keeping new transitions fast-learning!
                    eta_vec = (self.seq_lr / (1.0 + 0.035 * self.seq_evidence[prev_idx])) * p_act
                    dz = eta_vec[:, None] * err_z[None, :]
                    da = eta_vec[:, None] * err_aud[None, :]
                    dc = eta_vec[:, None] * err_coch4[None, :]
                    self.W_seq_z[prev_idx] = np.clip(self.W_seq_z[prev_idx] + dz, -3.0, 3.0)
                    self.W_seq_aud[prev_idx] = np.clip(self.W_seq_aud[prev_idx] + da, -3.0, 3.0)
                    self.W_seq_coch4[prev_idx] = np.clip(self.W_seq_coch4[prev_idx] + dc, 0.0, 3.0)
                    self.seq_evidence[prev_idx] = np.minimum(120.0, self.seq_evidence[prev_idx] + p_act)
                    self.stats["seq_updates"] += 1
                    self.stats["weight_change"] += float(np.sum(np.abs(dz)) + np.sum(np.abs(da)))
                    self.stats["ops"] += int(prev_idx.size * (self.n_lexicon + AUD_REPR_DIM))

                ctx_idx = np.flatnonzero(self.wm_trace_z > 0.05)
                if ctx_idx.size > 0:
                    c_act = _normalize(self.wm_trace_z[ctx_idx])
                    eta_c = 0.20 * self.seq_lr / (1.0 + 0.03 * float(np.mean(self.seq_evidence[ctx_idx])))
                    self.W_ctx_z[ctx_idx] = np.clip(self.W_ctx_z[ctx_idx] + eta_c * np.outer(c_act, err_z), -2.0, 2.0)
                    self.W_ctx_aud[ctx_idx] = np.clip(self.W_ctx_aud[ctx_idx] + eta_c * np.outer(c_act, err_aud), -2.0, 2.0)

        # 2. Local unsupervised competitive Hebbian/Oja plasticity on signed STG prototypes with metaplasticity
        # Stronger metaplastic consolidation protects early alphabet assemblies across 20,000+ baby-talk turns!
        acts = z[idx]
        cons = self.stg_consolidation[idx]
        eff_lr = (self.lex_lr * float(np.clip(salience, 0.4, 2.0))) / (1.0 + 0.55 * (cons ** 1.25))
        w_cur = self.W_stg_in[idx]
        dw = (eff_lr * acts)[:, None] * (aud_repr[None, :] - w_cur)
        w_new = w_cur + dw
        w_new /= np.maximum(1e-9, np.linalg.norm(w_new, axis=1, keepdims=True))
        self.W_stg_in[idx] = w_new

        # Update auditory generative prototypes (contrast + raw 4-segment cochleagram)
        pred_self_aud = acts @ self.W_lex_aud[idx]
        self.W_lex_aud[idx] += (0.45 * acts)[:, None] * (aud_repr[None, :] - pred_self_aud[None, :])
        pred_self_c4 = acts @ self.W_lex_coch4[idx]
        self.W_lex_coch4[idx] = np.maximum(0.0, self.W_lex_coch4[idx] + (0.45 * acts)[:, None] * (coch_4seg[None, :] - pred_self_c4[None, :]))

        if body_state is not None:
            b = np.asarray(body_state, dtype=float).ravel()[: self.body_dim]
            if b.size < self.body_dim:
                b = np.pad(b, (0, self.body_dim - b.size))
            b_pred = acts @ self.W_lex_body[idx]
            self.W_lex_body[idx] += (0.15 * acts)[:, None] * (b[None, :] - b_pred[None, :])

        self.stg_usage *= 0.995
        self.stg_usage[idx] += acts
        self.stg_thresh = np.clip(0.994 * self.stg_thresh + 0.045 * (z - (1.0 / self.n_lexicon)), -0.35, 1.25)
        self.stg_consolidation[idx] = np.minimum(40.0, self.stg_consolidation[idx] + self.consolidation_rate * acts * salience)
        if salience > 0.5:
            self.spont_salience *= 0.996
            self.spont_salience[idx] = np.minimum(10.0, self.spont_salience[idx] + 0.22 * acts * salience)

        # Store in episodic/hippocampal auditory replay buffer
        slot = self._replay_ptr % self._replay_cap
        self._replay_aud[slot] = aud_repr
        self._replay_coch4[slot] = coch_4seg
        self._replay_z[slot] = z
        self._replay_sal[slot] = float(salience) * (0.5 + 0.5 * ne_surprise)
        self._replay_ptr += 1
        self._replay_count = min(self._replay_cap, self._replay_count + 1)

        self.stats["weight_change"] += float(np.sum(np.abs(dw)))
        return ne_surprise

    def _compute_next_prediction(self, z: np.ndarray, *, use_wm_ctx: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict next internal assembly, next contrast auditory vector, and next 4-seg cochleagram."""
        idx = np.flatnonzero(z > 1e-6)
        if idx.size == 0:
            return (
                np.zeros(self.n_lexicon, dtype=float),
                np.zeros(AUD_REPR_DIM, dtype=float),
                np.zeros(N_TEMP_POOLS * COCHLEA_BANDS, dtype=float),
            )
        act = z[idx]
        pred_z = act @ self.W_seq_z[idx]
        pred_aud = act @ self.W_seq_aud[idx]
        pred_coch4 = act @ self.W_seq_coch4[idx]
        if use_wm_ctx:
            c_idx = np.flatnonzero(self.wm_trace_z > 0.05)
            if c_idx.size > 0:
                c_act = _normalize(self.wm_trace_z[c_idx])
                pred_z = 0.80 * pred_z + 0.20 * (c_act @ self.W_ctx_z[c_idx])
                pred_aud = 0.80 * pred_aud + 0.20 * (c_act @ self.W_ctx_aud[c_idx])
        top_z = np.maximum(0.0, pred_z)
        if float(top_z.sum()) > 1e-6:
            k_idx = np.argpartition(top_z, -self.k_lex)[-self.k_lex :]
            kz = top_z[k_idx]
            kn = float(np.linalg.norm(kz))
            if kn > 1e-6:
                proto_aud = (kz / kn) @ self.W_lex_aud[k_idx]
                proto_c4 = (kz / kn) @ self.W_lex_coch4[k_idx]
                pred_aud = 0.65 * pred_aud + 0.35 * proto_aud
                pred_coch4 = 0.65 * np.maximum(0.0, pred_coch4) + 0.35 * np.maximum(0.0, proto_c4)
        return pred_z, pred_aud, np.maximum(0.0, pred_coch4)

    def hear_cochleagram(
        self,
        coch_seq: np.ndarray,
        *,
        learn: bool = True,
        learn_sequence: bool = True,
        salience: float = 1.0,
        body_state: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Process a raw [T, 24] acoustic utterance through A1 -> STG -> Predictive Sequence Cortex."""
        if self.disabled:
            return {
                "aud_repr": np.zeros(AUD_REPR_DIM),
                "z": np.zeros(self.n_lexicon),
                "top_neurons": [],
                "familiarity": 0.0,
                "surprise_ne": 0.0,
                "pred_next_aud": np.zeros(AUD_REPR_DIM),
                "pred_next_coch_summary": np.zeros(N_TEMP_POOLS * COCHLEA_BANDS),
                "a1_spikes": 0.0,
            }

        aud_repr, coch_4seg, a1_info = self._extract_auditory_repr(coch_seq, learn_a1=learn)
        z, idx, familiarity = self._activate_stg(aud_repr, recruit_novel=learn)

        if learn:
            ne = self._learn_stg_and_sequence(
                aud_repr, coch_4seg, z, idx, familiarity,
                learn_sequence=learn_sequence,
                salience=salience,
                body_state=body_state,
            )
            if familiarity < 0.45:
                z, idx, familiarity = self._activate_stg(aud_repr, recruit_novel=False)
        else:
            ne = float(np.clip(np.linalg.norm(aud_repr - self.last_pred_aud), 0.0, 2.0)) if self.has_seq_prev else 0.0

        pred_z, pred_aud, pred_coch4 = self._compute_next_prediction(z, use_wm_ctx=False)
        self.wm_trace_z = 0.55 * self.wm_trace_z + 0.45 * z
        self.last_z = z.copy()
        self.last_aud_repr = aud_repr.copy()
        self.last_coch4 = coch_4seg.copy()
        self.last_pred_z = pred_z.copy()
        self.last_pred_aud = pred_aud.copy()
        self.last_pred_coch4 = pred_coch4.copy()
        self.last_surprise_ne = ne
        self.last_familiarity = familiarity
        self.has_seq_prev = True
        self.stats["utterances_heard"] += 1

        return {
            "aud_repr": aud_repr,
            "coch_4seg": coch_4seg,
            "z": z,
            "top_neurons": idx[np.argsort(-z[idx])].tolist() if idx.size else [],
            "familiarity": familiarity,
            "surprise_ne": ne,
            "pred_next_z": pred_z,
            "pred_next_aud": pred_aud,
            "pred_next_coch_summary": pred_coch4,
            "a1_spikes": a1_info["a1_spikes"],
            "duration": a1_info["duration"],
        }

    def predict_next_from_cochleagram(self, coch_seq: np.ndarray, *, rollout_steps: int = 1) -> list[dict[str, Any]]:
        """Read-only probe: hear ONE raw acoustic utterance and anticipate the next 1..K sounds."""
        if self.disabled:
            return []
        aud_repr, _, _ = self._extract_auditory_repr(coch_seq, learn_a1=False)
        z, idx, fam = self._activate_stg(aud_repr, recruit_novel=False)
        steps_out: list[dict[str, Any]] = []
        cur_z = z
        for step_i in range(max(1, int(rollout_steps))):
            pred_z, pred_aud, pred_coch4 = self._compute_next_prediction(cur_z, use_wm_ctx=False)
            steps_out.append({
                "step": step_i + 1,
                "input_familiarity": fam if step_i == 0 else float(np.linalg.norm(cur_z)),
                "pred_next_z": pred_z,
                "pred_next_aud": pred_aud,
                "pred_next_coch_summary": pred_coch4,
                "confidence": float(np.clip(np.linalg.norm(pred_aud), 0.0, 1.0)),
            })
            pos = np.maximum(0.0, pred_z)
            if float(pos.sum()) <= 1e-6:
                cur_z = np.zeros_like(cur_z)
            else:
                k_idx = np.argpartition(pos, -self.k_lex)[-self.k_lex :]
                kv = pos[k_idx]
                kv /= max(1e-9, float(np.linalg.norm(kv)))
                cur_z = np.zeros_like(cur_z)
                cur_z[k_idx] = kv
        return steps_out

    def _sample_single_gesture(self, is_consonant: bool) -> np.ndarray:
        """Sample one anatomically coherent vocal-tract gesture (vowel opening OR consonant constriction).

        Mirrors real infant vocal-tract synergies: open vowels vibrate smoothly with low frication;
        consonants close/narrow the tract (nasal bilabial/alveolar, voiced/unvoiced stop, or fricative).
        """
        g = np.zeros(SLOT_DIM, dtype=float)
        if is_consonant:
            ctype = float(self.rng.random())
            if ctype < 0.30:
                # Nasal closure (m / n family — very common in early infant babbling!)
                voicing = float(self.rng.uniform(0.82, 0.94))
                f1 = float(self.rng.uniform(0.04, 0.16))
                f2 = float(self.rng.uniform(0.10, 0.60))
                f3 = float(self.rng.uniform(0.25, 0.55))
                fric = float(self.rng.uniform(0.0, 0.05))
                nasal = float(self.rng.uniform(0.80, 0.97))
                energy = float(self.rng.uniform(0.68, 0.82))
                dur = float(self.rng.uniform(0.15, 0.45))
            elif ctype < 0.65:
                # Voiced or unvoiced stop / glide (b, d, g, p, t, k, w, y, l, r)
                voiced = self.rng.random() < 0.65
                voicing = float(self.rng.uniform(0.68, 0.92)) if voiced else float(self.rng.uniform(0.02, 0.10))
                f1 = float(self.rng.uniform(0.04, 0.25))
                f2 = float(self.rng.uniform(0.04, 0.90))
                f3 = float(self.rng.uniform(0.05, 0.85))
                fric = float(self.rng.uniform(0.02, 0.18)) if voiced else float(self.rng.uniform(0.28, 0.55))
                nasal = float(self.rng.uniform(0.0, 0.08))
                energy = float(self.rng.uniform(0.60, 0.82))
                dur = float(self.rng.uniform(0.05, 0.35))
            else:
                # Aspirate / fricative (h, s, sh, f, z)
                voiced = self.rng.random() < 0.25
                voicing = float(self.rng.uniform(0.60, 0.75)) if voiced else float(self.rng.uniform(0.02, 0.10))
                f1 = float(self.rng.uniform(0.15, 0.65))
                f2 = float(self.rng.uniform(0.25, 0.85))
                f3 = float(self.rng.uniform(0.30, 0.98))
                fric = float(self.rng.uniform(0.45, 0.96))
                nasal = 0.0
                energy = float(self.rng.uniform(0.48, 0.78))
                dur = float(self.rng.uniform(0.10, 0.45))
            f0 = float(self.rng.uniform(0.42, 0.62))
            g[:ARTIC_DIM] = [voicing, f0, f1, f2, f3, fric, nasal, energy]
        else:
            # Open vocalic tract (pure voiced formant resonance — NO spurious frication!)
            voicing = float(self.rng.uniform(0.92, 0.99))
            f0 = float(self.rng.uniform(0.44, 0.64))
            f1 = float(self.rng.uniform(0.06, 0.92))
            f2 = float(self.rng.uniform(0.08, 0.92))
            f3 = float(self.rng.uniform(0.10, 0.82))
            fric = float(self.rng.uniform(0.0, 0.04))
            nasal = float(self.rng.uniform(0.0, 0.05))
            energy = float(self.rng.uniform(0.82, 0.96))
            dur = float(self.rng.uniform(0.28, 0.78))
            g[:ARTIC_DIM] = [voicing, f0, f1, f2, f3, fric, nasal, energy]
        g[ARTIC_DIM] = float(self.rng.uniform(0.72, 0.96))
        g[ARTIC_DIM + 1] = dur
        return g

    def _sample_infant_babble_prior(self, maturity: float) -> np.ndarray:
        """Biologically realistic spontaneous infant vocal-tract exploratory motor prior."""
        cmd = np.zeros((VOCAL_SLOTS, SLOT_DIM), dtype=float)
        max_slots = 1 if maturity < 0.04 else (2 if maturity < 0.14 else (3 if maturity < 0.28 else 4))
        n_active = int(self.rng.integers(1, max_slots + 1))

        if n_active == 4 and maturity > 0.25 and self.rng.random() < 0.30:
            c_g = self._sample_single_gesture(is_consonant=True)
            v_g = self._sample_single_gesture(is_consonant=False)
            cmd[0] = c_g
            cmd[1] = v_g
            cmd[2] = np.clip(c_g + self.rng.normal(0.0, 0.03, SLOT_DIM), 0.0, 1.0)
            cmd[3] = np.clip(v_g + self.rng.normal(0.0, 0.05, SLOT_DIM), 0.0, 1.0)
            cmd[2, ARTIC_DIM] = float(self.rng.uniform(0.72, 0.95))
            cmd[3, ARTIC_DIM] = float(self.rng.uniform(0.72, 0.95))
            return cmd.ravel()

        for s in range(VOCAL_SLOTS):
            if s < n_active:
                is_cons = (maturity > 0.06) and ((s % 2 == 0 and self.rng.random() < 0.78) or (s == n_active - 1 and n_active >= 3 and self.rng.random() < 0.45))
                cmd[s] = self._sample_single_gesture(is_consonant=is_cons)
            else:
                cmd[s, ARTIC_DIM] = float(self.rng.uniform(0.0, 0.15))
                cmd[s, ARTIC_DIM + 1] = 0.1
        return cmd.ravel()

    def _pick_vocal_goal(self, *, prompt_recent: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Select an internal auditory attractor to drive vocalization (recent WM echo OR Slow Memory replay)."""
        # Option 1: Recently heard sound still reverberating in auditory WM (echoic imitation!)
        if prompt_recent and float(np.linalg.norm(self.last_z)) > 0.1 and float(self.last_familiarity) > 0.08:
            idx = np.flatnonzero(self.last_z > 1e-6)
            if idx.size > 0:
                goal_aud = self.last_aud_repr.copy()
                conf = float(np.mean(self.vocal_motor_conf[idx]))
                return self.last_z.copy(), idx.astype(np.int32), goal_aud, conf

        # Option 2: Spontaneous recall of a high-salience Slow Semantic auditory memory
        sal = np.maximum(0.0, self.spont_salience) * np.minimum(1.0, self.stg_consolidation / 0.6)
        if float(sal.sum()) > 0.15 and self._replay_count > 0:
            r_sal = np.maximum(0.0, self._replay_sal[: self._replay_count])
            if float(r_sal.sum()) > 1e-6:
                probs = r_sal / float(r_sal.sum())
                pick = int(self.rng.choice(self._replay_count, p=probs))
                goal_z = self._replay_z[pick].copy()
                goal_aud = self._replay_aud[pick].copy()
                idx = np.flatnonzero(goal_z > 1e-6)
                if idx.size > 0:
                    conf = float(np.mean(self.vocal_motor_conf[idx]))
                    return goal_z, idx.astype(np.int32), goal_aud, conf

        return np.zeros(self.n_lexicon, dtype=float), np.empty(0, dtype=np.int32), np.zeros(AUD_REPR_DIM, dtype=float), 0.0

    def _perturb_vocal_cmd(self, base_cmd: np.ndarray, maturity: float, noise_amp: float, best_sc: float = 0.0) -> np.ndarray:
        """Anatomically coherent multi-scale articulatory exploration (songbird LMAN -> RA).

        Early (low best_sc): bold gesture swaps, syllable-count changes, reduplicative babble.
        Late (high best_sc): shifts strongly toward fine single-parameter formant/place/duration
        polishing while preserving nasal, vowel, and stop physical synergies!
        """
        cmd = base_cmd.reshape(VOCAL_SLOTS, SLOT_DIM).copy()
        # Anneal bold macro-swaps down smoothly as the word gets closer to acoustic mastery
        fine_bias = float(np.clip((best_sc - 0.55) / 0.45, 0.0, 1.0))
        p_swap = 0.26 * (1.0 - 0.65 * fine_bias)
        p_redup = p_swap + 0.11 * (1.0 - 0.70 * fine_bias)
        p_len = p_redup + 0.13 * (1.0 - 0.55 * fine_bias)
        p_single_param = p_len + 0.28 + 0.35 * fine_bias

        mode = float(self.rng.random())
        if mode < p_swap:
            s = int(self.rng.integers(VOCAL_SLOTS))
            is_c = (s % 2 == 0 and self.rng.random() < 0.70) or (s > 1 and self.rng.random() < 0.45)
            cmd[s] = self._sample_single_gesture(is_consonant=is_c)
        elif mode < p_redup:
            cmd[2] = np.clip(cmd[0] + self.rng.normal(0.0, 0.03, SLOT_DIM), 0.0, 1.0)
            cmd[3] = np.clip(cmd[1] + self.rng.normal(0.0, 0.04, SLOT_DIM), 0.0, 1.0)
            cmd[2, ARTIC_DIM] = float(self.rng.uniform(0.75, 0.95))
            cmd[3, ARTIC_DIM] = float(self.rng.uniform(0.75, 0.95))
        elif mode < p_len:
            s = int(self.rng.integers(1, VOCAL_SLOTS))
            if cmd[s, ARTIC_DIM] < 0.34:
                cmd[s] = self._sample_single_gesture(is_consonant=(s % 2 == 0))
            else:
                cmd[s, ARTIC_DIM] = 0.08
        elif mode < p_single_param:
            # Fine 1-to-2 parameter articulatory polishing on 1 active slot (crucial for long-horizon convergence!)
            active_slots = [s for s in range(VOCAL_SLOTS) if (s == 0 or cmd[s, ARTIC_DIM] >= 0.34)]
            s = int(active_slots[int(self.rng.integers(len(active_slots)))])
            is_vowel = (cmd[s, 0] > 0.80 and cmd[s, 5] < 0.15 and cmd[s, 6] < 0.25)
            is_nasal = (cmd[s, 6] > 0.50)
            step = noise_amp * (0.55 if fine_bias > 0.4 else 0.85)
            if is_vowel:
                dim = int(self.rng.choice([2, 3, 4, 1, ARTIC_DIM + 1]))
                cmd[s, dim] += float(self.rng.normal(0.0, step))
                cmd[s, 5] = float(np.clip(cmd[s, 5], 0.0, 0.04))
                cmd[s, 6] = float(np.clip(cmd[s, 6], 0.0, 0.05))
            elif is_nasal:
                dim = int(self.rng.choice([2, 3, 4, 6, 7, ARTIC_DIM + 1]))
                cmd[s, dim] += float(self.rng.normal(0.0, step))
                cmd[s, 5] = float(np.clip(cmd[s, 5], 0.0, 0.05))
                cmd[s, 0] = float(np.clip(cmd[s, 0], 0.80, 0.96))
            else:
                dims = self.rng.choice([0, 2, 3, 4, 5, 6, 7, ARTIC_DIM + 1], size=2, replace=False)
                for dim in dims:
                    cmd[s, int(dim)] += float(self.rng.normal(0.0, step))
        else:
            # Coordinated multi-feature shift on 1 active slot
            active_slots = [s for s in range(VOCAL_SLOTS) if (s == 0 or cmd[s, ARTIC_DIM] >= 0.34)]
            s = int(active_slots[int(self.rng.integers(len(active_slots)))])
            is_vowel = (cmd[s, 0] > 0.80 and cmd[s, 5] < 0.15 and cmd[s, 6] < 0.25)
            if is_vowel:
                for dim in (1, 2, 3, 4, ARTIC_DIM + 1):
                    if self.rng.random() < 0.65:
                        cmd[s, dim] += float(self.rng.normal(0.0, noise_amp))
                cmd[s, 5] = float(np.clip(cmd[s, 5], 0.0, 0.04))
                cmd[s, 6] = float(np.clip(cmd[s, 6], 0.0, 0.05))
            else:
                dims = self.rng.choice([0, 2, 3, 4, 5, 6, 7, ARTIC_DIM + 1], size=3, replace=False)
                for dim in dims:
                    cmd[s, int(dim)] += float(self.rng.normal(0.0, noise_amp))
        return np.clip(cmd.ravel(), 0.0, 1.0)

    def vocalize_and_learn(
        self,
        *,
        prompt_recent: bool = True,
        external_warmth: float | None = None,
        external_warmth_fn: Any = None,
        learn: bool = True,
        explore_boost: float = 1.0,
        use_fft_self_cochlea: bool = False,
    ) -> dict[str, Any]:
        """Generate a vocalization through the spiking Vocal Motor Cortex, hear self through cochlea,
        and apply purely local DIVA auditory-motor binding + three-factor DA reinforcement!"""
        if self.disabled:
            return {
                "artic": np.zeros((2, ARTIC_DIM)),
                "coch": np.zeros((2, COCHLEA_BANDS)),
                "motor_cmd": np.zeros(MOTOR_CMD_DIM),
                "self_match": 0.0,
                "warmth_da": 0.0,
                "total_da": 0.0,
                "silent": True,
            }

        maturity = float(np.clip(self.vocal_practice_count / 700.0, 0.0, 1.0))
        goal_z, goal_idx, goal_aud, goal_conf = self._pick_vocal_goal(prompt_recent=prompt_recent)

        has_goal = goal_idx.size > 0
        # Anchor motor plan cleanly to the top specialist neuron(s) of the active STG assembly!
        if has_goal:
            lead = int(goal_idx[int(np.argmax(goal_z[goal_idx]))])
            g_w = goal_z[goal_idx]
            g_w_norm = g_w / max(1e-9, float(g_w.sum()))
            # In read-only recall, if lead neuron is uncalibrated (e.g. extreme unseen speaker variant),
            # fall back to the strongest calibrated neuron in the same co-active assembly!
            cal_mask = self.vocal_motor_conf[goal_idx] > 0.12
            if not learn and self.vocal_motor_conf[lead] < 0.12 and np.any(cal_mask):
                cal_ids = goal_idx[cal_mask]
                lead = int(cal_ids[int(np.argmax(goal_z[cal_ids] * self.vocal_best_score[cal_ids]))])
            # Keep mastered specialist motor plans crisp (minimal cross-word smearing!)
            base_cmd = 0.96 * self.W_lex_vocal[lead] + 0.04 * (g_w_norm @ self.W_lex_vocal[goal_idx])
            best_sc = float(self.vocal_best_score[lead])
            proto_aud = _normalize(g_w_norm @ self.W_lex_aud[goal_idx])
            if float(np.linalg.norm(proto_aud)) > 0.5:
                target_aud = _normalize(0.80 * proto_aud + 0.20 * _normalize(goal_aud))
            else:
                target_aud = _normalize(goal_aud)
            lead_conf = float(self.vocal_motor_conf[lead])
        else:
            lead = -1
            base_cmd = np.zeros(MOTOR_CMD_DIM, dtype=float)
            best_sc = 0.0
            target_aud = np.zeros(AUD_REPR_DIM, dtype=float)
            lead_conf = 0.0

        prior_cmd = self._sample_infant_babble_prior(maturity)
        if has_goal and lead_conf > 0.08:
            # Dual-feedback D2 No-Go escape boost: consecutive misses widen exploration to break out of bad basins!
            neg_escape = 1.0
            if self.feedback_mode == "dual_pos_neg" and lead >= 0:
                neg_escape = 1.0 + min(0.95, 0.14 * float(self.miss_streak[lead]) + 0.55 * float(self.nogo_strength[lead]))
            noise_amp = float(np.clip((1.05 - min(0.98, best_sc * 0.90)) * 0.32 * explore_boost * neg_escape, 0.035, 0.38 if self.feedback_mode == "dual_pos_neg" else 0.30))
            if not learn:
                raw_cmd = np.clip(base_cmd + self.rng.normal(0.0, 0.010, MOTOR_CMD_DIM), 0.0, 1.0)
            elif self.feedback_mode == "dual_pos_neg" and lead >= 0 and self.miss_streak[lead] >= 5 and self.rng.random() < 0.32:
                # Negative-feedback basin escape: reset 1-2 failing gesture slots cleanly!
                raw_cmd = self._perturb_vocal_cmd(base_cmd, maturity, noise_amp, best_sc=0.20)
            elif self.rng.random() < max(0.015, 0.26 * (1.0 - lead_conf)):
                raw_cmd = prior_cmd
            else:
                raw_cmd = self._perturb_vocal_cmd(base_cmd, maturity, noise_amp, best_sc=best_sc)

            # D2 No-Go active repulsion (only in dual_pos_neg mode when a penalized trace is active!)
            if learn and self.feedback_mode == "dual_pos_neg" and lead >= 0 and float(self.nogo_strength[lead]) > 0.08:
                nogo = self.W_lex_nogo[lead]
                diff = raw_cmd - nogo
                dist = float(np.linalg.norm(diff))
                if dist < 1.15:
                    # Push motor proposal away from the recently punished articulatory trajectory
                    push_dir = diff / max(0.15, dist)
                    repel_mag = float(np.clip(0.14 * self.nogo_strength[lead], 0.03, 0.22))
                    raw_cmd = np.clip(raw_cmd + repel_mag * push_dir, 0.0, 1.0)
                    # Keep vowel frication physically clean after repulsion
                    slots_r = raw_cmd.reshape(VOCAL_SLOTS, SLOT_DIM)
                    v_mask = (slots_r[:, 0] > 0.80) & (slots_r[:, 6] < 0.25)
                    slots_r[v_mask, 5] = np.minimum(slots_r[v_mask, 5], 0.06)
                    raw_cmd = slots_r.ravel()
                    self.stats["nogo_repulsions"] += 1
        else:
            raw_cmd = prior_cmd

        raw_cmd = np.clip(raw_cmd, 0.0, 1.0)

        # 2. Pass through spiking Vocal Motor population (genuine spiking motor execution!)
        self.vocal.v.fill(0.0)
        self.vocal.refrac.fill(0)
        voc_in = (raw_cmd - 0.5) @ self.W_voc_proj_in
        spk_acc = np.zeros(self.n_vocal, dtype=float)
        for _ in range(3):
            spk_acc += self.vocal.step(0.95 * self.vocal.threshold_base + 1.15 * voc_in, modulator=0.0, learn=False)
        motor_rate = spk_acc / 3.0
        spike_mod = np.clip(0.5 + (motor_rate - motor_rate.mean()) @ self.W_voc_proj_out, 0.0, 1.0)
        if self.vocal.disable_spiking or float(spk_acc.sum()) <= 1e-6:
            motor_cmd = np.zeros(MOTOR_CMD_DIM, dtype=float)
        else:
            motor_cmd = np.clip(0.94 * raw_cmd + 0.06 * spike_mod, 0.0, 1.0)

        # 3. Synthesize physical vocal-tract acoustics & HEAR OWN VOICE through own cochlea!
        artic_self = decode_motor_to_articulatory(motor_cmd)
        silent = bool(float(artic_self[:, 7].max()) < 0.14)
        if use_fft_self_cochlea and not silent:
            # Real-audio immersion mode: hear own vocal-tract waveform through the EXACT SAME
            # 16 kHz FFT mel cochlea used for real human recordings (e.g. Ms. Rachel)!
            wav_self = synthesize_waveform(artic_self, seed=int(self.rng.integers(1, 100000)))
            coch_self = waveform_to_cochleagram(wav_self)
        else:
            coch_self = articulatory_to_cochleagram(artic_self, noise_std=0.015, rng=self.rng)

        self.last_vocal_cmd = motor_cmd.copy()
        self.last_vocal_artic = artic_self.copy()
        self.last_vocal_coch = coch_self.copy()
        self.stats["vocalizations"] += 1
        self.vocal_practice_count += 1

        if silent:
            return {
                "artic": artic_self,
                "coch": coch_self,
                "motor_cmd": motor_cmd,
                "self_match": 0.0,
                "warmth_da": 0.0,
                "total_da": 0.0,
                "silent": True,
                "goal_neurons": goal_idx.tolist(),
            }

        # Self-hearing through own A1 -> STG (never overwrites caregiver sequence context!)
        aud_self, coch4_self, _ = self._extract_auditory_repr(coch_self, learn_a1=False)
        z_self, idx_self, fam_self = self._activate_stg(aud_self, recruit_novel=False)

        # 4. Intrinsic Auditory-Match Resonance (internal DA!) against speaker-invariant cortical prototype!
        if has_goal and float(np.linalg.norm(target_aud)) > 1e-6:
            # Contrast-normalized cosine match + duration match against consolidated auditory memory!
            cos_m = float(np.clip(np.dot(aud_self, target_aud), 0.0, 1.0))
            intrinsic_match = cos_m
        else:
            intrinsic_match = float(fam_self)

        if external_warmth_fn is not None:
            warmth = float(np.clip(external_warmth_fn(coch_self, artic_self), 0.0, 1.0))
        elif external_warmth is not None:
            warmth = float(np.clip(external_warmth, 0.0, 1.0))
        else:
            warmth = 0.0

        # Preserve the V2 intrinsic learner. The arena adds a separate outcome
        # signal only on prompted attempts for which the caregiver supplied a grade.
        graded = external_warmth_fn is not None or external_warmth is not None
        da_pos = da_neg = 0.0
        total_da = 0.62 * intrinsic_match
        if self.feedback_mode == "baseline":
            total_da += 0.58 * warmth
        elif graded:
            da_pos = warmth
            if self.feedback_mode == "dual_pos_neg":
                da_neg = 1.0 - warmth
            total_da += 0.58 * da_pos

        self.last_da_positive = da_pos
        self.last_da_negative = da_neg
        self.last_net_valence = da_pos - da_neg

        if learn and not self.disable_plasticity:
            # (A) DIVA Self-Hearing Inverse Binding (100% unsupervised!):
            if idx_self.size > 0:
                s_lead = int(idx_self[int(np.argmax(z_self[idx_self]))])
                aud_align = float(np.clip(float(self.W_stg_in[s_lead] @ aud_self), 0.0, 1.0))
                if aud_align > 0.45 and (self.vocal_motor_conf[s_lead] < 0.12 or aud_align > self.vocal_best_score[s_lead] + 0.05):
                    eta_d = 0.85 if self.vocal_motor_conf[s_lead] < 0.12 else self.vocal_diva_lr * 0.5
                    self.W_lex_vocal[s_lead] = (1.0 - eta_d) * self.W_lex_vocal[s_lead] + eta_d * motor_cmd
                    self.vocal_motor_conf[s_lead] = min(1.0, self.vocal_motor_conf[s_lead] + 0.15)
                    self.vocal_best_score[s_lead] = max(self.vocal_best_score[s_lead], 0.62 * aud_align)
                    self.stats["diva_updates"] += 1

            # (B) Feedback-Loop Motor & Cortical Consolidation
            if has_goal and lead >= 0:
                rpe = total_da - float(self.vocal_best_score[lead])
                if da_neg == 0.0 and (da_pos > 0.0 or rpe > 0.001 or lead_conf < 0.10):
                    # Positive Reinforcement (D1 Go): anchor newly discovered winning vocal trajectory
                    da_boost = 0.12 * da_pos if self.feedback_mode in ("positive_da", "dual_pos_neg") else 0.0
                    gain_lead = 0.96 if (lead_conf < 0.10 or rpe > 0.015) else float(np.clip(self.vocal_rl_lr + 2.5 * max(0.0, rpe) + da_boost, 0.80, 0.96))
                    self.W_lex_vocal[lead] = (1.0 - gain_lead) * self.W_lex_vocal[lead] + gain_lead * motor_cmd
                    self.vocal_motor_conf[lead] = min(1.0, self.vocal_motor_conf[lead] + 0.22 + 0.10 * da_pos)
                    self.vocal_best_score[lead] = max(self.vocal_best_score[lead], total_da)

                    # Positive Dopamine Loop self-anchoring: feed successful vocalization back to sharpen STG prototype!
                    if self.feedback_mode in ("positive_da", "dual_pos_neg") and da_pos > 0.08:
                        self.stats["da_positive_bursts"] += 1
                        self.stg_consolidation[lead] = min(40.0, self.stg_consolidation[lead] + 0.18 * da_pos)
                        self.spont_salience[lead] = min(10.0, self.spont_salience[lead] + 0.45 * da_pos)

                    if self.feedback_mode == "dual_pos_neg":
                        self.miss_streak[lead] = 0
                        self.nogo_strength[lead] *= 0.55

                    top_order = goal_idx[np.argsort(-goal_z[goal_idx])]
                    for u in top_order[1:3]:
                        ui = int(u)
                        if total_da > float(self.vocal_best_score[ui]) + 0.01:
                            self.W_lex_vocal[ui] = 0.70 * self.W_lex_vocal[ui] + 0.30 * motor_cmd
                            self.vocal_motor_conf[ui] = min(1.0, self.vocal_motor_conf[ui] + 0.08)
                    self.vocal_match_baseline[lead] = 0.70 * self.vocal_match_baseline[lead] + 0.30 * total_da
                    self.spont_salience[lead] = min(10.0, self.spont_salience[lead] + 0.30 * (0.3 + warmth))
                    self.stats["rl_updates"] += 1
                    self.stats["weight_change"] += 0.25
                else:
                    self.vocal_best_score[lead] *= 0.99990
                    # Negative Feedback Loop (Lateral Habenula DA- -> D2 No-Go repulsion!)
                    if self.feedback_mode == "dual_pos_neg" and da_neg > 0.05:
                        self.stats["da_negative_bursts"] += 1
                        self.miss_streak[lead] = min(30, int(self.miss_streak[lead]) + 1)
                        # Record failed motor trajectory in D2 No-Go repulsive trace
                        if float(self.nogo_strength[lead]) < 0.05:
                            self.W_lex_nogo[lead] = motor_cmd.copy()
                        else:
                            self.W_lex_nogo[lead] = 0.65 * self.W_lex_nogo[lead] + 0.35 * motor_cmd
                        self.nogo_strength[lead] = min(1.0, float(self.nogo_strength[lead]) + 0.22 * da_neg)
                        # Gentle anti-Hebbian nudge of D1 plan slightly away from the penalized command
                        # ONLY when current plan is still poor (never destabilizes an already-good proto-word!)
                        if float(self.vocal_best_score[lead]) < 0.78:
                            repel = 0.035 * da_neg * (self.W_lex_vocal[lead] - motor_cmd)
                            self.W_lex_vocal[lead] = np.clip(self.W_lex_vocal[lead] + repel, 0.0, 1.0)
                            self.stats["weight_change"] += float(np.sum(np.abs(repel)))

        return {
            "artic": artic_self,
            "coch": coch_self,
            "motor_cmd": motor_cmd,
            "self_match": intrinsic_match,
            "warmth_da": warmth,
            "total_da": total_da,
            "da_positive": da_pos,
            "da_negative": da_neg,
            "net_valence": da_pos - da_neg,
            "feedback_mode": self.feedback_mode,
            "silent": False,
            "goal_neurons": goal_idx.tolist(),
            "heard_self_neurons": idx_self.tolist(),
        }

    def offline_consolidation_replay(self, steps: int = 3) -> None:
        """Sleep/quiet-period cortical replay: reactivates salient heard sounds and consolidates prototypes."""
        if self.disabled or self.disable_plasticity or self._replay_count == 0 or steps <= 0:
            return
        sal = np.maximum(1e-4, self._replay_sal[: self._replay_count])
        probs = sal / float(sal.sum())
        picks = self.rng.choice(self._replay_count, size=int(steps), p=probs)
        for p in picks:
            aud = self._replay_aud[int(p)]
            z = self._replay_z[int(p)]
            idx = np.flatnonzero(z > 1e-6)
            if idx.size == 0:
                continue
            acts = z[idx]
            w_cur = self.W_stg_in[idx]
            w_new = w_cur + (0.04 * acts)[:, None] * (aud[None, :] - w_cur)
            w_new /= np.maximum(1e-9, np.linalg.norm(w_new, axis=1, keepdims=True))
            self.W_stg_in[idx] = w_new
            self.stg_consolidation[idx] = np.minimum(40.0, self.stg_consolidation[idx] + 0.12 * acts)
            self.stats["replay_steps"] += 1

    def active_assembly_count(self, min_consolidation: float = 0.2) -> int:
        return int(np.count_nonzero(self.stg_consolidation >= min_consolidation))

    def resource_stats(self) -> dict[str, Any]:
        spiking_neurons = self.n_auditory + self.n_lexicon + self.n_vocal
        spiking_synapses = (
            self.auditory.synapse_count()
            + self.stg.synapse_count()
            + self.vocal.synapse_count()
            + self.W_coch_a1.size
            + self.W_stg_in.size
            + self.W_seq_z.size
            + self.W_seq_aud.size
            + self.W_lex_vocal.size
        )
        spikes = int(self.auditory.stats["spikes"] + self.stg.stats["spikes"] + self.vocal.stats["spikes"])
        return {
            "language_spiking_neurons": spiking_neurons,
            "language_synapses": int(spiking_synapses),
            "language_spikes": spikes,
            "language_consolidated_units": self.active_assembly_count(),
            "language_utterances_heard": int(self.stats["utterances_heard"]),
            "language_vocalizations": int(self.stats["vocalizations"]),
            "language_diva_updates": int(self.stats["diva_updates"]),
            "language_rl_updates": int(self.stats["rl_updates"]),
            "language_seq_updates": int(self.stats["seq_updates"]),
            "language_ops": int(self.stats["ops"]),
            "language_weight_change": float(self.stats["weight_change"]),
        }

    def state(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for prefix, pop in (("a1_", self.auditory), ("stg_", self.stg), ("voc_", self.vocal)):
            for k, v in pop.state().items():
                out[prefix + k] = v
        out.update({
            "W_coch_a1": self.W_coch_a1.copy(),
            "W_a1_pool": self.W_a1_pool.copy(),
            "W_stg_in": self.W_stg_in.copy(),
            "aud_mean": self.aud_mean.copy(),
            "aud_mean_count": np.array(self.aud_mean_count, dtype=np.int64),
            "stg_thresh": self.stg_thresh.copy(),
            "stg_usage": self.stg_usage.copy(),
            "stg_consolidation": self.stg_consolidation.copy(),
            "W_lex_aud": self.W_lex_aud.copy(),
            "W_lex_coch4": self.W_lex_coch4.copy(),
            "W_lex_body": self.W_lex_body.copy(),
            "W_seq_z": self.W_seq_z.copy(),
            "W_seq_aud": self.W_seq_aud.copy(),
            "W_seq_coch4": self.W_seq_coch4.copy(),
            "seq_evidence": self.seq_evidence.copy(),
            "W_ctx_z": self.W_ctx_z.copy(),
            "W_ctx_aud": self.W_ctx_aud.copy(),
            "W_voc_proj_in": self.W_voc_proj_in.copy(),
            "W_voc_proj_out": self.W_voc_proj_out.copy(),
            "W_lex_vocal": self.W_lex_vocal.copy(),
            "W_lex_nogo": self.W_lex_nogo.copy(),
            "nogo_strength": self.nogo_strength.copy(),
            "miss_streak": self.miss_streak.copy(),
            "feedback_mode": np.array(self.feedback_mode),
            "vocal_motor_conf": self.vocal_motor_conf.copy(),
            "vocal_best_score": self.vocal_best_score.copy(),
            "vocal_match_baseline": self.vocal_match_baseline.copy(),
            "spont_salience": self.spont_salience.copy(),
            "vocal_practice_count": np.array(self.vocal_practice_count, dtype=np.int64),
            "last_z": self.last_z.copy(),
            "last_aud_repr": self.last_aud_repr.copy(),
            "last_coch4": self.last_coch4.copy(),
            "wm_trace_z": self.wm_trace_z.copy(),
            "replay_aud": self._replay_aud.copy(),
            "replay_coch4": self._replay_coch4.copy(),
            "replay_z": self._replay_z.copy(),
            "replay_sal": self._replay_sal.copy(),
            "replay_ptr": np.array(self._replay_ptr, dtype=np.int64),
            "replay_count": np.array(self._replay_count, dtype=np.int64),
            "stats": np.array(json.dumps(self.stats)),
            "rng": np.array(json.dumps(self.rng.bit_generator.state)),
        })
        return out

    def restore(self, data: dict[str, Any]) -> None:
        def _sub(prefix: str) -> dict[str, Any]:
            return {k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}

        for prefix, pop in (("a1_", self.auditory), ("stg_", self.stg), ("voc_", self.vocal)):
            sub = _sub(prefix)
            if sub:
                pop.restore(sub)
        for k in (
            "W_coch_a1", "W_a1_pool", "W_stg_in", "aud_mean", "stg_thresh", "stg_usage", "stg_consolidation",
            "W_lex_aud", "W_lex_coch4", "W_lex_body", "W_seq_z", "W_seq_aud", "W_seq_coch4", "seq_evidence", "W_ctx_z", "W_ctx_aud",
            "W_voc_proj_in", "W_voc_proj_out", "W_lex_vocal", "W_lex_nogo", "nogo_strength", "miss_streak",
            "vocal_motor_conf", "vocal_best_score",
            "vocal_match_baseline", "spont_salience", "last_z", "last_aud_repr", "last_coch4", "wm_trace_z",
        ):
            if k in data:
                setattr(self, k, np.asarray(data[k]).copy())
        if "aud_mean_count" in data:
            self.aud_mean_count = int(data["aud_mean_count"])
        if "feedback_mode" in data:
            self.feedback_mode = str(data["feedback_mode"])
        if "replay_aud" in data:
            self._replay_aud = np.asarray(data["replay_aud"]).copy()
        if "replay_coch4" in data:
            self._replay_coch4 = np.asarray(data["replay_coch4"]).copy()
        if "replay_z" in data:
            self._replay_z = np.asarray(data["replay_z"]).copy()
        if "replay_sal" in data:
            self._replay_sal = np.asarray(data["replay_sal"]).copy()
        if "replay_ptr" in data:
            self._replay_ptr = int(data["replay_ptr"])
        if "replay_count" in data:
            self._replay_count = int(data["replay_count"])
        if "vocal_practice_count" in data:
            self.vocal_practice_count = int(data["vocal_practice_count"])
        if "stats" in data:
            self.stats = json.loads(str(data["stats"]))
        if "rng" in data:
            self.rng.bit_generator.state = json.loads(str(data["rng"]))
