"""Biologically inspired spiking neural populations (LIF & AdEx), STP, plasticity, and structural rewiring.

Supports:
- Leaky Integrate-and-Fire (LIF) and Adaptive Exponential Integrate-and-Fire (AdEx) dynamics
- Dynamic firing thresholds via spike-frequency adaptation
- Refractory periods, excitatory/inhibitory conductances, lateral inhibition
- Synaptic transmission delays (multi-tick ring buffer)
- Tsodyks-Markram short-term synaptic facilitation (u) and depression (x)
- Homeostatic firing-rate scaling
- Local STDP, R-STDP, Hebbian, and neuromodulator-gated three-factor plasticity
- Structural plasticity: weak-synapse pruning, synaptogenesis, activity-dependent rewiring
- Optional continuous-rate ANN substitution mode for causal intervention testing
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np


class SpikingPopulation:
    """Vectorized spiking population with LIF/AdEx, STP, delays, and local plasticity."""

    def __init__(
        self,
        n_units: int,
        rng: np.random.Generator,
        *,
        neuron_type: str = "lif",
        exc_fraction: float = 0.80,
        threshold: float = 1.0,
        membrane_decay: float = 0.78,
        adaptation_inc: float = 0.08,
        adaptation_decay: float = 0.88,
        refractory: int = 1,
        stp_u: float = 0.25,
        stp_tau_f: float = 6.0,
        stp_tau_d: float = 5.0,
        inhibition_strength: float = 0.35,
        density_rec: float = 0.10,
        weight_scale: float = 0.42,
        max_delay: int = 3,
        stdp_rate: float = 0.015,
        stdp_window: float = 4.5,
        structural_rate: float = 0.012,
        prune_threshold: float = 0.04,
        continuous_mode: bool = False,
        disable_spiking: bool = False,
        disable_recurrence: bool = False,
        disable_inhibition: bool = False,
        disable_plasticity: bool = False,
        disable_structural: bool = False,
    ) -> None:
        self.n = max(1, int(n_units))
        self.rng = rng
        self.neuron_type = neuron_type
        self.threshold_base = float(threshold)
        self.membrane_decay = float(np.clip(membrane_decay, 0.1, 0.99))
        self.adaptation_inc = float(max(0.0, adaptation_inc))
        self.adaptation_decay = float(np.clip(adaptation_decay, 0.1, 0.995))
        self.refractory_period = max(0, int(refractory))
        self.stp_u0 = float(np.clip(stp_u, 0.02, 0.95))
        self.stp_decay_f = float(np.exp(-1.0 / max(0.5, stp_tau_f)))
        self.stp_decay_d = float(np.exp(-1.0 / max(0.5, stp_tau_d)))
        self.inhibition_strength = float(max(0.0, inhibition_strength))
        self.weight_scale = float(max(0.02, weight_scale))
        self.max_delay = max(1, int(max_delay))
        self.stdp_rate = float(max(0.0, stdp_rate))
        self.stdp_decay = float(np.exp(-1.0 / max(0.5, stdp_window)))
        self.structural_rate = float(max(0.0, structural_rate))
        self.prune_threshold = float(max(0.001, prune_threshold))

        # Causal intervention flags
        self.continuous_mode = bool(continuous_mode)
        self.disable_spiking = bool(disable_spiking)
        self.disable_recurrence = bool(disable_recurrence)
        self.disable_inhibition = bool(disable_inhibition)
        self.disable_plasticity = bool(disable_plasticity)
        self.disable_structural = bool(disable_structural)

        # Excitatory / inhibitory identity (Dale's law)
        self.excitatory = rng.random(self.n) < float(np.clip(exc_fraction, 0.1, 1.0))
        if self.n >= 4 and not np.any(self.excitatory):
            self.excitatory[0] = True
        if self.disable_inhibition:
            self.excitatory[:] = True

        # Dense-matrix representation for ultra-fast vectorized sparse-spike dispatch.
        # Mask tracks existing synapses; delays per presynaptic neuron (axonal delay, biologically realistic).
        mask = (rng.random((self.n, self.n)) < float(density_rec))
        np.fill_diagonal(mask, False)
        if self.disable_recurrence:
            mask[:] = False
        mag = rng.uniform(0.15, 1.25, size=(self.n, self.n)) * self.weight_scale / max(1.0, np.sqrt(max(1.0, self.n * density_rec)))
        sign = np.where(self.excitatory[:, None], 1.0, -1.0)
        self.w_max = max(0.15, 3.0 * self.weight_scale)
        self.mask = mask
        self.W = np.where(mask, sign * mag, 0.0)
        self.W_init = self.W.copy()
        self.axon_delay = rng.integers(1, self.max_delay + 1, size=self.n, dtype=np.int16)

        # Dynamic neuron state
        self.v = np.zeros(self.n, dtype=float)
        self.adapt = np.zeros(self.n, dtype=float)  # Dynamic threshold / AdEx adaptation variable w
        self.refrac = np.zeros(self.n, dtype=np.int16)
        self.spikes = np.zeros(self.n, dtype=bool)
        self.rate = np.zeros(self.n, dtype=float)
        self.i_exc = np.zeros(self.n, dtype=float)
        self.i_inh = np.zeros(self.n, dtype=float)

        # Tsodyks-Markram STP per presynaptic neuron (activity-silent synaptic trace!)
        self.stp_u = np.full(self.n, self.stp_u0, dtype=float)
        self.stp_x = np.ones(self.n, dtype=float)

        # Axonal delay ring buffer for spikes (shape: [max_delay + 1, n])
        self.buf_len = self.max_delay + 2
        self.spike_buf = np.zeros((self.buf_len, self.n), dtype=float)
        self.pre_trace = np.zeros(self.n, dtype=float)
        self.post_trace = np.zeros(self.n, dtype=float)
        self.elig_W = np.zeros((self.n, self.n), dtype=float)
        self._idx_n = np.arange(self.n, dtype=np.int32)
        self._w_min = np.where(self.excitatory[:, None], 0.0, -self.w_max)
        self._w_max = np.where(self.excitatory[:, None], self.w_max, 0.0)
        self._sign = np.where(self.excitatory[:, None], 1.0, -1.0)
        self._edge_r, self._edge_c = np.nonzero(self.mask)
        self.clock = 0

        self.stats: dict[str, Any] = {
            "spikes": 0,
            "ops": 0,
            "updates": 0,
            "weight_change": 0.0,
            "rewires": 0,
            "pruned": 0,
            "formed": 0,
        }

    def reset_transient(self) -> None:
        self.v.fill(0.0)
        self.adapt.fill(0.0)
        self.refrac.fill(0)
        self.spikes.fill(False)
        self.rate.fill(0.0)
        self.i_exc.fill(0.0)
        self.i_inh.fill(0.0)
        self.stp_u.fill(self.stp_u0)
        self.stp_x.fill(1.0)
        self.spike_buf.fill(0.0)
        self.pre_trace.fill(0.0)
        self.post_trace.fill(0.0)
        self.elig_W.fill(0.0)

    def step(
        self,
        external_current: np.ndarray,
        modulator: float = 0.0,
        lateral_inhib_drive: float = 0.0,
        learn: bool = True,
    ) -> np.ndarray:
        """Advance population by one neural tick; return binary spike array (or continuous rate in ANN mode)."""
        ext = np.asarray(external_current, dtype=float)
        if ext.shape[0] != self.n:
            raise ValueError(f"Expected current of len {self.n}, got {ext.shape[0]}")

        if self.disable_spiking:
            self.v.fill(0.0)
            self.spikes.fill(False)
            self.rate *= 0.5
            self.i_exc.fill(0.0)
            self.i_inh.fill(0.0)
            self.clock += 1
            return self.spikes.astype(float)

        # Delayed presynaptic arrivals weighted by Tsodyks-Markram STP efficacy (u * x)
        read_slots = ((self.clock % self.buf_len) - self.axon_delay) % self.buf_len
        arrivals = self.spike_buf[read_slots, self._idx_n]
        active = np.flatnonzero(arrivals > 1e-6)

        if not self.disable_recurrence and active.size > 0 and self._edge_r.size > 0:
            eff = arrivals[active] * self.stp_u[active] * self.stp_x[active]
            total_in = ext + (eff @ self.W[active])
            self.stats["ops"] += int(np.count_nonzero(self.mask[active]))
        else:
            total_in = ext

        self.i_exc = np.maximum(0.0, total_in)
        lat_inh = 0.0 if self.disable_inhibition else (self.inhibition_strength * (float(self.rate.mean()) + lateral_inhib_drive))
        self.i_inh = np.maximum(0.0, -total_in) + lat_inh

        if self.continuous_mode:
            self.v = self.membrane_decay * self.v + (self.i_exc - self.i_inh)
            np.clip(self.v, -5.0, 5.0, out=self.v)
            out = np.maximum(0.0, np.tanh(self.v))
            self.spikes = out > 0.35
            self.rate = 0.8 * self.rate + 0.2 * out
            self.spike_buf[self.clock % self.buf_len] = out
            self.stats["ops"] += self.n
            self.clock += 1
            return out

        avail = self.refrac == 0
        net_i = self.i_exc - self.i_inh
        if self.neuron_type == "adex":
            v_rel = (self.v - 0.72 * self.threshold_base) * 4.0
            np.clip(v_rel, -8.0, 2.5, out=v_rel)
            dv = -(1.0 - self.membrane_decay) * self.v + 0.12 * np.exp(v_rel) - self.adapt + net_i
            self.v = np.where(avail, self.v + dv, 0.0)
            np.clip(self.v, -2.5, 4.0, out=self.v)
        else:
            self.v = np.where(avail, self.membrane_decay * self.v + net_i, 0.0)
            np.clip(self.v, -2.5, 4.0, out=self.v)

        self.spikes = avail & (self.v >= (self.threshold_base + self.adapt))
        spk_f = self.spikes.astype(float)

        if self.refractory_period > 0:
            np.maximum(0, self.refrac - 1, out=self.refrac)
            self.refrac[self.spikes] = self.refractory_period
        self.v[self.spikes] = 0.0
        self.adapt *= self.adaptation_decay
        self.adapt += self.adaptation_inc * spk_f
        np.clip(self.adapt, 0.0, 2.5, out=self.adapt)

        # Update Tsodyks-Markram STP (facilitation u, depression x)
        self.stp_u = self.stp_u0 + (self.stp_u - self.stp_u0) * self.stp_decay_f
        self.stp_x = 1.0 - (1.0 - self.stp_x) * self.stp_decay_d
        if self.spikes.any():
            u_spike = self.stp_u[self.spikes]
            u_new = u_spike + self.stp_u0 * (1.0 - u_spike)
            self.stp_x[self.spikes] = np.clip(self.stp_x[self.spikes] * (1.0 - u_new), 0.05, 1.0)
            self.stp_u[self.spikes] = np.clip(u_new, 0.02, 0.98)

        self.spike_buf[self.clock % self.buf_len] = spk_f
        self.rate *= 0.85
        self.rate += 0.15 * spk_f
        self.stats["spikes"] += int(self.spikes.sum())

        if learn and not self.disable_plasticity and not self.disable_recurrence and self._edge_r.size > 0:
            self._plasticity_step(arrivals, spk_f, float(modulator))
            if not self.disable_structural:
                self._structural_step()

        self.clock += 1
        return spk_f

    def _plasticity_step(self, arrivals: np.ndarray, post_spk: np.ndarray, modulator: float) -> None:
        self.pre_trace *= self.stdp_decay
        self.pre_trace += arrivals
        self.post_trace *= self.stdp_decay
        self.post_trace += post_spk

        r, c = self._edge_r, self._edge_c
        # Sparse edge-only STDP trace & eligibility update (~10x faster than dense n*n outer!)
        e_vals = self.elig_W[r, c] * 0.85
        e_vals += self.pre_trace[r] * post_spk[c] - 0.95 * arrivals[r] * self.post_trace[c]
        self.elig_W[r, c] = e_vals

        if abs(modulator) > 1e-4:
            mod_c = max(-2.0, min(2.0, modulator))
            sign = np.where(self.excitatory[r], 1.0, -1.0)
            rate_meta = 1.0 / (1.0 + 3.0 * self.rate[c])
            w_cur = self.W[r, c]
            dW = sign * self.stdp_rate * mod_c * e_vals * rate_meta + 0.0005 * (0.12 - self.rate[c]) * np.abs(w_cur)
            w_lo = np.where(self.excitatory[r], 0.0, -self.w_max)
            w_hi = np.where(self.excitatory[r], self.w_max, 0.0)
            w_nxt = np.clip(w_cur + dW, w_lo, w_hi)
            delta = w_nxt - w_cur
            self.W[r, c] = w_nxt
            self.stats["updates"] += int(np.count_nonzero(np.abs(delta) > 1e-9))
            self.stats["weight_change"] += float(np.sum(np.abs(delta)))

    def _structural_step(self) -> None:
        if self.structural_rate <= 0.0 or self.rng.random() >= self.structural_rate:
            return
        r, c = self._edge_r, self._edge_c
        weak = np.flatnonzero(np.abs(self.W[r, c]) < self.prune_threshold)
        if weak.size > 0:
            k = int(weak[int(self.rng.integers(weak.size))])
            ri, ci = int(r[k]), int(c[k])
            self.mask[ri, ci] = False
            self.W[ri, ci] = 0.0
            self.elig_W[ri, ci] = 0.0
            self.stats["pruned"] += 1

            avail = ~self.mask[ri]
            avail[ri] = False
            targets = np.flatnonzero(avail)
            if targets.size > 0:
                probs = np.maximum(0.05, 1.0 - self.rate[targets])
                probs /= probs.sum()
                new_c = int(self.rng.choice(targets, p=probs))
                self.mask[ri, new_c] = True
                self.W[ri, new_c] = 0.35 * self.weight_scale * (1.0 if self.excitatory[ri] else -1.0)
                self.stats["formed"] += 1
                self.stats["rewires"] += 1
            self._edge_r, self._edge_c = np.nonzero(self.mask)

    def refresh_edges(self) -> None:
        self._edge_r, self._edge_c = np.nonzero(self.mask)

    def edit_weight(self, pre: int, post: int, weight: float) -> None:
        """Manual dashboard intervention on a single synapse."""
        if not (0 <= pre < self.n and 0 <= post < self.n) or pre == post:
            raise ValueError("Invalid synapse indices")
        if abs(weight) < 1e-9:
            self.mask[pre, post] = False
            self.W[pre, post] = 0.0
        else:
            self.mask[pre, post] = True
            self.W[pre, post] = float(np.clip(weight, -self.w_max, self.w_max))
        self.refresh_edges()

    def synapse_count(self) -> int:
        return int(np.count_nonzero(self.mask))

    def state(self) -> dict[str, np.ndarray]:
        return {
            "excitatory": self.excitatory.copy(),
            "mask": self.mask.copy(),
            "W": self.W.copy(),
            "W_init": self.W_init.copy(),
            "axon_delay": self.axon_delay.copy(),
            "v": self.v.copy(),
            "adapt": self.adapt.copy(),
            "refrac": self.refrac.copy(),
            "spikes": self.spikes.copy(),
            "rate": self.rate.copy(),
            "stp_u": self.stp_u.copy(),
            "stp_x": self.stp_x.copy(),
            "spike_buf": self.spike_buf.copy(),
            "pre_trace": self.pre_trace.copy(),
            "post_trace": self.post_trace.copy(),
            "elig_W": self.elig_W.copy(),
            "clock": np.array(self.clock, dtype=np.int64),
            "stats": np.array(json.dumps(self.stats)),
            "rng": np.array(json.dumps(self.rng.bit_generator.state)),
        }

    def restore(self, data: dict[str, Any]) -> None:
        for k in (
            "excitatory", "mask", "W", "W_init", "axon_delay", "v", "adapt",
            "refrac", "spikes", "rate", "stp_u", "stp_x", "spike_buf",
            "pre_trace", "post_trace", "elig_W",
        ):
            if k in data:
                setattr(self, k, np.asarray(data[k]).copy())
        if "clock" in data:
            self.clock = int(data["clock"])
        if "stats" in data:
            self.stats = json.loads(str(data["stats"]))
        if "rng" in data:
            self.rng.bit_generator.state = json.loads(str(data["rng"]))
        self.refresh_edges()
