"""Unified TemperAgent connecting Topology, Substrate, Cascade, Plasticity, Development, CMS, and Drive."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from temper.config import RunConfig
from temper.development import NDPGenome, NeuralDevelopmentalProgram, SpontaneousActivityPhase, VolatilityStructuralPlasticity
from temper.memory import ContinuumMemorySystem, HierarchicalSchemaPartition
from temper.plasticity import BennaFusiCascade, ErrorGatedABCDParams, ErrorGatedABCDRule, apply_plastic_step
from temper.substrate import GraphTopology, NeuralSubstrate, NodeRole, make_default_topology
from temper.world_model import HomeostaticDriveController

InterventionType = Literal[
    "intact",
    "plasticity_off_before_exposure",
    "newborn_reset_at_cue",
    "cascade_m1",
    "forgetting_off",
    "norm_off",
    "structural_off_at_shift",
    "structural_off_from_birth",
]


@dataclass
class AgentGenome:
    """Compact evolvable parameter vector decoded into plasticity, role scaling, and node biases."""

    rule_params: ErrorGatedABCDParams
    role_pi: np.ndarray  # (5, 5) plasticity scale per (post_role, pre_role)
    node_bias: np.ndarray  # (N_max,)
    trace_decay: float = 0.85

    @classmethod
    def vector_dim(cls, max_nodes: int) -> int:
        # 12 rule + 25 role_pi + max_nodes bias + 1 trace_decay
        return 12 + 25 + int(max_nodes) + 1

    @classmethod
    def from_vector(cls, vec: np.ndarray, max_nodes: int) -> "AgentGenome":
        arr = np.asarray(vec, dtype=np.float64)
        expected = cls.vector_dim(max_nodes)
        if arr.size != expected:
            raise ValueError(f"Expected {expected} genome dims, got {arr.size}")
        # Map unconstrained ES vector into bounded physiological ranges
        r_raw = arr[:12]
        rule = ErrorGatedABCDParams(
            eta_pos=float(0.5 * (1.0 + np.tanh(r_raw[0]))),
            a_pos=float(2.0 * np.tanh(r_raw[1])),
            b_pos=float(2.0 * np.tanh(r_raw[2])),
            c_pos=float(2.0 * np.tanh(r_raw[3])),
            d_pos=float(2.0 * np.tanh(r_raw[4])),
            e_pos=float(2.0 * np.tanh(r_raw[5])),
            eta_neg=float(0.5 * (1.0 + np.tanh(r_raw[6]))),
            a_neg=float(2.0 * np.tanh(r_raw[7])),
            b_neg=float(2.0 * np.tanh(r_raw[8])),
            c_neg=float(2.0 * np.tanh(r_raw[9])),
            d_neg=float(2.0 * np.tanh(r_raw[10])),
            e_neg=float(2.0 * np.tanh(r_raw[11])),
        )
        role_pi = np.tanh(arr[12:37]).reshape(5, 5) * 1.5
        node_bias = np.tanh(arr[37 : 37 + max_nodes]) * 1.0
        trace_decay = float(0.5 + 0.48 * (0.5 * (1.0 + np.tanh(arr[37 + max_nodes]))))
        return cls(rule_params=rule, role_pi=role_pi, node_bias=node_bias, trace_decay=trace_decay)

    @classmethod
    def default_init_vector(
        cls,
        max_nodes: int,
        motor_dim: int = 3,
        wait_action_idx: int | None = 0,
    ) -> np.ndarray:
        """Create a live-plasticity ES initialization vector (nonzero role_pi from gen 0)."""
        vec = np.zeros(cls.vector_dim(max_nodes), dtype=np.float64)
        # Positive + negative ABCD prior: learn on confirmation, suppress error + recruit silent path
        vec[0] = -0.35   # eta_pos ~ 0.33
        vec[1] = 0.65    # a_pos > 0
        vec[6] = 0.25    # eta_neg ~ 0.62
        vec[7] = -0.80   # a_neg < 0
        vec[11] = 0.85   # e_neg > 0
        # Live role_pi (~1.04) across all pathways so plasticity works from generation 0
        vec[12:37] = 0.85
        # Slight negative bias on wait action so button choices engage early
        if wait_action_idx is not None and motor_dim > wait_action_idx:
            m_start = max_nodes - motor_dim
            vec[37 + m_start + wait_action_idx] = -0.45
        # High trace decay (~0.88) for delayed feedback credit
        vec[37 + max_nodes] = 0.6
        return vec

    def to_vector(self) -> np.ndarray:
        def _atanh_clip(x: float) -> float:
            return float(np.arctanh(np.clip(x, -0.98, 0.98)))

        rp = self.rule_params
        r_vec = np.array(
            [
                _atanh_clip(2.0 * rp.eta_pos - 1.0),
                _atanh_clip(rp.a_pos / 2.0),
                _atanh_clip(rp.b_pos / 2.0),
                _atanh_clip(rp.c_pos / 2.0),
                _atanh_clip(rp.d_pos / 2.0),
                _atanh_clip(rp.e_pos / 2.0),
                _atanh_clip(2.0 * rp.eta_neg - 1.0),
                _atanh_clip(rp.a_neg / 2.0),
                _atanh_clip(rp.b_neg / 2.0),
                _atanh_clip(rp.c_neg / 2.0),
                _atanh_clip(rp.d_neg / 2.0),
                _atanh_clip(rp.e_neg / 2.0),
            ],
            dtype=np.float64,
        )
        pi_vec = np.array([_atanh_clip(v / 1.5) for v in self.role_pi.ravel()], dtype=np.float64)
        b_vec = np.array([_atanh_clip(v) for v in self.node_bias.ravel()], dtype=np.float64)
        td_norm = (self.trace_decay - 0.5) / 0.48
        td_vec = np.array([_atanh_clip(2.0 * td_norm - 1.0)], dtype=np.float64)
        return np.concatenate([r_vec, pi_vec, b_vec, td_vec])


class TemperAgent:
    """Self-contained Temper v4 agent operating across all worlds and causal interventions."""

    def __init__(
        self,
        config: RunConfig,
        genome: AgentGenome,
        topology: GraphTopology | None = None,
        intervention: InterventionType = "intact",
        birth_seed: int = 0,
        ndp_genome: NDPGenome | None = None,
    ) -> None:
        self.config = config
        self.genome = genome
        self.ndp_genome = ndp_genome
        self.intervention = intervention
        self.rng = np.random.default_rng(birth_seed)

        sub_cfg = config.substrate
        if intervention == "norm_off":
            from dataclasses import replace

            sub_cfg = replace(sub_cfg, l2_norm=False)

        if topology is None:
            hidden_count = max(4, sub_cfg.max_nodes - sub_cfg.sensory_dim - sub_cfg.motor_dim - sub_cfg.schema_nodes - 4)
            self._base_topology = make_default_topology(
                sensory_dim=sub_cfg.sensory_dim,
                motor_dim=sub_cfg.motor_dim,
                hidden_count=hidden_count,
                max_nodes=sub_cfg.max_nodes,
                rng=self.rng,
                density=0.65,
                schema_count=sub_cfg.schema_nodes,
            )
        else:
            self._base_topology = topology.copy()
        self.topology = self._base_topology.copy()

        cas_cfg = config.cascade
        if intervention == "cascade_m1":
            from dataclasses import replace

            cas_cfg = replace(cas_cfg, depth=1)
        elif intervention == "forgetting_off":
            from dataclasses import replace

            cas_cfg = replace(cas_cfg, forget_rate=0.0)

        self.cascade = BennaFusiCascade((sub_cfg.max_nodes, sub_cfg.max_nodes), cas_cfg)
        self.substrate = NeuralSubstrate(self.topology, sub_cfg, cascade=self.cascade)

        from dataclasses import replace

        td = 0.0 if config.plasticity.trace_decay == 0.0 else genome.trace_decay
        plast_cfg = replace(config.plasticity, trace_decay=td)
        if intervention == "norm_off":
            plast_cfg = replace(plast_cfg, normalize_after_update=False)
        self.rule = ErrorGatedABCDRule(sub_cfg.max_nodes, plast_cfg, genome.rule_params)

        self.lr_scale = np.ones((sub_cfg.max_nodes, sub_cfg.max_nodes), dtype=np.float64)
        self._ndp_motifs: dict[str, np.ndarray] | None = None
        self.plasticity_frozen = intervention == "plasticity_off_before_exposure"
        self.structural_frozen = intervention == "structural_off_from_birth"
        self.structural_controller = (
            VolatilityStructuralPlasticity(sub_cfg.max_nodes, config.structural)
            if config.structural.enabled
            else None
        )
        self.cms = (
            ContinuumMemorySystem((sub_cfg.max_nodes, sub_cfg.max_nodes), config.cms)
            if config.cms.enabled
            else None
        )
        self.schema_partition = (
            HierarchicalSchemaPartition(slow_factor=config.cms.schema_slow_factor)
            if config.cms.enabled
            else None
        )
        self.drive_controller = HomeostaticDriveController()
        self.schema_mask = None
        self.last_modulator = 0.0
        self.reset_lifetime(birth_seed)

    def _refresh_lr_scale(self) -> None:
        base = (
            self._ndp_motifs["eta_scale"].copy()
            if (self._ndp_motifs is not None and "eta_scale" in self._ndp_motifs)
            else np.ones((self.topology.max_nodes, self.topology.max_nodes), dtype=np.float64)
        )
        if self.schema_partition is not None:
            w = self.cascade.efficacy if hasattr(self, "cascade") else None
            schema_scale = self.schema_partition.compute_lr_scale(self.topology, weights=w)
            base = base * schema_scale
        self.lr_scale = np.where(self.topology.adjacency, base, 0.0)

    def consolidate_boundary(self) -> None:
        """Snapshot slow CMS anchors at a task or room boundary."""
        if self.cms is not None:
            self.cms.consolidate_task_boundary(mask=self.topology.adjacency)

    def _sync_role_masks(self) -> None:
        roles = self.topology.roles
        pi = self.genome.role_pi[roles[:, None], roles[None, :]]
        if self._ndp_motifs is not None and "pi" in self._ndp_motifs:
            pi = 0.7 * pi + 0.3 * self._ndp_motifs["pi"]
        self.substrate.plasticity_mask = np.where(self.topology.adjacency, pi, 0.0)
        self.substrate.bias = self.genome.node_bias.copy()
        self.substrate.topology = self.topology
        self._refresh_lr_scale()

    def freeze_structural(self) -> None:
        """Freeze online structural plasticity mid-lifetime (for causal ablation)."""
        self.structural_frozen = True

    def reset_lifetime(self, birth_seed: int = 0) -> None:
        self.rng = np.random.default_rng(birth_seed)
        self.topology = self._base_topology.copy()
        self._ndp_motifs = None
        if self.config.development.enabled and self.ndp_genome is not None:
            ndp = NeuralDevelopmentalProgram(self.config.development, self.ndp_genome)
            self.topology, self._ndp_motifs = ndp.develop(self.topology, self.rng)

        self.substrate.reset_lifetime(self.rng, batch_size=1)
        if self.cms is not None:
            self.cms.reset()
        self.drive_controller.reset()
        self._sync_role_masks()
        self.rule.reset()
        self.last_modulator = 0.0
        if self.structural_controller is not None:
            self.structural_controller.reset()
        if self.config.development.enabled and self.config.development.sa_steps > 0:
            saved_frozen = self.structural_frozen
            self.structural_frozen = True
            sa = SpontaneousActivityPhase(obs_dim=self.config.substrate.sensory_dim)
            sa.run(self, steps=self.config.development.sa_steps, rng=self.rng)
            self.structural_frozen = saved_frozen
            if self.structural_controller is not None:
                self.structural_controller.reset()

    def reset_for_new_episode_keep_memory(self) -> None:
        self.substrate.reset_activations(batch_size=1)
        self.rule.reset()

    def select_and_record(
        self,
        obs: np.ndarray,
        *,
        forced_action: int | None = None,
        allowed_actions: tuple[int, ...] | None = None,
        record_trace: bool = True,
        substeps: int = 2,
    ) -> int:
        """Step neural substrate, record eligibility trace (if enabled), and return discrete action."""
        from temper.substrate.homeostasis import symlog

        obs_arr = np.asarray(obs, dtype=np.float64)
        obs_scaled = symlog(obs_arr) if self.substrate.config.use_symlog else obs_arr

        motor_out = self.substrate.step(obs_arr, rng=self.rng, inject_perturbation=False, substeps=substeps)
        if self.substrate.config.mode == "lif":
            # Read continuous postsynaptic drive on motor nodes to avoid binary LIF spike-reset ties
            motor_out = self.substrate._drive[0, self.topology.motor_idx]
        pre_r = self.substrate.r[0].copy()
        pre_r[self.topology.sensory_idx] = obs_scaled
        if forced_action is not None:
            chosen = int(forced_action)
        elif allowed_actions is not None:
            allowed_list = list(allowed_actions)
            chosen = int(allowed_list[int(np.argmax(motor_out[allowed_list]))])
        else:
            chosen = int(np.argmax(motor_out))

        m_idx = self.topology.motor_idx
        eff = np.full(m_idx.size, -0.8, dtype=np.float64)
        eff[chosen] = 1.0
        self.substrate.r[0, m_idx] = eff
        post_r = self.substrate.r[0].copy()

        if not self.plasticity_frozen and record_trace:
            self.rule.record_activity(pre_r, post_r, self.topology.adjacency)
        return chosen

    def apply_feedback(self, modulator: float, *, salience: float = 0.0) -> None:
        """Apply scalar modulator against current eligibility traces and update cascade + L2 norm."""
        from temper.substrate.homeostasis import l2_normalize_incoming

        if self.plasticity_frozen:
            self.last_modulator = float(modulator)
            return
        mask = self.topology.adjacency
        delta = self.rule.compute_delta(modulator, mask, lr_scale=self.lr_scale)
        event_mask = np.abs(delta) > 1e-12
        forget_boost = 0.40 * abs(float(modulator)) if float(modulator) < -0.5 else 0.0
        self.cascade.apply_update(
            delta,
            active_mask=mask,
            salience=salience,
            event_mask=event_mask,
            forget_boost=forget_boost,
        )
        if self.substrate.config.l2_norm and self.rule.config.normalize_after_update and np.any(event_mask):
            self.cascade.U[..., 0] = l2_normalize_incoming(
                self.cascade.U[..., 0],
                mask,
                gain=self.substrate.config.l2_gain,
                cap_only=True,
            )
        if self.cms is not None:
            updated_blocks = self.cms.step(delta, mask=mask)
            if any(idx > 0 for idx in updated_blocks):
                target_slow = 0.85 * self.cascade.U[..., -1] + 0.15 * self.cms.blocks[-1]
                self.cascade.U[..., -1] = np.where(mask, target_slow, self.cascade.U[..., -1])
            self._refresh_lr_scale()
        if self.structural_controller is not None and not self.structural_frozen:
            distress = 1.0 if float(modulator) < 0.0 else 0.0
            self.structural_controller.observe_step(
                self.topology,
                self.cascade,
                delta.copy(),
                drive_val=distress,
                rng=self.rng,
            )
            self._sync_role_masks()
        if abs(float(modulator)) >= 0.5:
            # Consume eligibility traces upon dopaminergic consolidation/depression so next probe is clean
            self.rule.reset()
        self.last_modulator = float(modulator)

    def act(
        self,
        obs: np.ndarray,
        modulator: float = 0.0,
        *,
        forced_action: int | None = None,
        record_trace: bool = True,
        salience: float = 0.0,
        substeps: int = 2,
    ) -> int:
        """Advance neural state, apply local plasticity, and select discrete action."""
        # If modulator is nonzero, apply it to the trace from the preceding action BEFORE overwriting traces
        if abs(modulator) > 1e-9:
            self.apply_feedback(modulator, salience=salience)
        return self.select_and_record(
            obs,
            forced_action=forced_action,
            record_trace=record_trace,
            substeps=substeps,
        )
