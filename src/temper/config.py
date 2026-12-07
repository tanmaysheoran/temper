"""Typed configuration dataclasses with strict validation and JSON/YAML serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(frozen=True)
class SubstrateConfig:
    max_nodes: int = 48
    sensory_dim: int = 16
    motor_dim: int = 2
    modulatory_dim: int = 2
    schema_nodes: int = 8
    mode: Literal["ctrnn", "lif"] = "ctrnn"
    dt: float = 0.2
    tau: float = 1.0
    lif_decay: float = 0.75
    lif_threshold: float = 0.6
    tabula_rasa: bool = True
    init_weight_scale: float = 0.2
    perturb_prob: float = 0.1
    perturb_amp: float = 0.25
    l2_norm: bool = True
    l2_gain: float = 1.2
    use_symlog: bool = True

    def validate(self) -> None:
        min_nodes = self.sensory_dim + self.motor_dim + self.modulatory_dim + self.schema_nodes
        if self.max_nodes < min_nodes:
            raise ValueError(f"max_nodes ({self.max_nodes}) < minimum reserved nodes ({min_nodes})")
        if self.sensory_dim < 1 or self.motor_dim < 1:
            raise ValueError("sensory_dim and motor_dim must be >= 1")
        if self.mode not in ("ctrnn", "lif"):
            raise ValueError(f"Unsupported substrate mode: {self.mode}")
        if not (0.0 < self.dt <= self.tau):
            raise ValueError("Require 0 < dt <= tau")
        if self.init_weight_scale < 0 or self.l2_gain <= 0:
            raise ValueError("Invalid weight scale or l2_gain")


@dataclass(frozen=True)
class CascadeConfig:
    depth: int = 5
    beta: float = 4.0
    c0: float = 1.0
    g0: float = 0.45
    dt: float = 1.0
    forget_rate: float = 0.02
    event_triggered: bool = True
    salience_inject: float = 0.25
    max_bound: float = 2.0

    def validate(self) -> None:
        if self.depth < 1:
            raise ValueError("Cascade depth must be >= 1")
        if self.beta <= 1.0 or self.c0 <= 0.0 or self.g0 < 0.0 or self.dt <= 0.0:
            raise ValueError("Invalid cascade timescales or conductances")
        if self.forget_rate < 0.0 or self.max_bound <= 0.0:
            raise ValueError("forget_rate must be >= 0 and max_bound > 0")


@dataclass(frozen=True)
class PlasticityConfig:
    rule: Literal["error_gated_abcd", "node_perturbation", "bio_rfa", "none"] = "error_gated_abcd"
    trace_decay: float = 0.85
    quiesce_on_positive: bool = False
    clip_update: float = 0.5
    normalize_after_update: bool = True

    def validate(self) -> None:
        if self.rule not in ("error_gated_abcd", "node_perturbation", "bio_rfa", "none"):
            raise ValueError(f"Unsupported plasticity rule: {self.rule}")
        if not (0.0 <= self.trace_decay <= 1.0) or self.clip_update <= 0.0:
            raise ValueError("Invalid trace_decay or clip_update")


@dataclass(frozen=True)
class DevelopmentConfig:
    enabled: bool = False
    embed_dim: int = 8
    hidden_dim: int = 16
    mp_steps: int = 2
    wiring_cost_weight: float = 0.05
    sa_steps: int = 24
    edge_threshold: float = 0.48

    def validate(self) -> None:
        if self.embed_dim < 2 or self.hidden_dim < 4 or self.mp_steps < 1:
            raise ValueError("Invalid NDP dimensions")
        if self.sa_steps < 0 or self.wiring_cost_weight < 0:
            raise ValueError("sa_steps and wiring_cost_weight must be >= 0")


@dataclass(frozen=True)
class StructuralConfig:
    enabled: bool = False
    window: int = 16
    lambda_ci: float = 1.0
    var_threshold: float = 1.2
    min_drive: float = 0.05
    stability_max_var: float = 2.5
    prune_interval: int = 8
    tau_weight: float = 0.04
    tau_mean_delta: float = 0.005
    prune_fraction: float = 0.25
    relay_init_scale: float = 0.05
    exploratory_prob: float = 0.0
    allow_io_edges: bool = True
    max_edits_per_step: int = 2

    def validate(self) -> None:
        if self.window < 4 or self.prune_interval < 1 or self.max_edits_per_step < 1:
            raise ValueError("Invalid structural plasticity window or intervals")
        if self.min_drive < 0.0:
            raise ValueError("min_drive must be >= 0")
        if not (0.0 <= self.prune_fraction <= 1.0) or not (0.0 <= self.exploratory_prob <= 1.0):
            raise ValueError("prune_fraction and exploratory_prob must be in [0, 1]")


@dataclass(frozen=True)
class CMSConfig:
    enabled: bool = False
    chunk_sizes: tuple[int, ...] = (1, 8, 64)
    si_lambda: float = 0.1
    schema_slow_factor: float = 0.1

    def validate(self) -> None:
        if not self.chunk_sizes or any(c < 1 for c in self.chunk_sizes):
            raise ValueError("chunk_sizes must contain positive integers")
        if self.si_lambda < 0 or not (0.0 < self.schema_slow_factor <= 1.0):
            raise ValueError("Invalid si_lambda or schema_slow_factor")


@dataclass(frozen=True)
class EvolutionConfig:
    algo: Literal["openai_es", "cma_es"] = "openai_es"
    population: int = 32
    generations: int = 60
    sigma: float = 0.12
    lr: float = 0.04
    workers: int = 4
    seeds: int = 4

    def validate(self) -> None:
        if self.algo not in ("openai_es", "cma_es"):
            raise ValueError(f"Unsupported evolution algo: {self.algo}")
        if self.population < 4 or self.generations < 1 or self.workers < 1 or self.seeds < 1:
            raise ValueError("Invalid evolution counts")
        if self.sigma <= 0.0 or self.lr <= 0.0:
            raise ValueError("sigma and lr must be positive")


@dataclass(frozen=True)
class RunConfig:
    seed: int = 4042
    substrate: SubstrateConfig = field(default_factory=SubstrateConfig)
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    development: DevelopmentConfig = field(default_factory=DevelopmentConfig)
    structural: StructuralConfig = field(default_factory=StructuralConfig)
    cms: CMSConfig = field(default_factory=CMSConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)

    def validate(self) -> None:
        self.substrate.validate()
        self.cascade.validate()
        self.plasticity.validate()
        self.development.validate()
        self.structural.validate()
        self.cms.validate()
        self.evolution.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        cms_raw = dict(data.get("cms", {}))
        if "chunk_sizes" in cms_raw:
            cms_raw["chunk_sizes"] = tuple(cms_raw["chunk_sizes"])
        cfg = cls(
            seed=int(data.get("seed", 4042)),
            substrate=SubstrateConfig(**data.get("substrate", {})),
            cascade=CascadeConfig(**data.get("cascade", {})),
            plasticity=PlasticityConfig(**data.get("plasticity", {})),
            development=DevelopmentConfig(**data.get("development", {})),
            structural=StructuralConfig(**data.get("structural", {})),
            cms=CMSConfig(**cms_raw),
            evolution=EvolutionConfig(**data.get("evolution", {})),
        )
        cfg.validate()
        return cfg


def save_config(cfg: RunConfig, path: str | Path) -> None:
    cfg.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    else:
        p.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_config(path: str | Path) -> RunConfig:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    return RunConfig.from_dict(data)
