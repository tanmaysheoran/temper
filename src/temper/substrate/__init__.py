"""Layer 0: Vectorized masked neural substrate, topology invariants, and homeostasis."""

from .dynamics import NeuralSubstrate, benchmark_substrate_vs_scalar
from .graph import GraphTopology, NodeRole, has_io_paths, make_default_topology
from .homeostasis import RunningPercentileNormalizer, l2_normalize_incoming, oja_decay, symlog, symexp

__all__ = [
    "GraphTopology",
    "NeuralSubstrate",
    "NodeRole",
    "RunningPercentileNormalizer",
    "benchmark_substrate_vs_scalar",
    "has_io_paths",
    "l2_normalize_incoming",
    "make_default_topology",
    "oja_decay",
    "symexp",
    "symlog",
]
