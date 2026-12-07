"""Layer 2: Developmental self-assembly (NDP), spontaneous activity, and SMGrNN structural plasticity."""

from .ndp import NDPGenome, NeuralDevelopmentalProgram
from .spontaneous import SpontaneousActivityPhase
from .structural import VolatilityStructuralPlasticity

__all__ = [
    "NDPGenome",
    "NeuralDevelopmentalProgram",
    "SpontaneousActivityPhase",
    "VolatilityStructuralPlasticity",
]
