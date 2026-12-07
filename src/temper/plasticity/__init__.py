"""Layer 1: Local plasticity rules, Benna-Fusi cascades, and PyTorch differentiable memory."""

from .cascade import BennaFusiCascade
from .differentiable import DifferentiablePlasticLayer, TitansSurpriseMemory
from .rules import (
    BioRandomFeedbackRule,
    ErrorGatedABCDParams,
    ErrorGatedABCDRule,
    NodePerturbationRule,
    apply_plastic_step,
)

__all__ = [
    "BennaFusiCascade",
    "BioRandomFeedbackRule",
    "DifferentiablePlasticLayer",
    "ErrorGatedABCDParams",
    "ErrorGatedABCDRule",
    "NodePerturbationRule",
    "TitansSurpriseMemory",
    "apply_plastic_step",
]
