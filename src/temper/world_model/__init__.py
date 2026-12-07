"""Layer 4: Homeostatic drive reduction and ICM controllable predictive curiosity."""

from .curiosity import IntrinsicCuriosityModule
from .drive import HomeostaticDriveController

__all__ = ["HomeostaticDriveController", "IntrinsicCuriosityModule"]
