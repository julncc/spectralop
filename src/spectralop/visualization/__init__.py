"""Optional inspection of shearlet coverage and recorded training losses."""

from .loss_curves import plot_training_losses
from .shearlets import plot_shearlet_bank

__all__ = ["plot_shearlet_bank", "plot_training_losses"]
