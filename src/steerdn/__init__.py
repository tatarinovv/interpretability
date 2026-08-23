"""steerdn -- cheap denoising for activation steering in language models."""

__version__ = "0.1.0"

from .denoisers import (DenoiserConfig, ResidualMLPDenoiser, apply_denoiser, build_denoiser,
                        load_denoiser, save_denoiser)
from .model import HookedLM, sae_id_for_layer
from .steering import SteeringSpec, make_intervention, method_grid
from .train import TrainConfig, train_l2, train_lm_constrained
from .vectors import SteeringVector, split_features

__all__ = [
    "HookedLM", "sae_id_for_layer",
    "SteeringSpec", "make_intervention", "method_grid",
    "DenoiserConfig", "ResidualMLPDenoiser", "build_denoiser", "apply_denoiser",
    "save_denoiser", "load_denoiser",
    "TrainConfig", "train_l2", "train_lm_constrained",
    "SteeringVector", "split_features",
]
