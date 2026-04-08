# src/ensembling.py
import logging
from typing import Tuple

import numpy as np

from .config import CFG

logger = logging.getLogger(__name__)


def compute_local_variance(
    arrays: list[np.ndarray],
    window_size: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute local variance across model predictions.
    
    Args:
        arrays: List of prediction arrays (n_models, n_samples)
        window_size: Window size for local variance calculation
    
    Returns:
        local_var: Local variance per sample
        stack: Stacked predictions (n_models, n_samples)
    """
    stack = np.stack(arrays, axis=0)
    n_points = stack.shape[1]
    local_var = np.zeros(n_points, dtype=np.float64)
    
    for i in range(n_points):
        start = max(0, i - window_size // 2)
        end = min(n_points, i + window_size // 2)
        local_var[i] = np.var(stack[:, start:end], axis=0).mean()
    
    logger.debug(f"Computed local variance: mean={local_var.mean():.4f}")
    return local_var, stack


def adaptive_blend(
    arrays: list[np.ndarray],
    conservative_idx: int = 0,
    window_size: int = 50,
) -> np.ndarray:
    """
    Blend predictions based on local variance.
    Higher variance -> more weight to conservative model.
    
    Args:
        arrays: List of prediction arrays
        conservative_idx: Index of conservative model in arrays
        window_size: Window size for local variance
    
    Returns:
        Blended predictions
    """
    local_var, stack = compute_local_variance(arrays, window_size)
    
    # Normalize variance to [0, 1]
    var_max = local_var.max()
    if var_max > 0:
        var_norm = local_var / var_max
    else:
        var_norm = np.zeros_like(local_var)
    
    # Weights: more conservative when variance is high
    n_models = len(arrays)
    weights = np.ones((n_models, len(local_var))) / n_models
    weights[conservative_idx] += var_norm * 0.5
    
    # Normalize weights per point
    weights = weights / weights.sum(axis=0, keepdims=True)
    
    blended = (stack * weights[:, None, :]).sum(axis=0)
    return blended