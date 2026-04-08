# src/postprocess.py
import logging
from typing import List

import numpy as np
from scipy.stats import mstats

logger = logging.getLogger(__name__)


def align_to_sum(arr: np.ndarray, target_sum: float) -> np.ndarray:
    """Scale array to match target sum, preserving non-negativity."""
    arr = np.clip(arr, 0.0, None).astype(np.float64)
    s = arr.sum()
    if s > 0:
        arr *= target_sum / s
    return arr


def final_blend(
    preds_list: List[np.ndarray],
    target_sum: float,
) -> np.ndarray:
    """
    Combine predictions via median + geometric mean, then align to sum.
    
    Args:
        preds_list: List of prediction arrays
        target_sum: Target sum for alignment
    
    Returns:
        Aligned blended predictions
    """
    stack = np.stack(preds_list, axis=0)
    pred_median = np.median(stack, axis=0)
    pred_geom = mstats.gmean(stack + 1.0, axis=0) - 1.0
    
    final_raw = 0.70 * pred_median + 0.30 * pred_geom
    return align_to_sum(final_raw, target_sum)


def apply_integer_magic(preds: np.ndarray, target_sum: float) -> np.ndarray:
    """
    Smart integer quantization preserving total sum.
    
    Args:
        preds: Float predictions
        target_sum: Target integer sum
    
    Returns:
        Integer predictions as float64
    """
    scaled = align_to_sum(preds, target_sum)
    v_int = np.floor(scaled).astype(np.int64)
    fractions = scaled - v_int
    
    missing_items = int(np.round(target_sum)) - int(v_int.sum())
    
    if missing_items > 0:
        idx_to_add = np.argsort(fractions)[-missing_items:]
        v_int[idx_to_add] += 1
    elif missing_items < 0:
        idx_to_sub = np.argsort(fractions)[:(-missing_items)]
        v_int[idx_to_sub] = np.maximum(0, v_int[idx_to_sub] - 1)
    
    logger.info(f"Integer quantization: target={target_sum}, actual={v_int.sum()}")
    return v_int.astype(np.float64)


def postprocess_horizon(
    raw_preds: List[np.ndarray],
    target_sum: float,
) -> np.ndarray:
    """
    Full postprocessing pipeline for a single horizon.
    """
    blended = final_blend(raw_preds, target_sum)
    return apply_integer_magic(blended, target_sum)