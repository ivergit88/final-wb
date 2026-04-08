# src/features.py
import logging
import numpy as np
from typing import Tuple

logger = logging.getLogger(__name__)

def make_xy(
    s1: np.ndarray,
    s3: np.ndarray,
    s4: np.ndarray,
    s6: np.ndarray,
    route_week_mean: np.ndarray,
    origins: np.ndarray,
    horizon: int,
    time_slots_per_day: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build features and target for a single horizon.
    
    Args:
        s1, s3, s4, s6: Status arrays of shape (n_routes, n_timesteps)
        route_week_mean: Weekly mean per route, shape (n_routes,)
        origins: Time indices for prediction points
        horizon: Prediction horizon in hours (1..8)
        time_slots_per_day: Time slots per day (default 48)
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Target vector (n_samples,)
    """
    n_routes, n_timesteps = s1.shape
    n_samples = len(origins)
    
    # Time features: sin/cos of 48 slots
    slot = (origins + horizon) % time_slots_per_day
    time_features = []
    for period in [time_slots_per_day, time_slots_per_day // 2, time_slots_per_day // 4]:
        time_features.append(np.sin(2 * np.pi * slot / period))
        time_features.append(np.cos(2 * np.pi * slot / period))
    
    # Queue physics features
    queue_features = []
    for lag in [0, 1, 2, 4]:
        idx = origins - lag
        idx_prev = np.maximum(origins - lag - 2, 0)
        
        s1_1h = s1[:, idx] + s1[:, idx - 1]
        s3_1h = s3[:, idx] + s3[:, idx - 1]
        s4_1h = s4[:, idx] + s4[:, idx - 1]
        s6_1h = s6[:, idx] + s6[:, idx - 1]
        
        s1_prev = s1[:, idx_prev] + s1[:, np.maximum(idx_prev - 1, 0)]
        s6_prev = s6[:, idx_prev] + s6[:, np.maximum(idx_prev - 1, 0)]
        
        transit = s6_1h - s1_1h
        transit_prev = s6_prev - s1_prev
        q_cur = s1_1h - s3_1h
        q_prev = s4_1h - s6_1h
        
        accel_transit = transit - transit_prev
        
        denom = route_week_mean[:, None] + 1.0
        rel_transit = transit / denom
        rel_q_cur = q_cur / denom
        
        queue_features.extend([
            transit, transit_prev, accel_transit,
            q_cur, q_prev,
            rel_transit, rel_q_cur,
        ])
    
    # Stack all features
    X = np.column_stack(time_features + queue_features)
    
    # Target: shipment counts at horizon
    y_idx = origins + horizon
    y = s1[:, y_idx].flatten()
    
    logger.debug(f"Built X={X.shape}, y={y.shape} for horizon={horizon}")
    return X, y