# src/train.py
import logging
from typing import Dict, List

import lightgbm as lgb
import numpy as np

from .config import CFG

logger = logging.getLogger(__name__)


def train_horizon_models(
    X: np.ndarray,
    y: np.ndarray,
    seeds: List[int] | None = None,
) -> Dict[str, lgb.Booster]:
    """
    Train ensemble of LightGBM models for a single horizon.
    
    Args:
        X: Feature matrix
        y: Target vector
        seeds: Random seeds for ensemble (default CFG.N_SEEDS values)
    
    Returns:
        Dictionary mapping seed names to trained models
    """
    if seeds is None:
        seeds = list(range(CFG.N_SEEDS))
    
    models = {}
    params = {
        "objective": "mae",
        "learning_rate": CFG.LEARNING_RATE,
        "num_leaves": CFG.NUM_LEAVES,
        "min_child_samples": CFG.MIN_CHILD_SAMPLES,
        "colsample_bytree": CFG.COLSAMPLE_BYTREE,
        "reg_alpha": CFG.REG_ALPHA,
        "reg_lambda": CFG.REG_LAMBDA,
        "verbosity": -1,
    }
    
    for seed in seeds:
        model = lgb.LGBMRegressor(
            **params,
            n_estimators=200,
            random_state=seed,
        )
        model.fit(X, y)
        models[f"mae_{seed}"] = model
        
        # Poisson variant
        params_poisson = params.copy()
        params_poisson["objective"] = "poisson"
        model_poisson = lgb.LGBMRegressor(
            **params_poisson,
            n_estimators=200,
            random_state=seed,
        )
        model_poisson.fit(X, y)
        models[f"poisson_{seed}"] = model_poisson
        
        logger.info(f"Trained models for seed={seed}")
    
    return models


def train_all_horizons(
    s1: np.ndarray,
    s3: np.ndarray,
    s4: np.ndarray,
    s6: np.ndarray,
    route_week_mean: np.ndarray,
    train_origins: np.ndarray,
) -> Dict[int, Dict[str, lgb.Booster]]:
    """
    Train models for all 8 horizons.
    
    Args:
        s1, s3, s4, s6: Status arrays
        route_week_mean: Weekly mean per route
        train_origins: Time indices for training points
    
    Returns:
        Nested dict: horizon -> model_name -> model
    """
    from .features import make_xy
    
    all_models = {}
    
    for h in range(1, CFG.HORIZON + 1):
        X, y = make_xy(
            s1, s3, s4, s6,
            route_week_mean,
            train_origins,
            h,
            CFG.TIME_SLOTS_PER_DAY,
        )
        models = train_horizon_models(X, y)
        all_models[h] = models
        logger.info(f"Completed training for horizon={h}")
    
    return all_models