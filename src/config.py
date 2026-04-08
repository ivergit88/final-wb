# src/config.py
from dataclasses import dataclass
from typing import Final

@dataclass
class Config:
    HORIZON: Final[int] = 8
    TIME_SLOTS_PER_DAY: Final[int] = 48
    LAGS: Final[list[int]] = [0, 1, 2, 4]
    TRAIN_DAYS: Final[int] = 21
    N_SEEDS: Final[int] = 5
    LOCAL_VAR_WINDOW: Final[int] = 50
    
    # LightGBM hyperparameters
    LEARNING_RATE: Final[float] = 0.025
    NUM_LEAVES: Final[int] = 63
    MIN_CHILD_SAMPLES: Final[int] = 45
    COLSAMPLE_BYTREE: Final[float] = 0.78
    REG_ALPHA: Final[float] = 0.1
    REG_LAMBDA: Final[float] = 1.2

CFG = Config()