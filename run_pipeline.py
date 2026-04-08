# run_pipeline.py
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG
from src.features import make_xy
from src.train import train_all_horizons
from src.ensembling import adaptive_blend
from src.postprocess import postprocess_horizon

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_data(train_path: str, test_path: str) -> tuple:
    """Load train and test parquet files."""
    logger.info(f"Loading train from {train_path}")
    train_df = pd.read_parquet(train_path)
    
    logger.info(f"Loading test from {test_path}")
    test_df = pd.read_parquet(test_path)
    
    return train_df, test_df


def extract_status_arrays(df: pd.DataFrame) -> tuple:
    """Extract status arrays from dataframe."""
    # Assuming columns: route_id, timestep, s1, s3, s4, s6
    routes = df["route_id"].unique()
    n_routes = len(routes)
    n_timesteps = df["timestep"].nunique()
    
    s1 = np.zeros((n_routes, n_timesteps), dtype=np.float64)
    s3 = np.zeros((n_routes, n_timesteps), dtype=np.float64)
    s4 = np.zeros((n_routes, n_timesteps), dtype=np.float64)
    s6 = np.zeros((n_routes, n_timesteps), dtype=np.float64)
    
    for i, route in enumerate(routes):
        route_data = df[df["route_id"] == route].sort_values("timestep")
        s1[i] = route_data["s1"].values
        s3[i] = route_data["s3"].values
        s4[i] = route_data["s4"].values
        s6[i] = route_data["s6"].values
    
    # Compute weekly mean per route
    route_week_mean = s1.mean(axis=1)
    
    return s1, s3, s4, s6, route_week_mean


def get_train_origins(s1: np.ndarray) -> np.ndarray:
    """Get training origins (last 21 days, excluding last 8 hours)."""
    n_timesteps = s1.shape[1]
    train_start = max(0, n_timesteps - CFG.TRAIN_DAYS * CFG.TIME_SLOTS_PER_DAY - CFG.HORIZON)
    train_end = n_timesteps - CFG.HORIZON
    return np.arange(train_start, train_end)


def get_test_origins(s1: np.ndarray) -> np.ndarray:
    """Get test origins (last timestep)."""
    return np.array([s1.shape[1] - 1])


def predict(
    models: dict,
    s1: np.ndarray,
    s3: np.ndarray,
    s4: np.ndarray,
    s6: np.ndarray,
    route_week_mean: np.ndarray,
    origins: np.ndarray,
) -> dict:
    """Generate predictions for all horizons."""
    predictions = {}
    
    for h in range(1, CFG.HORIZON + 1):
        X, _ = make_xy(
            s1, s3, s4, s6,
            route_week_mean,
            origins,
            h,
            CFG.TIME_SLOTS_PER_DAY,
        )
        
        raw_preds = []
        for name, model in models[h].items():
            pred = model.predict(X)
            raw_preds.append(pred)
        
        # Adaptive blending
        blended = adaptive_blend(raw_preds, window_size=CFG.LOCAL_VAR_WINDOW)
        
        # Get target sum from historical data (simplified)
        target_sum = s1[:, origins + h].sum()
        
        # Postprocess to integers
        final_preds = postprocess_horizon(raw_preds, target_sum)
        predictions[h] = final_preds
        
        logger.info(f"Predicted horizon {h}: mean={final_preds.mean():.2f}")
    
    return predictions


def create_submission(predictions: dict, test_df: pd.DataFrame) -> pd.DataFrame:
    """Create submission dataframe."""
    routes = test_df["route_id"].unique()
    submission_rows = []
    
    for h, preds in predictions.items():
        for i, route in enumerate(routes):
            submission_rows.append({
                "route_id": route,
                "horizon": h,
                "prediction": preds[i],
            })
    
    submission = pd.DataFrame(submission_rows)
    return submission


def main():
    parser = argparse.ArgumentParser(description="Logistics Shipment Forecasting Pipeline")
    parser.add_argument("--train", required=True, help="Path to train parquet")
    parser.add_argument("--test", required=True, help="Path to test parquet")
    parser.add_argument("--output", default="submission.csv", help="Output path")
    args = parser.parse_args()
    
    # Load data
    train_df, test_df = load_data(args.train, args.test)
    
    # Extract status arrays from train
    s1, s3, s4, s6, route_week_mean = extract_status_arrays(train_df)
    
    # Get train origins
    train_origins = get_train_origins(s1)
    logger.info(f"Training samples: {len(train_origins)}")
    
    # Train models
    logger.info("Starting training...")
    models = train_all_horizons(s1, s3, s4, s6, route_week_mean, train_origins)
    
    # Get test origins
    test_origins = get_test_origins(s1)
    
    # Predict
    logger.info("Starting prediction...")
    predictions = predict(models, s1, s3, s4, s6, route_week_mean, test_origins)
    
    # Create submission
    submission = create_submission(predictions, test_df)
    submission.to_csv(args.output, index=False)
    logger.info(f"Submission saved to {args.output}")


if __name__ == "__main__":
    main()