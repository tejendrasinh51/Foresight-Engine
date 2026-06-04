import argparse
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.training.trainer import Trainer
from src.utils.config import setup_logging
import logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train time series forecasting models")
    parser.add_argument(
        "--config",
        type=str,
        default="config/base.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Forecast horizon",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Enable MLflow tracking",
    )
    args = parser.parse_args()

    setup_logging()
    logger.info(f"Starting training with config: {args.config}")

    trainer = Trainer.from_config(args.config)
    results = trainer.run(horizon=args.horizon)

    logger.info("Training complete. Results:")
    for name, metrics in results.items():
        if "error" in metrics:
            logger.error(f"  {name}: {metrics['error']}")
        else:
            logger.info(
                f"  {name}: RMSE={metrics['rmse']:.4f}, "
                f"MAE={metrics['mae']:.4f}, "
                f"SMAPE={metrics['smape']:.2f}%"
            )


if __name__ == "__main__":
    main()
