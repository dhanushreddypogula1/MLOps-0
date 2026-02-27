import argparse
import yaml
import pandas as pd
import numpy as np
import json
import logging
import sys
import time
import os


def setup_logger(log_file):
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger


def write_metrics(output_path, payload):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True)
    args = parser.parse_args()

    start_time = time.time()
    version = "unknown"

    logger = setup_logger(args.log_file)
    logger.info("Job started")

    try:
        # Load config
        if not os.path.exists(args.config):
            raise FileNotFoundError("Config file not found")

        with open(args.config, "r") as f:
            config = yaml.safe_load(f)

        if config is None:
            raise ValueError("Config file is empty or invalid YAML")

        required_keys = ["seed", "window", "version"]
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing config key: {key}")

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        if not isinstance(seed, int):
            raise ValueError("Seed must be int")

        if not isinstance(window, int) or window <= 0:
            raise ValueError("Window must be positive integer")

        np.random.seed(seed)

        logger.info(f"Config validated: seed={seed}, window={window}, version={version}")

        # Load dataset
        if not os.path.exists(args.input):
            raise FileNotFoundError("Input CSV file not found")

        df = pd.read_csv(args.input)
        df.columns = df.columns.str.strip().str.lower()

        if df.empty:
            raise ValueError("Input CSV is empty")

        if "close" not in df.columns:
            raise ValueError("Missing required column: close")

        logger.info(f"Rows loaded: {len(df)}")

        # Rolling mean
        logger.info("Computing rolling mean")
        df["rolling_mean"] = df["close"].rolling(window=window).mean()

        # Signal
        logger.info("Generating signal")
        df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)

        valid_signals = df[df["rolling_mean"].notna()]["signal"]

        rows_processed = len(df)
        signal_rate = float(valid_signals.mean())

        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        logger.info(f"Metrics summary: {metrics}")
        logger.info("Job completed successfully")

        write_metrics(args.output, metrics)

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        latency_ms = int((time.time() - start_time) * 1000)

        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(e)
        }

        logger.error(f"Job failed: {str(e)}")
        write_metrics(args.output, error_payload)

        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()