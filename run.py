#!/usr/bin/env python3
"""Minimal deterministic MLOps-style batch job for rolling-mean signals.

Rolling behavior: pandas computes rolling_mean with min_periods=window, so the
first window-1 rows have NaN rolling means. Their signals are set to 0 because
close > NaN evaluates to False.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rolling-mean signal batch job.")
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV file.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--output", required=True, help="Path to metrics JSON output.")
    parser.add_argument("--log-file", required=True, help="Path to log file output.")
    return parser.parse_args()


def setup_logging(log_file: str) -> None:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True) if Path(log_file).parent != Path(".") else None
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )


def write_metrics(path: str, metrics: Dict[str, Any]) -> None:
    output_path = Path(path)
    if output_path.parent != Path("."):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def load_config(path: str) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise ValueError(f"Config file does not exist: {path}")
    if not config_path.is_file():
        raise ValueError(f"Config path is not a file: {path}")

    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML config: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Config file is not readable: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure: expected a YAML mapping")

    required = {"seed", "window", "version"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"Invalid config structure: missing keys {missing}")

    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Invalid config: seed must be an integer")
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        raise ValueError("Invalid config: window must be a positive integer")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Invalid config: version must be a non-empty string")

    return {"seed": seed, "window": window, "version": version}


def load_dataset(path: str) -> pd.DataFrame:
    input_path = Path(path)
    if not input_path.exists():
        raise ValueError(f"Input file does not exist: {path}")
    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    try:
        data = pd.read_csv(input_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Input CSV is empty") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Invalid CSV format: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Input file is not readable: {exc}") from exc

    if data.empty:
        raise ValueError("Input CSV is empty")
    if "close" not in data.columns:
        raise ValueError("Input CSV is missing required column: close")

    try:
        data["close"] = pd.to_numeric(data["close"], errors="raise")
    except Exception as exc:
        raise ValueError(f"Input close column must be numeric: {exc}") from exc

    return data


def error_version(config_path: str) -> str:
    try:
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        if isinstance(config, dict) and isinstance(config.get("version"), str):
            return config["version"]
    except Exception:
        pass
    return "unknown"


def main() -> int:
    args = parse_args()
    setup_logging(args.log_file)
    start = time.perf_counter()
    logging.info("Job start timestamp=%s", datetime.now(timezone.utc).isoformat())

    try:
        logging.info("Loading config path=%s", args.config)
        config = load_config(args.config)
        logging.info("Config loaded")
        logging.info("Config validated")
        logging.info("Seed=%s", config["seed"])
        logging.info("Window=%s", config["window"])
        logging.info("Version=%s", config["version"])
        np.random.seed(config["seed"])

        logging.info("Loading dataset path=%s", args.input)
        data = load_dataset(args.input)
        logging.info("Rows loaded=%s", len(data))

        logging.info("Computing rolling mean using window=%s min_periods=%s", config["window"], config["window"])
        rolling_mean = data["close"].rolling(window=config["window"], min_periods=config["window"]).mean()

        logging.info("Generating signal; first window-1 NaN rolling means produce signal=0")
        signal = (data["close"] > rolling_mean).astype(int)

        latency_ms = int(round((time.perf_counter() - start) * 1000))
        metrics = {
            "version": config["version"],
            "rows_processed": int(len(data)),
            "metric": "signal_rate",
            "value": round(float(signal.mean()), 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }
        logging.info("Metrics summary=%s", json.dumps(metrics, sort_keys=True))
        write_metrics(args.output, metrics)
        print(json.dumps(metrics, indent=2))
        logging.info("Job end")
        logging.info("Final status=success")
        return 0

    except Exception as exc:
        latency_ms = int(round((time.perf_counter() - start) * 1000))
        version = error_version(args.config)
        metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
            "latency_ms": latency_ms,
        }
        logging.exception("Job failed: %s", exc)
        write_metrics(args.output, metrics)
        print(json.dumps(metrics, indent=2))
        logging.info("Job end")
        logging.info("Final status=error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
