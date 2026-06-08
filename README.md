# T0 ML/MLOps Engineering Internship Task

Minimal deterministic batch job that reads OHLCV data, computes a rolling mean on `close`, generates binary signals, and writes machine-readable metrics plus logs.

## Behavior

The rolling mean uses `window` from `config.yaml` with `min_periods=window`. The first `window - 1` rows therefore have `NaN` rolling means. Their signals are set to `0` because `close > NaN` evaluates to false.

## Local Execution

```bash
pip install -r requirements.txt

python run.py \
--input data.csv \
--config config.yaml \
--output metrics.json \
--log-file run.log
```

## Docker Execution

```bash
docker build -t mlops-task .

docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, runs the required command, writes `metrics.json` and `run.log`, and prints the metrics JSON to stdout.

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.499,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```
