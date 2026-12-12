"""MLflow experiment tracking, with a no-op fallback.

MLflow is a recommended extra rather than a hard requirement, so the pipeline
must still run end to end when it is not installed. Every run is also exported
to CSV/JSON by the training script, so the experiment record never depends on
access to a local tracking database.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

from src import config

TRACKING_URI = f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "CredLens Model Experiments"


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401
        return True
    except ImportError:
        return False


class RunRecorder:
    """Thin wrapper so calling code does not need to know whether MLflow is here."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and mlflow_available()
        self.records: list[dict] = []
        self._current: dict | None = None

    @contextmanager
    def run(self, run_name: str):
        self._current = {"run_name": run_name, "params": {}, "metrics": {},
                         "artifacts": []}
        if self.enabled:
            import mlflow

            mlflow.set_tracking_uri(TRACKING_URI)
            mlflow.set_experiment(EXPERIMENT_NAME)
            with mlflow.start_run(run_name=run_name):
                yield self
        else:
            yield self
        self.records.append(self._current)
        self._current = None

    def log_params(self, params: dict) -> None:
        if self._current is not None:
            self._current["params"].update(
                {k: _stringify(v) for k, v in params.items()}
            )
        if self.enabled:
            import mlflow

            mlflow.log_params({k: _stringify(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict) -> None:
        clean = {k: float(v) for k, v in metrics.items() if _is_number(v)}
        if self._current is not None:
            self._current["metrics"].update(clean)
        if self.enabled:
            import mlflow

            mlflow.log_metrics(clean)

    def log_artifact(self, path) -> None:
        path = Path(path)
        if self._current is not None:
            self._current["artifacts"].append(str(path))
        if self.enabled and path.exists():
            import mlflow

            mlflow.log_artifact(str(path))

    def export(self, path=None) -> Path:
        """Write every run to JSON so the record survives without MLflow."""
        path = Path(path) if path else config.EXPERIMENTS_DIR / "mlflow_runs.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mlflow_enabled": self.enabled,
            "tracking_uri": TRACKING_URI if self.enabled else None,
            "experiment": EXPERIMENT_NAME,
            "runs": self.records,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def _stringify(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.dumps(value, default=str)


def _is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False
