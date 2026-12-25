"""MLflow-compatible experiment tracker with local JSONL history fallback."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.src.data.config import REPORTS_DIR

HISTORY_FILE = REPORTS_DIR / "experiment_history.jsonl"


def log_experiment_run(
    *,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    history_file: Path = HISTORY_FILE,
) -> dict[str, Any]:
    """Log run to MLflow when installed, and ALWAYS append to local JSONL history for UI charts."""
    run_id = uuid.uuid4().hex[:16]
    tracker_backend = "local_jsonl"

    try:
        import mlflow  # type: ignore

        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            for k, v in params.items():
                mlflow.log_param(k, str(v)[:250])
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, float(v))
            if tags:
                mlflow.set_tags(tags)
        tracker_backend = "mlflow"
    except ImportError:
        pass
    except Exception:
        tracker_backend = "local_jsonl_fallback"

    record = {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "run_name": run_name,
        "tracker_backend": tracker_backend,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "metrics": {k: round(float(v), 5) for k, v in metrics.items() if isinstance(v, (int, float))},
        "tags": tags or {},
    }
    history_file.parent.mkdir(parents=True, exist_ok=True)
    with history_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def load_experiment_history(history_file: Path = HISTORY_FILE, limit: int = 50) -> list[dict[str, Any]]:
    if not history_file.exists():
        return []
    lines = [ln.strip() for ln in history_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    parsed = [json.loads(ln) for ln in lines[-limit:]]
    return list(reversed(parsed))
