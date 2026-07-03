"""
Shared MLflow helpers — every training script uses these so tracking is
identical across all 3 models and all devs.

Tracking server:
  - Set env var MLFLOW_TRACKING_URI to the central server (SageMaker managed
    MLflow ARN, or http://<ec2>:5000).
  - If unset, falls back to a LOCAL ./mlruns folder so you can test in Colab
    with NO server. Same code, just runs locally until the real server is up.
"""

import os
import subprocess
import mlflow


def start_tracking(experiment_name: str):
    """Point MLflow at the central server (or local fallback) + pick experiment."""
    uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")  # local fallback
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    print(f"[mlflow] tracking → {uri}   experiment → {experiment_name}")


def _sh(cmd: str) -> str:
    try:
        return subprocess.getoutput(cmd).strip()
    except Exception:
        return "unknown"


def log_lineage(cfg: dict):
    """Stamp WHO + WHAT CODE + WHAT DATA on the run. Call right after start_run."""
    mlflow.set_tags({
        "dev":             os.getenv("DEV_NAME", "unknown"),
        "git_commit":      _sh("git rev-parse HEAD"),
        "git_branch":      _sh("git rev-parse --abbrev-ref HEAD"),
        "git_dirty":       str(_sh("git status --porcelain") != ""),
        "dataset_version": _sh("dvc status -c") or "no-dvc",
        "notes":           cfg.get("notes", ""),
    })
    mlflow.log_params(cfg.get("hyperparams", {}))
