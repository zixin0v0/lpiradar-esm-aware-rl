from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = PROJECT_ROOT / "runs"


@dataclass(frozen=True)
class RunPaths:
    root: Path
    models: Path
    plots: Path
    logs: Path
    metrics: Path
    datasets: Path


def resolve_run_name(run_name: str | None = None) -> str:
    if run_name:
        return run_name
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def ensure_run_paths(run_name: str | None = None) -> RunPaths:
    name = resolve_run_name(run_name)
    root = RUNS_DIR / name
    paths = RunPaths(
        root=root,
        models=root / "models",
        plots=root / "plots",
        logs=root / "logs",
        metrics=root / "metrics",
        datasets=root / "datasets",
    )
    for p in (paths.root, paths.models, paths.plots, paths.logs, paths.metrics, paths.datasets):
        p.mkdir(parents=True, exist_ok=True)
    return paths


def latest_run_name() -> str | None:
    if not RUNS_DIR.exists():
        return None
    run_dirs = [p for p in RUNS_DIR.iterdir() if p.is_dir()]
    if not run_dirs:
        return None
    run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return run_dirs[0].name
