"""Shared helpers for quant-lab. Installed into the venv by `uv sync`; `import qlab` works from
any folder (tools, study scripts, notebooks) without sys.path tricks.

Put code here once two or more studies need it. Study-specific code stays in its study folder.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "qlib_data" / "cn_data"
STUDIES_DIR = ROOT / "studies"
MLFLOW_DB = ROOT / "mlruns.db"
MLFLOW_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

#: kebab-case: lowercase letters/digits, words joined by "-" (e.g. "momentum-reversal").
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
#: MLflow experiment names that don't name a study (qrun / Qlib defaults).
DEFAULT_EXPERIMENTS = {"workflow", "Default", "Experiment", "unsorted"}


def init(
    study: str | None = None, region: str = "cn", provider_uri: str | Path | None = None, **kwargs
) -> None:
    """qlib.init with this project's data and the shared MLflow DB, from any working directory.

    In a notebook or script, then record runs under the study so tools/log_runs.py files them:

        import qlab; from qlib.workflow import R
        qlab.init()
        with R.start(experiment_name="<study-slug>", recorder_name="<variant>"):
            ...
    """
    import qlib

    if study is not None:
        check_slug(study)
    qlib.init(
        provider_uri=str(provider_uri or DATA_DIR),
        region=region,
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": MLFLOW_URI, "default_exp_name": study or "unsorted"},
        },
        **kwargs,
    )


def check_slug(name: str) -> str:
    if not SLUG_RE.match(name):
        raise ValueError(f"{name!r} is not kebab-case (e.g. 'alpha158-feature-ablation')")
    return name


def study_from_config(path: str | Path) -> tuple[str, str] | None:
    """`studies/<study>/configs/<variant>.yaml` -> (study, variant); anything else -> None."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        parts = p.resolve().relative_to(STUDIES_DIR.resolve()).parts
    except ValueError:
        return None
    if len(parts) == 3 and parts[1] == "configs" and p.suffix in (".yaml", ".yml"):
        return parts[0], p.stem
    return None


def study_meta(study: str) -> dict:
    """Front matter of studies/<study>/README.md (title, status, question, ...)."""
    readme = STUDIES_DIR / study / "README.md"
    if not readme.exists():
        return {}
    text = readme.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if not m:
        return {}
    import yaml

    return yaml.safe_load(m.group(1)) or {}


# --------------------------------------------------------------------------- datasets

DATASETS_FILE = ROOT / "datasets.json"
#: OS / tool clutter that must not change a fingerprint (Finder, Explorer, Qlib disk caches).
_IGNORED_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
_IGNORED_DIRS = {"features_cache", "dataset_cache", "__pycache__"}


def load_datasets() -> dict:
    import json

    if not DATASETS_FILE.exists():
        return {}
    return json.loads(DATASETS_FILE.read_text(encoding="utf-8"))


def fingerprint(path: str | Path) -> dict:
    """Content fingerprint of a data folder, identical on Mac and Windows for identical bytes.

    sha256 over (posix relative path, size, bytes) of every file in sorted order, plus a
    human-readable summary for Qlib bundles (calendar range, instrument count).
    """
    import hashlib

    base = Path(path)
    if not base.is_absolute():
        base = ROOT / base
    files = sorted(
        p
        for p in base.rglob("*")
        if p.is_file()
        and p.name not in _IGNORED_NAMES
        and not p.name.startswith("._")
        and not _IGNORED_DIRS.intersection(p.relative_to(base).parts)
    )
    h = hashlib.sha256()
    total = 0
    for p in files:
        rel = p.relative_to(base).as_posix()
        size = p.stat().st_size
        total += size
        h.update(f"{rel}\0{size}\0".encode())
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    out = {"sha256": h.hexdigest(), "files": len(files), "bytes": total}
    cal = base / "calendars" / "day.txt"
    if cal.exists():
        days = cal.read_text(encoding="utf-8").split()
        out["calendar"] = [days[0], days[-1]] if days else []
        out["trading_days"] = len(days)
        inst = base / "instruments" / "all.txt"
        if inst.exists():
            out["instruments_all"] = sum(1 for line in inst.open(encoding="utf-8") if line.strip())
    return out
