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
