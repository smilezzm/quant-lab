# quant-lab

A personal lab for learning quant definitions, strategies and research workflows,
built on [Microsoft Qlib](https://github.com/microsoft/qlib).

## Environment rules

Everything lives in one project-local virtual environment managed by
[uv](https://docs.astral.sh/uv/). Nothing is installed system-wide.

| What | Where | Tracked in git |
|---|---|---|
| Python 3.12 (pinned in `.python-version`) | `~/.local/share/uv/python/` (uv-managed, not system Python) | – |
| Virtual env (prompt name `qlab`) | `.venv/` | no |
| Declared dependencies | `pyproject.toml` | yes |
| Exact resolved versions of every package | `uv.lock` | yes |
| Qlib market data | `data/qlib_data/cn_data/` | no |
| Experiment runs (MLflow) | `mlruns.db`, `mlruns/` | no |

- **Add a package:** `uv add <pkg>` (or `uv add --dev <pkg>` for tools). Never `pip install`.
- **Remove a package:** `uv remove <pkg>`.
- **Run anything:** `uv run <cmd>` always uses `.venv`, e.g. `uv run python foo.py`,
  `uv run jupyter lab`. Or `source .venv/bin/activate` (prompt shows `(qlab)`).
- **Rebuild from scratch:** `rm -rf .venv && uv sync && ./scripts/fix_lightgbm_macos.sh`.
  `uv.lock` guarantees identical versions.

## First-time setup (on a new machine)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv to ~/.local/bin
uv sync                                             # Python 3.12 + all packages into .venv
./scripts/fix_lightgbm_macos.sh                     # macOS only, see below
uv run python -m qlib.cli.data qlib_data --target_dir ./data/qlib_data/cn_data --region cn --interval 1d --delete_zip_file True
uv run python scripts/check_env.py                  # should end with "OK"
```

### macOS + LightGBM

LightGBM's macOS wheel needs the OpenMP runtime (`libomp`), which macOS doesn't ship.
Instead of installing Homebrew, `scripts/fix_lightgbm_macos.sh` points LightGBM at the
copy bundled inside scikit-learn's wheel (all within `.venv`). Re-run it whenever `uv sync`
reinstalls lightgbm; the check script will fail with `Library not loaded: @rpath/libomp.dylib`
if you forget. (Alternative: `brew install libomp`, which makes the script unnecessary.)

## Data

`qlib_data_cn_1d` is Qlib's official China A-share daily dataset (CSI300/CSI500, prices,
volume, adjustment factors), sourced from Yahoo Finance. It covers **1999-11 → 2020-09** and is
meant for learning and research, not live trading.

## Running a workflow

```bash
uv run qrun workflows/lgbm_alpha158_csi300.yaml
```

Alpha158 factors → LightGBM → TopK-Dropout backtest on CSI300 (2017–2020 test). Reference run
on this machine: IC 0.046, Rank ICIR 0.40, excess annual return after costs 10.6%,
information ratio 1.19, max drawdown −10%.

Browse runs: `uv run mlflow ui --backend-store-uri sqlite:///mlruns.db`

## Layout

```
notebooks/   learning notebooks
scripts/     env check + setup helpers
workflows/   qrun YAML configs
```
