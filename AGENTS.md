# Agent instructions

All instructions for AI agents working in this repo are in [CLAUDE.md](CLAUDE.md). Read it first.
Short version: this project is worked on from two PCs (Mac + Windows) synced only via GitHub.
Pull first and read `JOURNAL.md`. Put all research in `studies/<slug>/`, one folder per question,
one config per attempt. Shared code goes in `src/qlab/`; `tools/` is infrastructure only. Log every run
with `tools/run_workflow.py` or `tools/log_runs.py`. Never commit data, MLflow stores or large files.
