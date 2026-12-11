# Studies

One folder per research question or learning topic. Everything for that question lives inside
it: its configs (one per attempt), notebooks, scripts, notes and conclusions.

```
studies/<study-slug>/
  README.md              question, status, attempts table, conclusions (front matter is parsed)
  configs/<variant>.yaml one qrun config per attempt
  notebooks/NN-topic.ipynb
  scripts/*.py
```

- **New study:** `uv run python tools/new_study.py <study-slug> --question "..."`
  (optionally `--from studies/<other>/configs/<variant>.yaml` to start from an existing config).
- **New attempt in a study:** copy a config to `configs/<new-variant>.yaml` and change it. Never
  edit a config that already has logged runs.
- **Naming:** kebab-case slugs, no numbers in folder names (both PCs can create studies without
  colliding). Concept-learning studies start with `learn-` (e.g. `learn-returns-and-risk`).
- **Dead ends** are kept: set `status: abandoned` and write why under Conclusions.
- **Index and results:** the dashboard [`experiments/README.md`](../experiments/README.md) lists
  every study with its status and runs. It's generated, so there's no hand-kept index to conflict on.
- `_template/` is the skeleton `new_study.py` copies.
