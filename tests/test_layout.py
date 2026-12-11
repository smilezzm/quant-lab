"""Guards for the project layout conventions (see CLAUDE.md > 'Where things go')."""

import json
import sys
from pathlib import Path

import pytest

import qlab

sys.path.insert(0, str(qlab.ROOT / "tools"))
import log_runs


def test_root_points_at_this_checkout():
    assert (qlab.ROOT / "pyproject.toml").exists()
    assert qlab.ROOT == Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("studies/momentum-test/configs/v2-longer.yaml", ("momentum-test", "v2-longer")),
        ("studies/momentum-test/notes.yaml", None),
        ("workflows/foo.yaml", None),
        ("studies/momentum-test/configs/sub/x.yaml", None),
    ],
)
def test_study_from_config(path, expected):
    assert qlab.study_from_config(path) == expected


def test_slug_rules():
    assert qlab.check_slug("learn-returns-and-risk")
    for bad in ("Momentum", "two_words", "-x", "x-", "a--b"):
        with pytest.raises(ValueError):
            qlab.check_slug(bad)


def test_file_run_precedence():
    cfg = "studies/abc/configs/fast.yaml"
    assert log_runs.file_run("workflow", "mlflow_recorder", cfg) == ("abc", "fast")
    assert log_runs.file_run("my-study", "try-3", None) == ("my-study", "try-3")
    assert log_runs.file_run("my-study", "mlflow_recorder", None) == ("my-study", "run")
    assert log_runs.file_run("workflow", None, "workflows/Old_Cfg.yaml") == ("unsorted", "old-cfg")


def test_every_study_has_valid_front_matter():
    for d in qlab.STUDIES_DIR.iterdir():
        if d.is_dir() and not d.name.startswith(("_", ".")):
            qlab.check_slug(d.name)
            meta = qlab.study_meta(d.name)
            assert meta.get("status") in {"active", "paused", "done", "abandoned"}, d.name
            assert meta.get("question"), d.name


def test_run_records_are_filed_and_named_consistently():
    for p in (qlab.ROOT / "experiments" / "runs").glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        assert p.stem == log_runs.run_stem(r), p.name
        assert r["study"] != "unsorted", f"{p.name}: file this run into a study"
        if r.get("curve_file"):
            assert (p.parent / r["curve_file"]).exists(), p.name
