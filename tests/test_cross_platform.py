"""Guards for things that work on one PC and break on the other (see CLAUDE.md > Two-PC playbook)."""

import json
import re
import subprocess
import sys

import pytest

import qlab

sys.path.insert(0, str(qlab.ROOT / "tools"))
import check_lock

WINDOWS_BAD_CHARS = set('<>:"|?*\\')
WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {
    f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10)
}
MAX_REL_PATH = 150  # Windows MAX_PATH is 260 including the clone location (e.g. C:\dev\quant-lab)
# Built from parts so this file doesn't match itself.
ABS_USER_PATH = re.compile(
    "(/" + "Users/[^/\\s]+/)|([A-Za-z]:\\\\" + "Users\\\\)|(/" + "home/[^/\\s]+/)"
)


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=qlab.ROOT, capture_output=True, check=True)
    return [p for p in out.stdout.decode().split("\0") if p]


def test_file_names_are_valid_on_windows():
    for path in tracked():
        assert len(path) <= MAX_REL_PATH, f"path too long for Windows: {path}"
        for part in path.split("/"):
            assert not WINDOWS_BAD_CHARS & set(part), f"character not allowed on Windows: {path}"
            assert not any(ord(c) < 32 for c in part), f"control character in name: {path!r}"
            assert not part.endswith((" ", ".")), f"trailing space/dot breaks on Windows: {path}"
            assert part.split(".")[0].lower() not in WINDOWS_RESERVED, f"reserved name: {path}"


def test_no_case_only_collisions():
    seen = {}
    for path in tracked():
        key = path.lower()
        assert key not in seen, f"{path} and {seen[key]} collide on case-insensitive disks"
        seen[key] = path


def test_no_symlinks():
    out = subprocess.run(
        ["git", "ls-files", "-s"], cwd=qlab.ROOT, capture_output=True, text=True, check=True
    ).stdout
    links = [line.split("\t")[-1] for line in out.splitlines() if line.startswith("120000")]
    assert not links, f"symlinks check out as plain text on Windows: {links}"


def test_no_machine_specific_absolute_paths():
    """Absolute home paths break on the other PC and leak the user name into a shared repo."""
    hits = []
    for path in tracked():
        p = qlab.ROOT / path
        if not p.is_file():
            continue
        data = p.read_bytes()
        if b"\0" in data[:8000]:  # binary
            continue
        for n, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if ABS_USER_PATH.search(line):
                hits.append(f"{path}:{n}")
    assert not hits, f"use qlab.ROOT / relative paths instead: {hits[:10]}"


def test_configs_are_ascii():
    """Qlib opens YAML configs without an encoding, so non-ASCII breaks qrun on non-UTF-8 Windows."""
    for path in tracked():
        if path.endswith((".yaml", ".yml")):
            text = (qlab.ROOT / path).read_text(encoding="utf-8")
            bad = sorted({c for c in text if ord(c) > 127})
            assert not bad, f"{path}: non-ASCII characters {bad}"


TEMP_OR_LOCAL = re.compile(
    r"(\.(orig|rej|bak|tmp|swp|log|pyc|pkl|db)$)|(~$)|(^|/)(__pycache__|\.pytest_cache|\.ruff_cache"
    r"|\.ipynb_checkpoints|scratch|data|mlruns|\.venv)/|(^|/)(\.DS_Store|Thumbs\.db|desktop\.ini|\.env)$"
    r"|^experiments/dashboard\.html$"
)


def test_no_temporary_generated_or_local_files_tracked():
    """Only purposeful files belong in git; see CLAUDE.md > 'Temporary files'."""
    bad = [p for p in tracked() if TEMP_OR_LOCAL.search(p)]
    assert not bad, f"remove from git (git rm --cached) and keep local: {bad}"


def test_every_package_has_wheels_for_both_machines():
    assert check_lock.problems() == []


def test_shared_tools_are_python():
    """Shell scripts don't run on both OSes; the Mac-only LightGBM fix is the one exception."""
    scripts = [p for p in tracked() if p.endswith((".sh", ".ps1", ".bat", ".cmd"))]
    assert set(scripts) <= {"tools/fix_lightgbm_macos.sh", ".githooks/pre-commit"}, scripts


@pytest.mark.parametrize("name", list(qlab.load_datasets()))
def test_dataset_manifest_entries(name):
    ds = qlab.load_datasets()[name]
    assert ds["path"].startswith("data/"), "datasets live under data/ (gitignored)"
    assert ds.get("get"), "every dataset needs a command/script that recreates it"
    fp = ds["fingerprint"]
    assert re.fullmatch(r"[0-9a-f]{64}", fp["sha256"]) and fp["files"] > 0
    json.dumps(ds)  # serializable
