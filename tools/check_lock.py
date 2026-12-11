"""Check that every locked package installs from a prebuilt wheel on BOTH machines.

An agent on the Mac can add a package that has Mac wheels but none for Windows; `uv sync` on the
Windows PC would then try to compile it from source and usually fail. This walks uv.lock from
the project root, evaluates platform markers for each target, and reports packages that would
need a source build. Source-only packages are accepted when the wheel uv built locally is pure
Python (e.g. gym), since those build anywhere without a compiler.

    uv run python tools/check_lock.py        # exit 1 if a package lacks a wheel for a target
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from packaging.markers import Marker

ROOT = Path(__file__).resolve().parents[1]
PY = "3.12"

TARGETS = {
    "windows": {
        "env": {
            "sys_platform": "win32",
            "os_name": "nt",
            "platform_system": "Windows",
            "platform_machine": "AMD64",
        },
        "wheel_tags": ("win_amd64",),
    },
    "mac": {
        "env": {
            "sys_platform": "darwin",
            "os_name": "posix",
            "platform_system": "Darwin",
            "platform_machine": "arm64",
        },
        "wheel_tags": ("macosx_",),  # filtered further to arm64 / universal2 below
    },
}
COMMON_ENV = {
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "python_version": PY,
    "python_full_version": f"{PY}.0",
    "platform_release": "",
    "platform_version": "",
    "implementation_version": f"{PY}.0",
    "extra": "",
}


def marker_ok(marker: str | None, target: str) -> bool:
    if not marker:
        return True
    return Marker(marker).evaluate({**COMMON_ENV, **TARGETS[target]["env"]})


def wheel_ok(filename: str, target: str) -> bool:
    name = filename.removesuffix(".whl")
    _, py_tag, abi_tag, plat = name.rsplit("-", 3)
    py_ok = any(
        t in ("py3", "py2.py3") or t == "cp312" or (t.startswith("cp3") and abi_tag == "abi3")
        for t in py_tag.split(".")
    )
    if not py_ok:
        return False
    if plat == "any":
        return True
    plats = plat.split(".")
    if target == "windows":
        return any(p == "win_amd64" for p in plats)
    return any(p.startswith("macosx_") and p.endswith(("arm64", "universal2")) for p in plats)


def built_pure_locally(name: str, version: str) -> bool:
    """A source-only package is fine on every OS if the wheel uv built here is pure Python."""
    import importlib.metadata as md

    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return False
    if dist.version != version:
        return False
    wheel = dist.read_text("WHEEL") or ""
    return "Root-Is-Purelib: true" in wheel and "Tag: py3-none-any" in wheel


def problems(lock_path: Path = ROOT / "uv.lock") -> list[str]:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    pkgs = {p["name"]: p for p in lock["package"]}
    root = next(p for p in lock["package"] if p.get("source", {}).get("editable") == ".")

    def edges(pkg: dict):
        deps = list(pkg.get("dependencies", []))
        for group in pkg.get("dev-dependencies", {}).values():
            deps += group
        return deps

    # needed[name] = set of targets on which the package gets installed
    needed: dict[str, set[str]] = {root["name"]: set(TARGETS)}
    stack = [(root["name"], set(TARGETS), None)]
    while stack:
        name, targets, extras = stack.pop()
        pkg = pkgs[name]
        deps = edges(pkg) if extras is None else []
        for ex in extras or []:
            deps += pkg.get("optional-dependencies", {}).get(ex, [])
        for dep in deps:
            reach = {t for t in targets if marker_ok(dep.get("marker"), t)}
            if not reach:
                continue
            child = dep["name"]
            new = reach - needed.get(child, set())
            if new:
                needed.setdefault(child, set()).update(new)
                stack.append((child, new, None))
            if dep.get("extra"):
                stack.append((child, reach, dep["extra"]))

    out = []
    for name, targets in sorted(needed.items()):
        pkg = pkgs[name]
        if pkg.get("source", {}).get("editable") or pkg.get("source", {}).get("virtual"):
            continue
        wheels = [w["url"].rsplit("/", 1)[-1] for w in pkg.get("wheels", [])]
        if not wheels and pkg.get("sdist") and built_pure_locally(name, pkg.get("version")):
            continue  # source-only but pure Python: builds anywhere without a compiler
        for t in sorted(targets):
            if not any(wheel_ok(w, t) for w in wheels):
                out.append(
                    f"{name} {pkg.get('version')}: no {t} wheel for Python {PY} "
                    "(would be compiled from source there)"
                )
    return out


def main() -> int:
    issues = problems()
    for line in issues:
        print("PROBLEM:", line)
    if not issues:
        print("OK: every locked package has a prebuilt wheel for both windows and mac.")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
