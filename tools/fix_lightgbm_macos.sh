#!/bin/sh
# LightGBM's macOS wheel links against libomp (OpenMP) but doesn't ship it,
# expecting Homebrew's copy. scikit-learn's wheel bundles libomp, so we add an
# rpath from lib_lightgbm.dylib to sklearn/.dylibs. Everything stays inside .venv.
# Idempotent: safe to re-run. Re-run after `uv sync` reinstalls lightgbm. Run from anywhere: ./tools/fix_lightgbm_macos.sh
set -eu
cd "$(dirname "$0")/.."
[ "$(uname)" = "Darwin" ] || { echo "Not macOS, nothing to do."; exit 0; }

SITE=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
LIB="$SITE/lightgbm/lib/lib_lightgbm.dylib"
OMP="$SITE/sklearn/.dylibs/libomp.dylib"
RPATH="@loader_path/../../sklearn/.dylibs"

[ -f "$LIB" ] || { echo "lightgbm not installed"; exit 1; }
[ -f "$OMP" ] || { echo "scikit-learn's libomp not found (uv add scikit-learn)"; exit 1; }

if otool -l "$LIB" | grep -q "$RPATH"; then
  echo "rpath already present."
else
  install_name_tool -add_rpath "$RPATH" "$LIB"
  codesign --force --sign - "$LIB"   # arm64 requires a valid (ad-hoc) signature
  echo "Added rpath -> sklearn/.dylibs"
fi
.venv/bin/python -c "import lightgbm; print('lightgbm', lightgbm.__version__, 'loads OK')"
