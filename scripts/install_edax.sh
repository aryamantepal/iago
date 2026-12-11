#!/usr/bin/env bash
# Build Edax into third_party/edax/bin and unpack its evaluation weights next to it.
# Verified on Linux x86-64. On Apple Silicon: ARCH=armv8.5-a OS=osx (not armv8-5a, which clang
# rejects, though Edax's README uses it); ARCH=armv8-a if that fails. COMP is ignored: the
# Makefile uses $CC, and cc means clang.
# third_party/ is gitignored: Edax is GPL-3 and is run as a separate process, never vendored.
set -euo pipefail
EDAX_REF="${EDAX_REF:-786421f355219ade872ce7285c1cab1eaf67836a}"  # 2026-10-13
EVAL_URL="${EVAL_URL:-https://github.com/abulmo/edax-reversi/releases/download/v4.4/eval.7z}"
ARCH="${ARCH:-x86-64-v3}"
COMP="${COMP:-gcc}"
OS="${OS:-$(uname -s | tr '[:upper:]' '[:lower:]' | sed 's/darwin/osx/')}"
DEST=third_party/edax
PY="${PY:-.venv/bin/python}"

mkdir -p third_party
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/abulmo/edax-reversi "$DEST"
fi
git -C "$DEST" fetch -q origin "$EDAX_REF" 2>/dev/null || true
git -C "$DEST" checkout -q "$EDAX_REF"
mkdir -p "$DEST/bin"
(cd "$DEST/src" && make build ARCH="$ARCH" COMP="$COMP" OS="$OS")

if [ ! -f "$DEST/bin/data/eval.dat" ]; then
  curl -sSL -o "$DEST/bin/eval.7z" "$EVAL_URL"
  if command -v 7z >/dev/null; then
    (cd "$DEST/bin" && 7z x -y eval.7z >/dev/null)
  else
    "$PY" -m pip show py7zr >/dev/null 2>&1 || uv pip install -q py7zr
    "$PY" -c "import py7zr,sys; py7zr.SevenZipFile(sys.argv[1]).extractall(sys.argv[2])" "$DEST/bin/eval.7z" "$DEST/bin"
  fi
fi
test -f "$DEST/bin/data/eval.dat"
ls "$DEST/bin"
echo "Edax commit: $(git -C "$DEST" rev-parse HEAD)"
