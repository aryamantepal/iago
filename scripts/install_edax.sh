#!/usr/bin/env bash
# Build Edax into third_party/edax and fetch its evaluation weights.
# UNVERIFIED end to end: pin EDAX_REF to the commit you build and record it in HANDOFF.md.
set -euo pipefail
EDAX_REF="${EDAX_REF:-master}"
ARCH="${ARCH:-x64-modern}"   # use ARCH=armv8 (or see src/makefile) on Apple Silicon
DEST=third_party/edax
mkdir -p third_party
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/abulmo/edax-reversi "$DEST"
fi
git -C "$DEST" checkout "$EDAX_REF"
mkdir -p "$DEST/bin"
(cd "$DEST/src" && make build ARCH="$ARCH" COMP=gcc OS=linux)
# The weights ship as a release asset (eval.7z) holding data/eval.dat.
if [ ! -f "$DEST/data/eval.dat" ]; then
  echo "Download eval.7z from https://github.com/abulmo/edax-reversi/releases and unpack it so that"
  echo "  $DEST/data/eval.dat exists, then rerun this script or set IAGO_EDAX to the binary."
fi
ls "$DEST/bin"
echo "Edax commit: $(git -C "$DEST" rev-parse HEAD)"
