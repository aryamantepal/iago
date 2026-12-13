"""Shards -> one compact ``.npz`` for training: ``iago pack``.

    iago pack 'data/edax/final/*.jsonl.gz' --out data/edax/final/packed.npz

Parsing JSON at train time is slow and memory-hungry, so the positions are packed once into
arrays, about 30 bytes a position:

- ``me``, ``opp``, ``legal``: ``uint64`` bitboards from the side to move's view
- ``move``: ``int8`` square 0..63 (Edax's move)
- ``score``: ``float16`` Edax's eval in discs, NaN when the line has none
- ``exact``: ``uint8`` 1 for an exact endgame solve
- ``phase``: ``uint8`` 0 for 40+ empties, 1 for 20-39, 2 for under 20 (see ``dataset.phase``)
- ``split``: ``uint8`` 0 train, 1 held out (files whose name starts with ``heldout``)

``iago train`` reads the file and expands the bitboards to the network's input planes per
batch, on the device (:func:`planes_torch`). :func:`planes_numpy` is the same expansion in
numpy, and both equal :func:`iago.encode.encode`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from .board import Position, parse_sq
from .dataset import iter_lines, split_of

PHASES = ("40+", "20-39", "<20")
FIELDS = ("me", "opp", "legal", "move", "score", "exact", "phase", "split")


def phase_id(empties: int) -> int:
    return 0 if empties >= 40 else 1 if empties >= 20 else 2


def read(patterns: str | list[str]) -> dict[str, np.ndarray]:
    """Every line of every file the globs match, as the packed arrays."""
    patterns = [patterns] if isinstance(patterns, str) else patterns
    cols: dict[str, list] = {k: [] for k in FIELDS}
    lines = (x for pat in patterns for x in iter_lines(pat))
    for path, _, text in lines:
        if not text.strip():
            continue
        r = json.loads(text)
        p = Position.from_str(r["pos"])
        s = r.get("score")
        cols["me"].append(p.me)
        cols["opp"].append(p.opp)
        cols["legal"].append(p.legal())
        cols["move"].append(parse_sq(r["move"]))
        cols["score"].append(np.nan if s is None else s)
        cols["exact"].append(bool(r.get("exact")))
        cols["phase"].append(phase_id(p.empties()))
        cols["split"].append(split_of(path) == "heldout")
    if not cols["me"]:
        raise SystemExit(f"no lines in files matching {' '.join(patterns)}")
    dtypes = {
        "me": np.uint64,
        "opp": np.uint64,
        "legal": np.uint64,
        "move": np.int8,
        "score": np.float16,
        "exact": np.uint8,
        "phase": np.uint8,
        "split": np.uint8,
    }
    return {k: np.array(v, dtype=dtypes[k]) for k, v in cols.items()}


def save(arrays: dict[str, np.ndarray], path: str) -> None:
    tmp = path + ".part.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        missing = [k for k in FIELDS if k not in z]
        if missing:
            raise SystemExit(f"{path} has no {', '.join(missing)}: was it written by iago pack?")
        return {k: z[k] for k in FIELDS}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def planes_numpy(me: np.ndarray, opp: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """(N,) uint64 bitboards -> (N, 3, 8, 8) float32 planes, the same as ``encode``."""
    b = np.stack([me, opp, legal], axis=1).astype("<u8")
    bits = np.unpackbits(b.view(np.uint8).reshape(len(b), 3, 8), axis=-1, bitorder="little")
    return bits.reshape(len(b), 3, 8, 8).astype(np.float32)


def planes_torch(me, opp, legal):
    """(N,) int64 tensors holding the uint64 bitboards (``arr.view(np.int64)``) -> (N, 3, 8, 8)
    float32 planes on the same device. Bit i becomes plane cell [i // 8, i % 8]."""
    import torch

    shifts = torch.arange(64, device=me.device, dtype=torch.int64)
    b = torch.stack([me, opp, legal], dim=1)  # (N, 3)
    bits = (b.unsqueeze(-1) >> shifts) & 1  # arithmetic shift is fine: only bit 0 is kept
    return bits.view(-1, 3, 8, 8).to(torch.float32)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="iago pack", description=__doc__.split("\n\n")[0])
    ap.add_argument("patterns", nargs="+", help="shard globs, quoted, e.g. 'data/edax/final/*.jsonl.gz'")
    ap.add_argument("--out", default="data/edax/final/packed.npz")
    a = ap.parse_args(argv)
    arrays = read(a.patterns)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save(arrays, a.out)
    n = len(arrays["me"])
    held = int(arrays["split"].sum())
    by_phase = ", ".join(f"{name} {int((arrays['phase'] == i).sum())}" for i, name in enumerate(PHASES))
    print(
        f"{n} positions ({n - held} train, {held} held out; {by_phase}) -> {a.out}, "
        f"{os.path.getsize(a.out) / 1e6:.1f} MB, sha256 {sha256(a.out)}"
    )


if __name__ == "__main__":
    main()
