"""Reading and checking datagen shards: ``iago data-check``.

    iago data-check 'data/edax/*.jsonl.gz' [--json stats.json]

Every line must parse, hold a position that isn't over and where the side to move has a
square to play, a legal labelled move, and a score within ±64 (or none). Exact lines must
have an integer score. Prints counts by phase, the share of exact labels, the duplicate rate
under the 8 board symmetries and the move-label distribution, and exits 1 if any line is
invalid, so a whole run can be checked with one command.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from .board import Position, parse_sq, sq_name

# Symmetry-canonical keys. Bit i is square i = rank * 8 + file (a1 = 0, h1 = 7, a8 = 56).
_U = np.uint64
_K1, _K2, _K4 = _U(0x5555555555555555), _U(0x3333333333333333), _U(0x0F0F0F0F0F0F0F0F)
_D1, _D2, _D4 = _U(0x5500550055005500), _U(0x3333000033330000), _U(0x0F0F0F0F00000000)


def _flip_ranks(x: np.ndarray) -> np.ndarray:
    """rank r -> 7 - r."""
    return x.byteswap()


def _flip_files(x: np.ndarray) -> np.ndarray:
    """file f -> 7 - f: reverse the bits of every byte."""
    x = ((x >> _U(1)) & _K1) | ((x & _K1) << _U(1))
    x = ((x >> _U(2)) & _K2) | ((x & _K2) << _U(2))
    return ((x >> _U(4)) & _K4) | ((x & _K4) << _U(4))


def _transpose(x: np.ndarray) -> np.ndarray:
    """(rank, file) -> (file, rank): the a1-h8 diagonal stays put."""
    t = _D4 & (x ^ (x << _U(28)))
    x = x ^ t ^ (t >> _U(28))
    t = _D2 & (x ^ (x << _U(14)))
    x = x ^ t ^ (t >> _U(14))
    t = _D1 & (x ^ (x << _U(7)))
    return x ^ t ^ (t >> _U(7))


def symmetries(x: np.ndarray) -> list[np.ndarray]:
    """The 8 images of each bitboard in ``x`` (uint64) under the board's symmetry group."""
    out = []
    for a in (x, _transpose(x)):
        for b in (a, _flip_ranks(a)):
            out += [b, _flip_files(b)]
    return out


def canonical_keys(me: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """One key per position, the same for all 8 symmetric images: the smallest (me, opp) pair.

    Colour isn't part of the key: the net only sees the side to move's discs, and the labels
    are from the side to move's view, so a position and its colour swap are the same example."""
    me, opp = np.asarray(me, dtype=np.uint64), np.asarray(opp, dtype=np.uint64)
    best_me, best_opp = me.copy(), opp.copy()
    for sm, so in zip(symmetries(me)[1:], symmetries(opp)[1:], strict=True):
        better = (sm < best_me) | ((sm == best_me) & (so < best_opp))
        best_me = np.where(better, sm, best_me)
        best_opp = np.where(better, so, best_opp)
    keys = np.empty(len(me), dtype=[("me", "<u8"), ("opp", "<u8")])
    keys["me"], keys["opp"] = best_me, best_opp
    return keys


# Move classes worth watching in the label distribution.
CORNERS = {parse_sq(s) for s in ("a1", "h1", "a8", "h8")}
X_SQUARES = {parse_sq(s) for s in ("b2", "g2", "b7", "g7")}
C_SQUARES = {parse_sq(s) for s in ("b1", "a2", "g1", "h2", "a7", "b8", "h7", "g8")}


def move_class(sq: int) -> str:
    if sq in CORNERS:
        return "corner"
    if sq in X_SQUARES:
        return "x-square"
    if sq in C_SQUARES:
        return "c-square"
    if sq % 8 in (0, 7) or sq // 8 in (0, 7):
        return "other edge"
    return "inner"


def phase(empties: int) -> str:
    return "40+" if empties >= 40 else "20-39" if empties >= 20 else "<20"


def iter_lines(pattern: str) -> Iterator[tuple[str, int, str]]:
    """(path, line number, text) for every line of every file the glob matches, in path order."""
    for path in sorted(glob.glob(pattern)):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            for i, line in enumerate(f, 1):
                yield path, i, line


def check_line(text: str) -> tuple[dict, Position, int]:
    """Parses and validates one line; raises ValueError with the reason if it's invalid."""
    try:
        r = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"not JSON ({e.msg})") from None
    if not isinstance(r, dict):
        raise ValueError("not a JSON object")
    for k in ("pos", "move"):
        if k not in r:
            raise ValueError(f"no {k!r}")
    p = Position.from_str(r["pos"])
    if not p.legal():
        raise ValueError("side to move has no square to play")
    move = parse_sq(r["move"])
    if move not in p.legal_moves():
        raise ValueError(f"move {r['move']} is not legal")
    s = r.get("score")
    if s is not None:
        if not isinstance(s, int | float) or not -64 <= s <= 64:
            raise ValueError(f"score {s!r} outside ±64")
        if r.get("exact") and s != int(s):
            raise ValueError(f"exact score {s} is not a whole number")
    if "empties" in r and r["empties"] != p.empties():
        raise ValueError(f"empties {r['empties']} but the board has {p.empties()}")
    return r, p, move


@dataclass
class Stats:
    lines: int = 0
    invalid: int = 0
    errors: list[str] = field(default_factory=list)
    phases: Counter = field(default_factory=Counter)
    exact: int = 0
    with_score: int = 0
    levels: Counter = field(default_factory=Counter)
    move_classes: Counter = field(default_factory=Counter)
    moves: Counter = field(default_factory=Counter)
    unique: int = 0

    @property
    def valid(self) -> int:
        return self.lines - self.invalid

    @property
    def duplicate_rate(self) -> float:
        return 1 - self.unique / self.valid if self.valid else 0.0

    def to_dict(self) -> dict:
        v = max(self.valid, 1)
        return {
            "lines": self.lines,
            "invalid": self.invalid,
            "phases": dict(self.phases),
            "exact_share": self.exact / v,
            "score_share": self.with_score / v,
            "levels": {str(k): n for k, n in sorted(self.levels.items(), key=lambda kv: str(kv[0]))},
            "unique_after_symmetry": self.unique,
            "duplicate_rate": self.duplicate_rate,
            "move_classes": dict(self.move_classes),
            "top_moves": dict(self.moves.most_common(10)),
        }


def check(pattern: str, max_errors: int = 20) -> Stats:
    st = Stats()
    me: list[int] = []
    opp: list[int] = []
    for path, i, text in iter_lines(pattern):
        if not text.strip():
            continue
        st.lines += 1
        try:
            r, p, move = check_line(text)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
            st.invalid += 1
            if len(st.errors) < max_errors:
                st.errors.append(f"{path}:{i}: {e}")
            continue
        st.phases[phase(p.empties())] += 1
        st.exact += bool(r.get("exact"))
        st.with_score += r.get("score") is not None
        st.levels["exact" if r.get("exact") else r.get("level", "?")] += 1
        st.move_classes[move_class(move)] += 1
        st.moves[sq_name(move)] += 1
        me.append(p.me)
        opp.append(p.opp)
    if me:
        st.unique = len(
            np.unique(canonical_keys(np.array(me, dtype=np.uint64), np.array(opp, dtype=np.uint64)))
        )
    return st


def report(st: Stats, pattern: str) -> str:
    v = max(st.valid, 1)
    out = [f"{pattern}: {st.lines} lines, {st.invalid} invalid"]
    out += [f"  {e}" for e in st.errors]
    if st.invalid > len(st.errors):
        out.append(f"  ... and {st.invalid - len(st.errors)} more")
    out.append(
        "phase (empties): "
        + ", ".join(f"{k} {st.phases[k]} ({st.phases[k] / v:.1%})" for k in ("40+", "20-39", "<20"))
    )
    out.append(f"exact labels: {st.exact} ({st.exact / v:.1%}); with a score: {st.with_score / v:.1%}")
    out.append("labels by level: " + ", ".join(f"{k} {n}" for k, n in st.levels.most_common()))
    out.append(f"after the 8 symmetries: {st.unique} unique, duplicate rate {st.duplicate_rate:.1%}")
    out.append(
        "move labels: "
        + ", ".join(
            f"{k} {st.move_classes[k] / v:.1%}"
            for k in ("corner", "x-square", "c-square", "other edge", "inner")
        )
    )
    out.append("top moves: " + ", ".join(f"{m} {n / v:.1%}" for m, n in st.moves.most_common(10)))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="iago data-check", description=__doc__.split("\n\n")[0])
    ap.add_argument("pattern", help="shard glob, quoted, e.g. 'data/edax/*.jsonl.gz'")
    ap.add_argument("--json", help="also write the stats to this file")
    ap.add_argument("--max-errors", type=int, default=20, help="invalid lines to print")
    a = ap.parse_args(argv)
    st = check(a.pattern, a.max_errors)
    if st.lines == 0:
        print(f"no lines in files matching {a.pattern}", file=sys.stderr)
        raise SystemExit(1)
    print(report(st, a.pattern))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(st.to_dict(), f, indent=2)
    if st.invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
