"""Generate Edax-labelled positions for distillation.

Games start from a random opening (``--opening-plies`` random moves), then
continue with Edax at ``--play-level`` playing both sides, except that with
probability ``--epsilon`` a move is chosen at random so the data covers
positions a strong player would not reach on its own. Every position on the way
is labelled with Edax's move and eval at ``--label-level``, except that positions
with ``--exact-empties`` or fewer empty squares are solved exactly (Edax at depth
60, so its score is the final disc difference with perfect play) by a second
Edax process.

Output: gzipped JSONL shards, one per worker, one line per position:
``{"pos": "<64 cells> <side>", "move": "f5", "score": 4.0, "level": 8, "empties": 40,
"exact": false}``. An exact line has ``"level": 60`` and ``"exact": true``.

The labelling cost dominates. Run ``scripts/timing.py`` first to pick levels
that fit the budget.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

from .board import PASS, Position, sq_name

EXACT_LEVEL = 60  # deeper than any empty count, so Edax solves to the end
EXACT_HASH_BITS = 20  # what the solve timings in results/ used


class Labeler:
    """Labels positions with Edax: at ``level`` above ``exact_empties`` empties, exactly at or below.

    ``exact_empties=0`` turns exact solving off. Two Edax processes, one thread each."""

    def __init__(self, level: int, exact_empties: int, binary: Path | None = None):
        from .edax import Edax

        self.level = level
        self.exact_empties = exact_empties
        self.mid = Edax(level, binary=binary)
        self.solver = (
            Edax(EXACT_LEVEL, binary=binary, hash_bits=EXACT_HASH_BITS) if exact_empties > 0 else None
        )

    def label(self, p: Position) -> dict:
        exact = self.solver is not None and p.empties() <= self.exact_empties
        lab = (self.solver if exact else self.mid).best(p)
        return {
            "pos": p.to_str(),
            "move": sq_name(lab.move),
            "score": lab.score,
            "level": EXACT_LEVEL if exact else self.level,
            "empties": p.empties(),
            "exact": exact,
        }

    def close(self) -> None:
        self.mid.close()
        if self.solver is not None:
            self.solver.close()

    def __enter__(self) -> Labeler:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _worker(args: tuple[int, int, argparse.Namespace]) -> tuple[str, int, float]:
    from .edax import Edax

    wid, n_games, a = args
    rng = random.Random(a.seed * 1000 + wid)
    out = Path(a.out) / f"shard-{a.seed}-{wid:03d}.jsonl.gz"
    n = 0
    t0 = time.perf_counter()
    with (
        Labeler(a.label_level, a.exact_empties) as labeler,
        Edax(a.play_level) as mover,
        gzip.open(out, "wt") as f,
    ):
        for _ in range(n_games):
            p = Position.initial()
            ply = 0
            while not p.is_over():
                moves = p.legal_moves()
                if moves != [PASS] and ply >= a.opening_plies:
                    f.write(json.dumps(labeler.label(p)) + "\n")
                    n += 1
                if ply < a.opening_plies or rng.random() < a.epsilon:
                    m = rng.choice(moves)
                else:
                    m = mover.best(p).move
                p = p.play(m)
                ply += 1
    return str(out), n, time.perf_counter() - t0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="iago datagen")
    ap.add_argument("--out", default="data/edax")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--label-level", type=int, default=8)
    ap.add_argument(
        "--exact-empties",
        type=int,
        default=18,
        help="solve positions with this many empties or fewer exactly; 0 turns it off",
    )
    ap.add_argument("--play-level", type=int, default=4)
    ap.add_argument("--opening-plies", type=int, default=6)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    per = [a.games // a.workers + (1 if i < a.games % a.workers else 0) for i in range(a.workers)]
    jobs = [(i, g, a) for i, g in enumerate(per) if g]
    total = 0
    t0 = time.perf_counter()
    with mp.Pool(len(jobs)) as pool:
        for path, n, secs in pool.imap_unordered(_worker, jobs):
            total += n
            print(f"{path}: {n} positions in {secs:.0f}s ({n / max(secs, 1e-9):.1f}/s)")
    dt = time.perf_counter() - t0
    print(f"total {total} positions in {dt:.0f}s ({total / max(dt, 1e-9):.1f}/s across {len(jobs)} workers)")


if __name__ == "__main__":
    main()
