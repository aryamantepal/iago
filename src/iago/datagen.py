"""Generate Edax-labelled positions for distillation.

Games start from a random opening (``--opening-plies`` random moves), then
continue with Edax at ``--play-level`` playing both sides, except that with
probability ``--epsilon`` a move is chosen at random so the data covers
positions a strong player would not reach on its own. Every position on the way
is labelled with Edax's move and eval at ``--label-level``, except that positions
with ``--exact-empties`` or fewer empty squares are solved exactly (Edax at depth
60, so its score is the final disc difference with perfect play) by a second
Edax process.

Output, in ``--out``: ``manifest.json`` (settings, Edax and iago commits, start and end
times of every run) and gzipped JSONL shards named by (seed, worker), one line per
position. Each worker writes ``shard-<seed>-<worker>.jsonl.gz`` for training and
``heldout-<seed>-<worker>.jsonl.gz`` for whole games set aside (``--heldout-frac``), so
validation never sees a position from a game it trained on. A finished worker gets a
``.done`` marker; rerunning the same command skips finished workers, so a stopped run can
be resumed. Lines look like:
``{"pos": "<64 cells> <side>", "move": "f5", "score": 4.0, "level": 8, "empties": 40,
"exact": false, "game": "0-003-000017"}``. An exact line has ``"level": 60`` and
``"exact": true``. ``iago data-dedup`` then merges the shards without symmetric
duplicates.

The labelling cost dominates. Run ``scripts/timing.py`` first to pick levels
that fit the budget.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import random
import subprocess
import time
import zlib
from datetime import UTC, datetime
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


def shard_path(out: str | Path, seed: int, wid: int, split: str = "shard") -> Path:
    """``shard-<seed>-<worker>.jsonl.gz`` for training, ``heldout-...`` for the held-out games."""
    return Path(out) / f"{split}-{seed}-{wid:03d}.jsonl.gz"


def game_id(seed: int, wid: int, g: int) -> str:
    return f"{seed}-{wid:03d}-{g:06d}"


def is_heldout(game: str, frac: float) -> bool:
    """Whole games go to the held-out split, chosen by a hash of the game id: stable across
    reruns, and independent of the random stream that plays the games."""
    return zlib.crc32(game.encode()) / 2**32 < frac


def done_path(shard: Path) -> Path:
    return shard.with_name(shard.name + ".done")


def _worker(args: tuple[int, int, argparse.Namespace]) -> tuple[str, int, float, bool]:
    """Writes one worker's shard and its held-out shard. Returns (path, positions, seconds, skipped).

    Both are written to ``<name>.part`` and renamed when the last game is done, then a
    ``.done`` marker is written next to the training shard; a rerun skips any worker whose
    marker exists and starts the others over from their first game (same seed, so the same
    games)."""
    from .edax import Edax

    wid, n_games, a = args
    exe = Path(a.edax) if getattr(a, "edax", None) else None
    out = shard_path(a.out, a.seed, wid)
    done = done_path(out)
    if done.exists():
        return str(out), json.loads(done.read_text())["positions"], 0.0, True
    held = shard_path(a.out, a.seed, wid, "heldout")
    rng = random.Random(a.seed * 1000 + wid)
    part, held_part = (x.with_name(x.name + ".part") for x in (out, held))
    n = n_held = 0
    t0 = time.perf_counter()
    with (
        Labeler(a.label_level, a.exact_empties, binary=exe) as labeler,
        Edax(a.play_level, binary=exe) as mover,
        gzip.open(part, "wt") as train_f,
        gzip.open(held_part, "wt") as held_f,
    ):
        for g in range(n_games):
            gid = game_id(a.seed, wid, g)
            heldout = is_heldout(gid, a.heldout_frac)
            f = held_f if heldout else train_f
            p = Position.initial()
            ply = 0
            while not p.is_over():
                moves = p.legal_moves()
                if moves != [PASS] and ply >= a.opening_plies:
                    f.write(json.dumps({**labeler.label(p), "game": gid}) + "\n")
                    n += 1
                    n_held += heldout
                if ply < a.opening_plies or rng.random() < a.epsilon:
                    m = rng.choice(moves)
                else:
                    m = mover.best(p).move
                p = p.play(m)
                ply += 1
            if a.progress_every and ((g + 1) % a.progress_every == 0 or g + 1 == n_games):
                secs = time.perf_counter() - t0
                print(
                    f"[worker {wid:03d}] {g + 1}/{n_games} games, {n} positions, "
                    f"{n / max(secs, 1e-9):.1f} positions/s",
                    flush=True,
                )
    secs = time.perf_counter() - t0
    held_part.replace(held)
    part.replace(out)
    info = {"games": n_games, "positions": n, "heldout_positions": n_held, "seconds": round(secs, 1)}
    done.write_text(json.dumps(info) + "\n")
    return str(out), n, secs, False


def _git_head(path: Path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    except OSError:
        return "unknown"
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


SETTINGS = (
    "games",
    "workers",
    "label_level",
    "exact_empties",
    "play_level",
    "opening_plies",
    "epsilon",
    "seed",
    "heldout_frac",
)


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def load_manifest(out: Path, settings: dict) -> dict:
    """The output dir's manifest, or a new one. A rerun must use the same settings, because the
    shard split and every game's random choices depend on them."""
    path = out / "manifest.json"
    if path.exists():
        m = json.loads(path.read_text())
        if m["settings"] != settings:
            diff = {k: (m["settings"].get(k), v) for k, v in settings.items() if m["settings"].get(k) != v}
            raise SystemExit(f"{path} was written with other settings (was, now): {diff}; use a new --out")
        return m
    return {"settings": settings, "start": None, "end": None, "complete": False, "positions": 0, "runs": []}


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
    ap.add_argument(
        "--heldout-frac",
        type=float,
        default=0.02,
        help="share of games (whole games, not positions) written to heldout-*.jsonl.gz",
    )
    ap.add_argument(
        "--progress-every", type=int, default=50, help="print a progress line every N games per worker"
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    from .edax import find_edax

    a = build_parser().parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(a, k) for k in SETTINGS}
    m = load_manifest(out, settings)
    exe = find_edax().resolve()
    run = {
        "start": _now(),
        "end": None,
        "edax": str(exe),
        "edax_commit": _git_head(exe.parent.parent),
        "iago_commit": _git_head(Path(__file__).resolve().parent),
    }
    m["start"] = m["start"] or run["start"]
    m["runs"].append(run)
    _write_json(out / "manifest.json", m)

    per = [a.games // a.workers + (1 if i < a.games % a.workers else 0) for i in range(a.workers)]
    a.edax = str(exe)  # resolved once here: worker processes may not see later env changes
    jobs = [(i, g, a) for i, g in enumerate(per) if g]
    total = new = skipped = 0
    t0 = time.perf_counter()
    with mp.Pool(len(jobs)) as pool:
        for path, n, secs, was_done in pool.imap_unordered(_worker, jobs):
            total += n
            if was_done:
                skipped += 1
                print(f"{path}: already done ({n} positions), skipped", flush=True)
            else:
                new += n
                print(f"{path}: {n} positions in {secs:.0f}s ({n / max(secs, 1e-9):.1f}/s)", flush=True)
    dt = time.perf_counter() - t0
    run.update(end=_now(), positions_new=new, shards_skipped=skipped, seconds=round(dt, 1))
    markers = [done_path(shard_path(out, a.seed, i)) for i, _, _ in jobs]
    m.update(
        end=run["end"],
        positions=total,
        heldout_positions=sum(json.loads(d.read_text())["heldout_positions"] for d in markers if d.exists()),
        complete=all(d.exists() for d in markers),
    )
    _write_json(out / "manifest.json", m)
    print(
        f"total {total} positions ({new} new in {dt:.0f}s, {new / max(dt, 1e-9):.1f}/s across "
        f"{len(jobs) - skipped} workers; {skipped} shards skipped)"
    )


if __name__ == "__main__":
    main()
