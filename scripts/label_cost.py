"""Label cost by game phase, on positions from datagen-like games, to set the data budget (#8).

    python scripts/label_cost.py --games 40 --levels 8 12 --exact 14 16 18 20

Plays games the way ``iago datagen`` does (random opening plies, then Edax at ``--play-level``
with ``--epsilon`` random moves), keeps every position datagen would label, then times:
Edax at each ``--levels`` on positions with more than ``--mid-above`` empties, and an exact solve
(``set depth 60``) on positions with exactly E empties for each ``--exact``. One thread per Edax.
"""

import argparse
import random
import subprocess
import time
from collections import Counter

from iago.board import PASS, Position
from iago.edax import Edax, find_edax

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=40)
ap.add_argument("--levels", type=int, nargs="*", default=[8, 12])
ap.add_argument("--exact", type=int, nargs="*", default=[14, 16, 18, 20])
ap.add_argument("--mid-above", type=int, default=20)
ap.add_argument("--mid-sample", type=int, default=150)
ap.add_argument("--exact-sample", type=int, default=25)
ap.add_argument("--play-level", type=int, default=4)
ap.add_argument("--opening-plies", type=int, default=6)
ap.add_argument("--epsilon", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

exe = find_edax()
commit = subprocess.run(
    ["git", "-C", str(exe.resolve().parent.parent), "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
).stdout.strip()
print(f"edax {exe.name} commit {commit or '?'}; settings {vars(a)}")

rng = random.Random(a.seed)
positions = []
with Edax(a.play_level) as mover:
    for _ in range(a.games):
        p, ply = Position.initial(), 0
        while not p.is_over():
            moves = p.legal_moves()
            if moves != [PASS] and ply >= a.opening_plies:
                positions.append(p)
            explore = ply < a.opening_plies or rng.random() < a.epsilon
            p = p.play(rng.choice(moves) if explore else mover.best(p).move)
            ply += 1
per_game = len(positions) / a.games
empties = Counter(p.empties() for p in positions)
print(f"{len(positions)} positions from {a.games} games: {per_game:.1f} labels a game")
for cut in sorted({a.mid_above, *a.exact}):
    print(
        f"  per game with more than {cut} empties: {sum(v for e, v in empties.items() if e > cut) / a.games:.1f}"
    )


def ms_per_label(level: int, ps: list[Position], **kw) -> float:
    with Edax(level, **kw) as e:
        t0 = time.perf_counter()
        for p in ps:
            e.best(p)
        return (time.perf_counter() - t0) / len(ps) * 1000


mid = [p for p in positions if p.empties() > a.mid_above]
mid = rng.sample(mid, min(a.mid_sample, len(mid)))
for level in a.levels:
    print(
        f"level {level}, >{a.mid_above} empties: {ms_per_label(level, mid):.1f} ms/label ({len(mid)} positions)"
    )
for e in a.exact:
    ps = [p for p in positions if p.empties() == e]
    ps = rng.sample(ps, min(a.exact_sample, len(ps)))
    if ps:
        print(
            f"exact solve, {e} empties: {ms_per_label(60, ps, hash_bits=20):.1f} ms/label ({len(ps)} positions)"
        )
