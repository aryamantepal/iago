"""The 2-hour timing test: how fast is each part, so the budget is measured, not guessed.

    python scripts/timing.py                   # board and net only
    python scripts/timing.py --edax 4 8 12 16  # plus Edax labels/s at those levels

Prints one line per measurement; paste the output into the timing issue.
"""

import argparse
import random
import time

from iago.arena import random_openings
from iago.board import Position, perft

ap = argparse.ArgumentParser()
ap.add_argument("--edax", type=int, nargs="*", default=[])
ap.add_argument("--positions", type=int, default=200)
ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args()

t0 = time.perf_counter()
n = perft(Position.initial(), 7)
dt = time.perf_counter() - t0
print(f"board: perft(7)={n} in {dt:.2f}s, {n / dt:,.0f} leaves/s (pure Python)")

# Midgame-ish positions to label: 10-40 random plies.
rng = random.Random(0)
positions = []
for op in random_openings(a.positions, 6, seed=0):
    p = op
    for _ in range(rng.randrange(4, 34)):
        if p.is_over():
            break
        p = p.play(rng.choice(p.legal_moves()))
    if p.legal():
        positions.append(p)

for level in a.edax:
    from iago.edax import Edax

    with Edax(level, threads=a.threads) as e:
        t0 = time.perf_counter()
        for p in positions:
            e.best(p)
        dt = time.perf_counter() - t0
    print(
        f"edax level {level}: {len(positions) / dt:.1f} labels/s with {a.threads} thread(s) ({dt / len(positions) * 1000:.1f} ms each)"
    )

try:
    import torch

    from iago.encode import encode
    from iago.model import OthelloNet, n_params

    torch.set_num_threads(1)
    m = OthelloNet().eval()
    x = torch.from_numpy(encode(positions[0])[None])
    with torch.inference_mode():
        for _ in range(10):
            m(x)
        t0 = time.perf_counter()
        for _ in range(200):
            m(x)
    print(
        f"net: {n_params(m):,} params, {(time.perf_counter() - t0) / 200 * 1000:.2f} ms per move on one CPU thread"
    )
except ImportError:
    print("net: torch not installed (pip install -e '.[train]')")
