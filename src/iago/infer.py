"""Inference: CPU latency, an exported model, and the exact parameter count.

    iago params checkpoints/base/best.pt
    iago bench net:checkpoints/base/best.pt            (ms per move on one CPU thread)
    iago bench --size 64x6                             (same, random weights: latency only)
    iago export checkpoints/base/best.pt --out checkpoints/base/best.pt2

``bench`` times ``choose()`` on positions from random games, so a move's time includes the
legal-move generation and the encoding, not only the forward pass. ``export`` writes a
``torch.export`` program and checks that it picks the same move as the PyTorch model on
``--check`` positions; ``net:<file>.pt2`` plays with it.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time

import numpy as np

from .board import PASS, Position
from .encode import encode


def sample_positions(n: int, seed: int = 0) -> list[Position]:
    """``n`` positions with a square to play, from random games stopped at a random ply."""
    rng = random.Random(seed)
    out: list[Position] = []
    while len(out) < n:
        p = Position.initial()
        for _ in range(rng.randrange(0, 60)):
            if p.is_over():
                break
            p = p.play(rng.choice(p.legal_moves()))
        if not p.is_over() and p.legal_moves() != [PASS]:
            out.append(p)
    return out


def time_moves(player, positions: list[Position], warmup: int = 50) -> list[float]:
    """Seconds per ``choose()`` call, one per position, after ``warmup`` untimed calls."""
    for p in positions[:warmup]:
        player.choose(p)
    times = []
    for p in positions:
        t0 = time.perf_counter()
        player.choose(p)
        times.append(time.perf_counter() - t0)
    return times


def summary(times: list[float]) -> dict:
    ms = sorted(t * 1000 for t in times)
    return {
        "positions": len(ms),
        "median_ms": statistics.median(ms),
        "p95_ms": ms[min(len(ms) - 1, int(0.95 * len(ms)))],
        "mean_ms": statistics.fmean(ms),
        "game_30_moves_s": 30 * statistics.fmean(ms) / 1000,
    }


def export(model, path: str) -> None:
    import torch

    # Batch of 2 as the example, so the batch size stays dynamic (1 would be specialised).
    x = torch.from_numpy(np.stack([encode(p) for p in sample_positions(2)]))
    batch = torch.export.Dim("batch")
    torch.export.save(torch.export.export(model.eval(), (x,), dynamic_shapes=({0: batch},)), path)


def load_exported(path: str):
    import torch

    return torch.export.load(path).module()


def same_moves(a, b, positions: list[Position]) -> int:
    """How many of ``positions`` the two players answer with the same move."""
    return sum(a.choose(p) == b.choose(p) for p in positions)


def params_main(argv: list[str] | None = None) -> None:
    from .model import load, n_params

    ap = argparse.ArgumentParser(prog="iago params", description="exact parameter count of a checkpoint")
    ap.add_argument("ckpt")
    a = ap.parse_args(argv)
    m = load(a.ckpt)
    print(f"{a.ckpt}: {n_params(m):,} parameters ({m.cfg.channels} channels x {m.cfg.blocks} blocks)")


def bench_main(argv: list[str] | None = None) -> None:
    import torch

    from .model import NetConfig, NetPlayer, OthelloNet, n_params
    from .players import make_player

    ap = argparse.ArgumentParser(prog="iago bench", description="ms per move on one CPU thread")
    ap.add_argument("spec", nargs="?", help="a player spec, e.g. net:checkpoints/base/best.pt")
    ap.add_argument(
        "--size", help="CxB: a randomly initialised net of C channels and B blocks, instead of a spec"
    )
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="also write the numbers to this file")
    a = ap.parse_args(argv)
    if bool(a.spec) == bool(a.size):
        ap.error("give a player spec or --size, not both")
    torch.set_num_threads(1)
    if a.size:
        c, b = (int(v) for v in a.size.lower().split("x"))
        torch.manual_seed(a.seed)
        player, name = NetPlayer(OthelloNet(NetConfig(c, b))), f"random-init {c}x{b}"
    else:
        player, name = make_player(a.spec), a.spec
    params = (
        n_params(player.model) if hasattr(player, "model") and hasattr(player.model, "parameters") else None
    )
    s = summary(time_moves(player, sample_positions(a.positions, a.seed)))
    s.update(
        player=name,
        params=params,
        threads=torch.get_num_threads(),
        torch=torch.__version__,
        machine=f"{platform.system()} {platform.machine()} {platform.processor() or ''}".strip(),
        seed=a.seed,
    )
    print(
        f"{name}{f' ({params:,} params)' if params else ''}: median {s['median_ms']:.2f} ms/move, "
        f"p95 {s['p95_ms']:.2f}, mean {s['mean_ms']:.2f} over {s['positions']} positions, one thread; "
        f"30 moves take {s['game_30_moves_s']:.2f} s"
    )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(s, f, indent=2)


def export_main(argv: list[str] | None = None) -> None:
    import torch

    from .model import NetPlayer, load

    ap = argparse.ArgumentParser(
        prog="iago export", description="torch.export a checkpoint and check its moves"
    )
    ap.add_argument("ckpt")
    ap.add_argument("--out", help="default: the checkpoint path with .pt2")
    ap.add_argument("--check", type=int, default=1000, help="positions on which the moves must agree")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = a.out or a.ckpt.rsplit(".", 1)[0] + ".pt2"
    model = load(a.ckpt)
    export(model, out)
    positions = sample_positions(a.check, a.seed)
    same = same_moves(NetPlayer(model), NetPlayer.load(out), positions)
    x = torch.from_numpy(np.stack([encode(p) for p in positions[:256]]))
    with torch.inference_mode():
        diff = (model(x)[1] - load_exported(out)(x)[1]).abs().max().item()
    print(f"{out}: same move on {same}/{len(positions)} positions, max value difference {diff:.2e}")
    if same != len(positions):
        raise SystemExit(1)
