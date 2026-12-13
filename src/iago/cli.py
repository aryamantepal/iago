"""``iago`` command line.

iago perft 8
iago play greedy random
iago match greedy random --openings 50
iago datagen --games 1000 --label-level 8 --exact-empties 18   (needs Edax)
iago data-check 'data/edax/*.jsonl.gz'      (validate shards, print dataset stats)
iago data-dedup 'data/edax/*.jsonl.gz'      (one line per position, train and held-out files)
iago pack 'data/edax/final/*.jsonl.gz'      (one compact .npz for training)
iago train --data data/edax/final/packed.npz (needs the train extra)
iago train --data 'data/edax/*.jsonl.gz'     (needs the train extra)
iago params <ckpt> | iago bench net:<ckpt> | iago export <ckpt>   (inference, see iago.infer)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .arena import jsonl_logger, match, play_game, random_openings
from .board import Position, perft
from .players import make_player


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "datagen":
        from .datagen import main as dg

        return dg(argv[1:])
    if argv and argv[0] == "data-check":
        from .dataset import main as dc

        return dc(argv[1:])
    if argv and argv[0] == "data-dedup":
        from .dataset import dedup_main

        return dedup_main(argv[1:])
    if argv and argv[0] == "pack":
        from .pack import main as pk

        return pk(argv[1:])
    if argv and argv[0] in ("params", "bench", "export"):
        from . import infer

        return getattr(infer, f"{argv[0]}_main")(argv[1:])
    if argv and argv[0] == "train":
        from .train import main as tr

        return tr(argv[1:])

    ap = argparse.ArgumentParser(prog="iago")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("perft")
    p.add_argument("depth", type=int)
    p = sub.add_parser("play", help="one game from the start, printed")
    p.add_argument("black")
    p.add_argument("white")
    p = sub.add_parser("match", help="paired-opening match, a vs b")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--openings", type=int, default=50)
    p.add_argument("--plies", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", help="append every game to this JSONL file")
    sub.add_parser("datagen")
    sub.add_parser("data-check")
    sub.add_parser("data-dedup")
    sub.add_parser("pack")
    sub.add_parser("train")
    for name in ("params", "bench", "export"):
        sub.add_parser(name)
    a = ap.parse_args(argv)

    if a.cmd == "perft":
        t0 = time.perf_counter()
        n = perft(Position.initial(), a.depth)
        dt = time.perf_counter() - t0
        print(f"perft({a.depth}) = {n} in {dt:.2f}s ({n / dt:,.0f} leaves/s)")
    elif a.cmd == "play":
        g = play_game(make_player(a.black, 1), make_player(a.white, 2), Position.initial())
        print(" ".join(g.moves))
        print(f"black {g.black} vs white {g.white}: black disc diff {g.black_diff:+d}")
    elif a.cmd == "match":
        pa, pb = make_player(a.a, 1), make_player(a.b, 2)
        res = match(
            pa, pb, random_openings(a.openings, a.plies, a.seed), jsonl_logger(a.log) if a.log else None
        )
        print(res.line())
        for pl in (pa, pb):
            if hasattr(pl, "stats"):
                print(pl.name, json.dumps(pl.stats()))


if __name__ == "__main__":
    main()
