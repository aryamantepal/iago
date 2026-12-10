"""Matches between players, on paired openings, with confidence intervals.

Each opening is played twice, once with each player as black, so neither side
gets the easier colour of a given opening. A game scores 1 for a win, 0.5 for a
draw and 0 for a loss.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from .board import BLACK, Position, sq_name
from .players import Player


def random_openings(n: int, plies: int, seed: int) -> list[Position]:
    """``n`` distinct positions reached by ``plies`` random legal moves from the start."""
    rng = random.Random(seed)
    seen: set[str] = set()
    out: list[Position] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > n * 1000:
            raise RuntimeError("could not find enough distinct openings")
        p = Position.initial()
        for _ in range(plies):
            moves = p.legal_moves()
            if not moves:
                break
            p = p.play(rng.choice(moves))
        key = p.to_str()
        if p.is_over() or key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


@dataclass
class GameRecord:
    opening: str
    black: str
    white: str
    moves: list[str]
    black_diff: int  # final disc difference from black's view
    seconds: dict[str, float] = field(default_factory=dict)


def play_game(black: Player, white: Player, start: Position) -> GameRecord:
    p = start
    moves: list[str] = []
    secs = {black.name: 0.0, white.name: 0.0}
    if black.name == white.name:
        secs = {"black": 0.0, "white": 0.0}
    while not p.is_over():
        player = black if p.color == BLACK else white
        t0 = time.perf_counter()
        m = player.choose(p)
        dt = time.perf_counter() - t0
        key = player.name if black.name != white.name else ("black" if p.color == BLACK else "white")
        secs[key] += dt
        if m not in p.legal_moves():
            raise RuntimeError(f"{player.name} played illegal {sq_name(m)} in {p.to_str()}")
        p = p.play(m)
        moves.append(sq_name(m))
    diff = p.disc_diff() if p.color == BLACK else -p.disc_diff()
    return GameRecord(start.to_str(), black.name, white.name, moves, diff, secs)


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class MatchResult:
    a: str
    b: str
    games: int
    wins: int
    draws: int
    losses: int
    score: float  # a's points / games
    ci95: tuple[float, float]
    mean_disc_diff: float  # a's view

    def line(self) -> str:
        lo, hi = self.ci95
        return (
            f"{self.a} vs {self.b}: {self.wins}W {self.draws}D {self.losses}L of {self.games}, "
            f"score {self.score:.1%} (95% Wilson {lo:.1%}-{hi:.1%}), mean disc diff {self.mean_disc_diff:+.1f}"
        )


def match(
    a: Player,
    b: Player,
    openings: list[Position],
    log: Callable[[GameRecord], None] | None = None,
) -> MatchResult:
    w = d = l_ = 0
    diffs: list[int] = []
    for op in openings:
        for a_black in (True, False):
            g = play_game(a, b, op) if a_black else play_game(b, a, op)
            if log:
                log(g)
            diff = g.black_diff if a_black else -g.black_diff
            diffs.append(diff)
            if diff > 0:
                w += 1
            elif diff < 0:
                l_ += 1
            else:
                d += 1
    n = w + d + l_
    points = w + 0.5 * d
    return MatchResult(a.name, b.name, n, w, d, l_, points / n, wilson(points, n), sum(diffs) / n)


def jsonl_logger(path: str) -> Callable[[GameRecord], None]:
    f = open(path, "a")  # noqa: SIM115 - closed at interpreter exit; one file per run

    def write(g: GameRecord) -> None:
        f.write(json.dumps(asdict(g)) + "\n")
        f.flush()

    return write
