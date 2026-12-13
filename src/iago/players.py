"""Players: anything with ``name`` and ``choose(pos) -> move``.

Build one from a spec string with :func:`make_player`:

- ``random``
- ``greedy`` (most discs flipped, ties at random)
- ``edax:<level>``
- ``net:<checkpoint.pt>``, or ``net:<file.pt2>`` exported with ``iago export``
- ``llm:<model>`` (an OpenAI-compatible chat endpoint, see ``iago.llm``)
"""

from __future__ import annotations

import random
from typing import Protocol

from .board import PASS, Position, flips, popcount


class Player(Protocol):
    name: str

    def choose(self, pos: Position) -> int: ...


class RandomPlayer:
    def __init__(self, seed: int = 0):
        self.name = "random"
        self.rng = random.Random(seed)

    def choose(self, pos: Position) -> int:
        return self.rng.choice(pos.legal_moves())


class GreedyPlayer:
    def __init__(self, seed: int = 0):
        self.name = "greedy"
        self.rng = random.Random(seed)

    def choose(self, pos: Position) -> int:
        moves = pos.legal_moves()
        if moves == [PASS]:
            return PASS
        scored = [(popcount(flips(pos.me, pos.opp, m)), m) for m in moves]
        top = max(s for s, _ in scored)
        return self.rng.choice([m for s, m in scored if s == top])


class EdaxPlayer:
    def __init__(self, level: int):
        from .edax import Edax

        self.name = f"edax:{level}"
        self.engine = Edax(level)

    def choose(self, pos: Position) -> int:
        return self.engine.best(pos).move

    def close(self) -> None:
        self.engine.close()


def make_player(spec: str, seed: int = 0) -> Player:
    kind, _, arg = spec.partition(":")
    if kind == "random":
        return RandomPlayer(seed)
    if kind == "greedy":
        return GreedyPlayer(seed)
    if kind == "edax":
        return EdaxPlayer(int(arg or 1))
    if kind == "net":
        from .model import NetPlayer

        return NetPlayer.load(arg)
    if kind == "llm":
        from .llm import LLMPlayer

        return LLMPlayer(arg, seed=seed)
    raise ValueError(f"unknown player spec {spec!r}")
