"""Drive Edax (https://github.com/abulmo/edax-reversi) over the NBoard protocol.

Verified against Edax commit 786421f (2026-10-13) with the v4.4 weights:

- start it with ``-nboard`` from the directory that holds ``data/eval.dat``;
- ``nboard 1`` opens the session (Edax rejects any other version);
- ``set depth N`` sets the search level and answers ``set myname EdaxN``;
- ``set game <GGF>`` loads a position (the ``BO[...]`` field holds any board);
- ``go`` answers ``status ...`` and ``nodestats ...`` lines, then
  ``=== <move> <eval> <seconds>``, for example ``=== d6 -1.00 0.0``: the move in
  lower case and the eval in discs from the side to move's view;
- ``ping N`` answers ``pong N``.

We never send ``go`` for a side with no legal move, so how Edax spells a pass
does not matter here.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .board import BLACK, PASS, Position, parse_sq

GO_REPLY = re.compile(r"^===\s+([A-Ha-h][1-8]|PA|PS|PASS|pass|pa|ps)(?:[\s/]+([-+]?\d+(?:\.\d+)?))?")


@dataclass(frozen=True)
class EdaxMove:
    move: int
    score: float | None  # side to move's view, discs; None if Edax gave none


def parse_go_reply(line: str) -> EdaxMove | None:
    m = GO_REPLY.match(line.strip())
    if not m:
        return None
    mv = m.group(1).lower()
    move = PASS if mv in ("pa", "ps", "pass") else parse_sq(mv)
    score = float(m.group(2)) if m.group(2) is not None else None
    return EdaxMove(move, score)


def to_ggf(pos: Position) -> str:
    cells = []
    for i in range(64):
        bit = 1 << i
        cells.append("*" if pos.black & bit else "O" if pos.white & bit else "-")
    side = "*" if pos.color == BLACK else "O"
    return f"(;GM[Othello]PC[iago]PB[b]PW[w]RE[?]TI[0:00]TY[8]BO[8 {''.join(cells)} {side}];)"


def find_edax() -> Path:
    env = os.environ.get("IAGO_EDAX")
    if env:
        return Path(env)
    bins = sorted(Path("third_party/edax/bin").glob("?Edax*"))
    if bins:
        return bins[0]
    which = shutil.which("edax")
    if which:
        return Path(which)
    raise FileNotFoundError("Edax not found: run scripts/install_edax.sh or set IAGO_EDAX")


class Edax:
    """One Edax process. Not thread-safe: use one per worker."""

    def __init__(self, level: int = 10, binary: Path | None = None, threads: int = 1):
        """``threads`` is Edax's ``-n``. Edax defaults to every CPU; we default to 1 so parallel
        data workers don't fight over cores and a search is reproducible."""
        exe = binary or find_edax()
        # Edax looks for data/eval.dat relative to its working directory.
        cwd = exe.resolve().parent
        self.proc = subprocess.Popen(
            [str(exe.resolve()), "-nboard", "-n", str(threads)],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._ping = 0
        self._send("nboard 1")
        self.level = -1
        self.set_level(level)

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _sync(self) -> None:
        self._ping += 1
        self._send(f"ping {self._ping}")
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Edax exited")
            if line.strip() == f"pong {self._ping}":
                return

    def set_level(self, level: int) -> None:
        if level != self.level:
            self._send(f"set depth {level}")
            self.level = level

    def best(self, pos: Position) -> EdaxMove:
        if not pos.legal():
            return EdaxMove(PASS, None)
        self._send(f"set game {to_ggf(pos)}")
        self._sync()
        self._send("go")
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Edax exited")
            got = parse_go_reply(line)
            if got is not None:
                return got

    def close(self) -> None:
        try:
            self._send("quit")
        except (BrokenPipeError, OSError):
            pass
        self.proc.wait(timeout=5)

    def __enter__(self) -> Edax:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
