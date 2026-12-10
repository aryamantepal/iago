"""Drive Edax (https://github.com/abulmo/edax-reversi) over the NBoard protocol.

Edax started with ``-nboard`` reads NBoard commands on stdin:

- ``nboard 2`` opens the session,
- ``set depth N`` sets the search level,
- ``set game <GGF>`` loads a position (the ``BO[...]`` field holds any board),
- ``go`` answers ``=== <move>[/<eval>[/<time>]]``,
- ``ping N`` answers ``pong N``, which we use to drain output in step.

UNVERIFIED: this driver was written from the protocol description and has not
yet been run against a real Edax binary. Issue "Edax: build, pin, and verify
the driver" covers pinning a commit, confirming the reply format, and the sign
convention of the eval (we assume it is from the side to move's view, in
discs). ``parse_go_reply`` is the only parsing code; fix it there.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .board import BLACK, PASS, Position, parse_sq

GO_REPLY = re.compile(r"^===\s+([A-Ha-h][1-8]|PA|PASS|pass|pa)(?:/([-+]?\d+(?:\.\d+)?))?")


@dataclass(frozen=True)
class EdaxMove:
    move: int
    score: float | None  # side to move's view, discs; None if Edax gave none


def parse_go_reply(line: str) -> EdaxMove | None:
    m = GO_REPLY.match(line.strip())
    if not m:
        return None
    mv = m.group(1).lower()
    move = PASS if mv in ("pa", "pass") else parse_sq(mv)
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
    for cand in (Path("third_party/edax/bin/edax"), Path("third_party/edax/bin/lEdax-x64-modern")):
        if cand.exists():
            return cand
    which = shutil.which("edax")
    if which:
        return Path(which)
    raise FileNotFoundError("Edax not found: run scripts/install_edax.sh or set IAGO_EDAX")


class Edax:
    """One Edax process. Not thread-safe: use one per worker."""

    def __init__(self, level: int = 10, binary: Path | None = None):
        exe = binary or find_edax()
        # Edax looks for data/eval.dat relative to its working directory.
        cwd = exe.resolve().parent.parent
        self.proc = subprocess.Popen(
            [str(exe.resolve()), "-nboard"],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._ping = 0
        self._send("nboard 2")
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
