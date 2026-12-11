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
import queue
import re
import shutil
import subprocess
import threading
import time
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


class EdaxError(RuntimeError):
    """Edax exited or stopped answering."""


class EdaxTimeout(EdaxError):
    """Edax didn't answer within the timeout."""


def default_timeout(level: int) -> float:
    """Seconds to wait for one answer before calling Edax hung.

    Deliberately loose: at one thread, level 21 averages about 0.4 s a label and an exact
    endgame solve can take seconds (see issue #8), so this only catches a real hang."""
    return 10.0 + 5.0 * level


def default_hash_bits(level: int) -> int:
    """Edax's hash table has 2**bits entries (its own default is 22, about 110 MB), and Edax
    clears it on every ``set game``. With one position per search that clearing is most of the
    cost at low levels: on 100 midgame positions, 16 bits cut level 1 from 6.9 to 1.4 ms a
    label and level 8 from 28 to 17 ms, with the same move on all 100; at level 12 the size made
    no difference (148-163 ms). Deeper levels keep a bigger table until that's measured."""
    return 16 if level <= 10 else 20


_EOF = None


def _pump(stream, q: queue.Queue) -> None:
    # Runs in a daemon thread for the life of one process. It holds the stream, not the Edax
    # object, so the object can still be garbage collected.
    try:
        for line in stream:
            q.put(line)
    except (OSError, ValueError):
        pass
    q.put(_EOF)


class Edax:
    """One Edax process. Not thread-safe: use one per worker.

    ``best`` survives one hang or crash per call: it restarts the process, replays the level and
    asks again. A second failure in the same call raises :class:`EdaxError`.
    """

    def __init__(
        self,
        level: int = 10,
        binary: Path | None = None,
        threads: int = 1,
        timeout: float | None = None,
        hash_bits: int | None = None,
        book: bool = True,
    ):
        """``threads`` is Edax's ``-n``. Edax defaults to every CPU; we default to 1 so parallel
        data workers don't fight over cores and a search is reproducible. ``timeout`` is in
        seconds per answer; ``None`` scales it with the level (:func:`default_timeout`).
        ``hash_bits`` is Edax's ``-h``, fixed for the life of the process; ``None`` picks it from
        the starting level (:func:`default_hash_bits`). ``book=False`` turns off Edax's opening
        book, which it otherwise plays from whenever the position is in it, at any level."""
        self.exe = (binary or find_edax()).resolve()
        self.threads = threads
        self.hash_bits = hash_bits if hash_bits is not None else default_hash_bits(level)
        self.book = book
        self._timeout = timeout
        self.level = level
        self.restarts = 0
        self.proc: subprocess.Popen[str] | None = None
        self._start()

    @property
    def timeout(self) -> float:
        return self._timeout if self._timeout is not None else default_timeout(self.level)

    def _start(self) -> None:
        # Edax looks for data/eval.dat relative to its working directory.
        self.proc = subprocess.Popen(
            [
                str(self.exe),
                "-nboard",
                "-n",
                str(self.threads),
                "-h",
                str(self.hash_bits),
                "-book-usage",
                "on" if self.book else "off",
            ],
            cwd=self.exe.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=_pump, args=(self.proc.stdout, self._lines), daemon=True).start()
        self._send("nboard 1")
        self._send(f"set depth {self.level}")

    def _restart(self) -> None:
        self._kill()
        self.restarts += 1
        self._start()

    def _send(self, cmd: str) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:
            raise EdaxError(f"Edax exited (writing {cmd.split()[0]!r})") from e

    def _readline(self, deadline: float) -> str:
        left = deadline - time.monotonic()
        try:
            line = self._lines.get(timeout=max(left, 0.0))
        except queue.Empty:
            raise EdaxTimeout(f"no answer from Edax level {self.level} in {self.timeout:.0f}s") from None
        if line is _EOF:
            raise EdaxError("Edax exited")
        return line

    def set_level(self, level: int) -> None:
        if level != self.level:
            self.level = level
            try:
                self._send(f"set depth {level}")
            except EdaxError:
                pass  # the process is gone; the next best() restarts it at this level

    def _ask(self, pos: Position) -> EdaxMove:
        # No ping round trip: Edax reads stdin in order, and the only "===" line it writes is the
        # answer to this "go" (a timed-out search is never read from again: the process is
        # restarted).
        self._send(f"set game {to_ggf(pos)}")
        self._send("go")
        deadline = time.monotonic() + self.timeout
        while True:
            got = parse_go_reply(self._readline(deadline))
            if got is not None:
                return got

    def best(self, pos: Position) -> EdaxMove:
        if not pos.legal():
            return EdaxMove(PASS, None)
        try:
            return self._ask(pos)
        except EdaxError:
            self._restart()
            return self._ask(pos)

    def _kill(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        for f in (proc.stdin, proc.stdout):
            try:
                if f is not None:
                    f.close()
            except OSError:
                pass

    def close(self) -> None:
        """Ask Edax to quit; kill it if it hasn't within 5 s. Safe to call twice."""
        proc = self.proc
        if proc is None:
            return
        try:
            self._send("quit")
            proc.wait(timeout=5)
        except (EdaxError, subprocess.TimeoutExpired):
            pass
        self._kill()

    def __del__(self) -> None:
        try:
            self._kill()
        except Exception:
            pass

    def __enter__(self) -> Edax:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
