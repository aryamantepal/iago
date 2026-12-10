"""Othello rules on 64-bit bitboards.

Square ``i`` is column ``i % 8`` (a..h) and row ``i // 8`` (1..8), so a1 is 0,
h1 is 7 and h8 is 63. Row 1 is drawn at the top, as in standard Othello
notation. Black moves first.

A :class:`Position` stores the stones of the side to move (``me``) and of the
other side (``opp``), plus whose turn it is. Every function is pure: a move
returns a new position.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

FULL = (1 << 64) - 1
NOT_A = 0xFEFEFEFEFEFEFEFE  # clears column a
NOT_H = 0x7F7F7F7F7F7F7F7F  # clears column h

# (shift, mask applied after the shift)
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (1, NOT_A),  # east
    (-1, NOT_H),  # west
    (8, FULL),  # south (towards row 8)
    (-8, FULL),  # north
    (9, NOT_A),  # south-east
    (7, NOT_H),  # south-west
    (-7, NOT_A),  # north-east
    (-9, NOT_H),  # north-west
)

BLACK = 0
WHITE = 1
PASS = -1  # the move a side plays when it has no legal square


def _shift(b: int, d: int, mask: int) -> int:
    if d > 0:
        return (b << d) & mask & FULL
    return (b >> -d) & mask


def legal_mask(me: int, opp: int) -> int:
    """Bitboard of the squares where ``me`` may play."""
    empty = ~(me | opp) & FULL
    moves = 0
    for d, mask in DIRECTIONS:
        x = _shift(me, d, mask) & opp
        for _ in range(5):
            x |= _shift(x, d, mask) & opp
        moves |= _shift(x, d, mask) & empty
    return moves


def flips(me: int, opp: int, sq: int) -> int:
    """Bitboard of the stones that playing ``sq`` turns over (0 if illegal)."""
    bit = 1 << sq
    if (me | opp) & bit:
        return 0
    out = 0
    for d, mask in DIRECTIONS:
        f = 0
        x = _shift(bit, d, mask)
        while x & opp:
            f |= x
            x = _shift(x, d, mask)
        if x & me:
            out |= f
    return out


def squares(b: int) -> Iterator[int]:
    while b:
        low = b & -b
        yield low.bit_length() - 1
        b ^= low


def popcount(b: int) -> int:
    return b.bit_count()


def sq_name(sq: int) -> str:
    if sq == PASS:
        return "pass"
    return "abcdefgh"[sq % 8] + str(sq // 8 + 1)


def parse_sq(text: str) -> int:
    t = text.strip().lower()
    if t in ("pass", "ps", "--", "pa"):
        return PASS
    if len(t) != 2 or t[0] not in "abcdefgh" or t[1] not in "12345678":
        raise ValueError(f"not a square: {text!r}")
    return (int(t[1]) - 1) * 8 + "abcdefgh".index(t[0])


@dataclass(frozen=True, slots=True)
class Position:
    me: int
    opp: int
    color: int  # colour of the side to move: BLACK or WHITE

    @staticmethod
    def initial() -> Position:
        # d4 and e5 white, d5 and e4 black; black to move.
        black = (1 << parse_sq("d5")) | (1 << parse_sq("e4"))
        white = (1 << parse_sq("d4")) | (1 << parse_sq("e5"))
        return Position(black, white, BLACK)

    @property
    def black(self) -> int:
        return self.me if self.color == BLACK else self.opp

    @property
    def white(self) -> int:
        return self.opp if self.color == BLACK else self.me

    def legal(self) -> int:
        return legal_mask(self.me, self.opp)

    def legal_moves(self) -> list[int]:
        """Legal squares, or ``[PASS]`` when the side must pass (and the game is not over)."""
        m = self.legal()
        if m:
            return list(squares(m))
        if legal_mask(self.opp, self.me):
            return [PASS]
        return []

    def is_over(self) -> bool:
        return not self.legal() and not legal_mask(self.opp, self.me)

    def play(self, sq: int) -> Position:
        if sq == PASS:
            if self.legal():
                raise ValueError("cannot pass with a legal move available")
            return Position(self.opp, self.me, 1 - self.color)
        f = flips(self.me, self.opp, sq)
        if not f:
            raise ValueError(f"illegal move {sq_name(sq)}")
        me = self.me | f | (1 << sq)
        opp = self.opp & ~f
        return Position(opp, me, 1 - self.color)

    def empties(self) -> int:
        return 64 - popcount(self.me | self.opp)

    def disc_diff(self) -> int:
        """Final score from the side to move's view, with empties to the winner (WOF rule)."""
        a, b = popcount(self.me), popcount(self.opp)
        e = 64 - a - b
        if a > b:
            return a - b + e
        if b > a:
            return a - b - e
        return 0

    def to_str(self) -> str:
        """64 chars, a1..h8, 'X' black, 'O' white, '-' empty, then a space and the side to move."""
        cells = []
        for i in range(64):
            bit = 1 << i
            cells.append("X" if self.black & bit else "O" if self.white & bit else "-")
        return "".join(cells) + " " + ("X" if self.color == BLACK else "O")

    @staticmethod
    def from_str(text: str) -> Position:
        board, side = text.split()[:2]
        if len(board) != 64:
            raise ValueError("board must have 64 cells")
        black = white = 0
        for i, c in enumerate(board):
            if c in "Xx*":
                black |= 1 << i
            elif c in "Oo":
                white |= 1 << i
        color = BLACK if side.upper() in ("X", "B", "*") else WHITE
        return Position(black, white, BLACK) if color == BLACK else Position(white, black, WHITE)

    def pretty(self) -> str:
        legal = self.legal()
        rows = ["  a b c d e f g h"]
        for r in range(8):
            line = [str(r + 1)]
            for c in range(8):
                bit = 1 << (r * 8 + c)
                if self.black & bit:
                    line.append("X")
                elif self.white & bit:
                    line.append("O")
                elif legal & bit:
                    line.append("*")
                else:
                    line.append(".")
            rows.append(" ".join(line))
        return "\n".join(rows)


def perft(pos: Position, depth: int) -> int:
    """Leaf count at ``depth`` plies; a pass counts as a ply, a finished game as one leaf."""
    if depth == 0:
        return 1
    moves = pos.legal_moves()
    if not moves:
        return 1
    if depth == 1:
        return len(moves)
    return sum(perft(pos.play(m), depth - 1) for m in moves)
