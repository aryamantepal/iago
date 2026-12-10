"""Position -> network input, and the eight board symmetries for augmentation.

Input planes (3, 8, 8), float32, from the side to move's view:
0 my discs, 1 opponent discs, 2 legal moves. Plane index ``[r, c]`` is square
``r * 8 + c``. The network never sees colour: Othello is colour-symmetric once
you know who is to move.
"""

from __future__ import annotations

import numpy as np

from .board import PASS, Position

N_PLANES = 3


def bits_to_plane(b: int) -> np.ndarray:
    arr = np.frombuffer(b.to_bytes(8, "little"), dtype=np.uint8)
    return np.unpackbits(arr, bitorder="little").reshape(8, 8).astype(np.float32)


def encode(pos: Position) -> np.ndarray:
    return np.stack([bits_to_plane(pos.me), bits_to_plane(pos.opp), bits_to_plane(pos.legal())])


def _sym_index(k: int) -> np.ndarray:
    """perm[sq] = where square sq goes under symmetry k (0..7)."""
    idx = np.arange(64).reshape(8, 8)
    t = np.rot90(idx, k % 4)
    if k >= 4:
        t = t.T
    # t[r, c] holds the original square now at (r, c); invert it.
    perm = np.empty(64, dtype=np.int64)
    perm[t.reshape(-1)] = np.arange(64)
    return perm


SYMS = [_sym_index(k) for k in range(8)]


def apply_sym(planes: np.ndarray, k: int) -> np.ndarray:
    t = np.rot90(planes, k % 4, axes=(-2, -1))
    if k >= 4:
        t = np.swapaxes(t, -1, -2)
    return np.ascontiguousarray(t)


def sym_move(move: int, k: int) -> int:
    return move if move == PASS else int(SYMS[k][move])
