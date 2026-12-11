"""Runs only where Edax is installed (scripts/install_edax.sh, or IAGO_EDAX).

With IAGO_REQUIRE_EDAX=1 (set in CI), a missing Edax is a failure, not a skip."""

import os
import random

import pytest

from iago.arena import match, random_openings
from iago.board import PASS, Position, parse_sq
from iago.players import EdaxPlayer, GreedyPlayer

edax = pytest.importorskip("iago.edax")
try:
    edax.find_edax()
except FileNotFoundError:
    if os.environ.get("IAGO_REQUIRE_EDAX") == "1":
        raise
    pytest.skip("Edax not installed", allow_module_level=True)


@pytest.fixture(scope="module")
def engine():
    with edax.Edax(6) as e:
        yield e


def test_opening_moves_are_legal(engine):
    p = Position.initial()
    for _ in range(20):
        m = engine.best(p).move
        assert m in p.legal_moves()
        p = p.play(m)


def test_eval_is_from_side_to_move(engine):
    # Black owns all but a few h-file squares. Black can take h1 (flipping h2, h3), and white can
    # take h5 (flipping h4), so both sides have a move, and black is winning either way.
    rows = ["XXXXXXX-", "XXXXXXXO", "XXXXXXXO", "XXXXXXXX", "XXXXXXX-", "XXXXXXX-", "XXXXXXX-", "XXXXXXX-"]
    board = "".join(rows)
    black_to_move = Position.from_str(board + " X")
    white_to_move = Position.from_str(board + " O")
    assert black_to_move.legal() and white_to_move.legal()
    assert engine.best(black_to_move).score > 30
    assert engine.best(white_to_move).score < -30


def test_level_changes_and_white_to_move(engine):
    engine.set_level(1)
    p = Position.initial().play(parse_sq("f5"))
    assert engine.best(p).move in p.legal_moves()
    engine.set_level(6)


def test_edax_beats_greedy():
    edax4 = EdaxPlayer(4)
    try:
        res = match(edax4, GreedyPlayer(0), random_openings(5, 6, seed=0))
    finally:
        edax4.close()
    assert res.score >= 0.9, res.line()


def solve(p, alpha=-64, beta=64):
    """Plain alpha-beta to the end of the game: the final disc difference for the side to move."""
    if p.is_over():
        return p.disc_diff()
    moves = p.legal_moves()
    if moves == [PASS]:
        return -solve(p.play(PASS), -beta, -alpha)
    best = -65
    for m in moves:
        v = -solve(p.play(m), -beta, -alpha)
        best = max(best, v)
        alpha = max(alpha, v)
        if alpha >= beta:
            break
    return best


def test_exact_labels_match_brute_force():
    # #12: at 10 or fewer empties the exact label must equal a full minimax in Python, and the
    # labelled move must achieve it.
    from iago.datagen import Labeler

    rng = random.Random(12)
    positions = []
    while len(positions) < 30:
        p, target = Position.initial(), rng.randrange(4, 11)
        while not p.is_over() and p.empties() > target:
            p = p.play(rng.choice(p.legal_moves()))
        if not p.is_over() and p.legal() and p.empties() <= 10:
            positions.append(p)
    with Labeler(8, 18) as lab:
        for p in positions:
            r = lab.label(p)
            assert r["exact"] and r["empties"] <= 10
            want = solve(p)
            assert r["score"] == want, (p.to_str(), r)
            assert -solve(p.play(parse_sq(r["move"]))) == want
