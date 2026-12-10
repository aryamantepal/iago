import random

import pytest

from iago.board import PASS, Position, flips, parse_sq, perft, popcount, sq_name


def test_initial_moves():
    p = Position.initial()
    assert sorted(sq_name(m) for m in p.legal_moves()) == ["c4", "d3", "e6", "f5"]


# Published Othello perft counts from the standard start.
@pytest.mark.parametrize("depth,count", [(1, 4), (2, 12), (3, 56), (4, 244), (5, 1396), (6, 8200)])
def test_perft(depth, count):
    assert perft(Position.initial(), depth) == count


@pytest.mark.slow
def test_perft_deep():
    assert perft(Position.initial(), 7) == 55092


def test_square_names_round_trip():
    for sq in range(64):
        assert parse_sq(sq_name(sq)) == sq
    assert parse_sq("pass") == PASS


def test_str_round_trip():
    p = Position.initial().play(parse_sq("f5")).play(parse_sq("d6"))
    assert Position.from_str(p.to_str()) == p


def test_random_games_keep_invariants():
    rng = random.Random(0)
    for _ in range(200):
        p = Position.initial()
        while not p.is_over():
            moves = p.legal_moves()
            m = rng.choice(moves)
            before = popcount(p.me | p.opp)
            if m != PASS:
                f = flips(p.me, p.opp, m)
                assert f and not f & ~p.opp
            q = p.play(m)
            assert q.me & q.opp == 0
            assert popcount(q.me | q.opp) == before + (0 if m == PASS else 1)
            assert q.color != p.color
            p = q
        assert p.legal_moves() == []
        assert -64 <= p.disc_diff() <= 64


def test_cannot_pass_with_moves():
    with pytest.raises(ValueError):
        Position.initial().play(PASS)
