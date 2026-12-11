"""iago data-check and the symmetry-canonical keys."""

import gzip
import json
import random

import numpy as np
import pytest

from iago import dataset
from iago.board import Position, legal_mask, sq_name
from iago.encode import SYMS
from iago.players import GreedyPlayer


def slow_sym(b: int, k: int) -> int:
    return sum(1 << int(SYMS[k][sq]) for sq in range(64) if b >> sq & 1)


def random_position(rng, plies):
    p = Position.initial()
    for _ in range(plies):
        if p.is_over():
            break
        p = p.play(rng.choice(p.legal_moves()))
    return p


def test_bit_symmetries_are_the_eight_board_symmetries():
    rng = random.Random(0)
    boards = [rng.getrandbits(64) for _ in range(50)] + [1, 1 << 63, 0x8100000000000081]
    fast = dataset.symmetries(np.array(boards, dtype=np.uint64))
    for i, b in enumerate(boards):
        assert {int(f[i]) for f in fast} == {slow_sym(b, k) for k in range(8)}


def test_canonical_key_is_symmetry_invariant_and_keeps_rules():
    rng = random.Random(1)
    for _ in range(30):
        p = random_position(rng, rng.randrange(1, 50))
        me = np.array([slow_sym(p.me, k) for k in range(8)], dtype=np.uint64)
        opp = np.array([slow_sym(p.opp, k) for k in range(8)], dtype=np.uint64)
        keys = dataset.canonical_keys(me, opp)
        assert len(np.unique(keys)) == 1
        # The key is itself one of the images, so it is a real position with the same mobility.
        k_me, k_opp = int(keys[0]["me"]), int(keys[0]["opp"])
        assert bin(legal_mask(k_me, k_opp)).count("1") == bin(p.legal()).count("1")
    a, b = Position.initial(), Position.initial().play(0o45)  # f5
    assert dataset.canonical_keys([a.me], [a.opp])[0] != dataset.canonical_keys([b.me], [b.opp])[0]


def write_shard(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r)) + "\n")


def good_rows(n=40, seed=2):
    rng, g, rows = random.Random(seed), GreedyPlayer(0), []
    while len(rows) < n:
        p = random_position(rng, rng.randrange(0, 58))
        if p.is_over() or not p.legal():
            continue
        exact = p.empties() <= 18
        rows.append(
            {
                "pos": p.to_str(),
                "move": sq_name(g.choose(p)),
                "score": 2.0 if exact else 1.5,
                "level": 60 if exact else 8,
                "empties": p.empties(),
                "exact": exact,
            }
        )
    return rows


def test_check_accepts_good_shards_and_reports(tmp_path, capsys):
    rows = good_rows()
    write_shard(tmp_path / "shard-0-000.jsonl.gz", rows[:20])
    write_shard(tmp_path / "shard-0-001.jsonl.gz", rows[20:] + rows[:5])  # 5 exact repeats
    dataset.main([str(tmp_path / "*.jsonl.gz"), "--json", str(tmp_path / "stats.json")])
    out = capsys.readouterr().out
    assert "45 lines, 0 invalid" in out and "duplicate rate" in out and "corner" in out
    st = json.loads((tmp_path / "stats.json").read_text())
    assert sum(st["phases"].values()) == 45
    assert st["exact_share"] == pytest.approx(sum(r["exact"] for r in rows + rows[:5]) / 45)
    assert st["duplicate_rate"] >= 5 / 45 - 1e-9
    assert sum(st["move_classes"].values()) == 45


def test_symmetric_copies_count_as_duplicates(tmp_path):
    p = Position.initial().play(0o45)
    rows = []
    for k in range(8):
        me, opp = slow_sym(p.me, k), slow_sym(p.opp, k)
        q = Position(me, opp, p.color)
        rows.append({"pos": q.to_str(), "move": sq_name(q.legal_moves()[0]), "score": 0.0})
    write_shard(tmp_path / "s.jsonl.gz", rows)
    st = dataset.check(str(tmp_path / "s.jsonl.gz"))
    assert st.invalid == 0 and st.unique == 1


@pytest.mark.parametrize(
    "bad, reason",
    [
        ("{not json", "not JSON"),
        ({"move": "d3"}, "no 'pos'"),
        ({"pos": Position.initial().to_str(), "move": "a1", "score": 0}, "not legal"),
        ({"pos": Position.initial().to_str(), "move": "d3", "score": 70}, "outside"),
        ({"pos": Position.initial().to_str(), "move": "d3", "score": 1.5, "exact": True}, "whole number"),
        ({"pos": Position.initial().to_str(), "move": "d3", "score": 0, "empties": 59}, "empties"),
        ({"pos": "X" * 64 + " X", "move": "d3"}, "no square"),
    ],
)
def test_check_rejects_bad_lines(tmp_path, capsys, bad, reason):
    write_shard(tmp_path / "s.jsonl.gz", good_rows(5) + [bad])
    with pytest.raises(SystemExit) as e:
        dataset.main([str(tmp_path / "*.jsonl.gz")])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "1 invalid" in out and reason in out and "s.jsonl.gz:6:" in out


def test_no_files_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        dataset.main([str(tmp_path / "*.jsonl.gz")])


def sym_pos(p, k):
    return Position(slow_sym(p.me, k), slow_sym(p.opp, k), p.color)


def row(p, level=8, exact=False, game="g", move=None):
    return {
        "pos": p.to_str(),
        "move": move or sq_name(p.legal_moves()[0]),
        "score": 0.0,
        "level": 60 if exact else level,
        "exact": exact,
        "game": game,
    }


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def test_dedup_keeps_deepest_then_first_and_drops_heldout_positions(tmp_path):
    rng = random.Random(5)
    a, b, c, d = (random_position(rng, n) for n in (10, 20, 30, 12))
    for p in (a, b, c, d):
        assert p.legal()
    train = [
        row(a, game="t1"),
        row(sym_pos(a, 3), exact=True, game="t1"),  # deeper: wins over the first line
        row(b, game="t1"),
        row(sym_pos(b, 5), game="t2"),  # same depth: the first line wins
        row(c, game="t2"),
        row(d, level=8, game="t2"),
        row(d, level=12, game="t3"),
    ]
    held = [row(sym_pos(c, 6), game="h1"), row(c, game="h1")]
    write_shard(tmp_path / "shard-0-000.jsonl.gz", train)
    write_shard(tmp_path / "heldout-0-000.jsonl.gz", held)
    counts = dataset.dedup(str(tmp_path / "*.jsonl.gz"), str(tmp_path / "final"))
    got_train = read(tmp_path / "final" / "train.jsonl.gz")
    got_held = read(tmp_path / "final" / "heldout.jsonl.gz")
    assert got_train == [train[1], train[2], train[6]]
    assert got_held == [held[0]]
    assert counts["train_dropped_as_heldout"] == 1 and counts["lines_in"] == 9
    assert json.loads((tmp_path / "final" / "dedup.json").read_text())["train_out"] == 3
    st = dataset.check(str(tmp_path / "final" / "*.jsonl.gz"))
    assert st.invalid == 0 and st.duplicate_rate == 0 and st.heldout == 1


def test_check_flags_a_game_in_both_splits(tmp_path):
    rows = good_rows(4)
    write_shard(tmp_path / "shard-0-000.jsonl.gz", [{**r, "game": "x"} for r in rows[:2]])
    write_shard(tmp_path / "heldout-0-000.jsonl.gz", [{**r, "game": "x"} for r in rows[2:]])
    st = dataset.check(str(tmp_path / "*.jsonl.gz"))
    assert st.invalid == 2 and "both the training and held-out" in st.errors[0]
