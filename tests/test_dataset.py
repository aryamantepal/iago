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
