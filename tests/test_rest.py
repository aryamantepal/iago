import gzip
import json
import random

import numpy as np
import pytest

from iago.arena import match, play_game, random_openings, wilson
from iago.board import PASS, Position, legal_mask, parse_sq
from iago.edax import parse_go_reply, to_ggf
from iago.encode import apply_sym, encode, sym_move
from iago.llm import LLMPlayer
from iago.players import GreedyPlayer, RandomPlayer


def plane_bits(plane: np.ndarray) -> int:
    return sum(1 << i for i, v in enumerate(plane.reshape(-1)) if v > 0.5)


def random_position(rng, plies):
    p = Position.initial()
    for _ in range(plies):
        if p.is_over():
            break
        p = p.play(rng.choice(p.legal_moves()))
    return p


def test_symmetries_preserve_rules_and_moves():
    rng = random.Random(1)
    for _ in range(50):
        p = random_position(rng, rng.randrange(0, 40))
        x = encode(p)
        for k in range(8):
            t = apply_sym(x, k)
            me, opp = plane_bits(t[0]), plane_bits(t[1])
            assert plane_bits(t[2]) == legal_mask(me, opp)
            for sq in range(64):
                if x[0].reshape(-1)[sq]:
                    assert t[0].reshape(-1)[sym_move(sq, k)] == 1
    assert sym_move(PASS, 3) == PASS
    assert (
        len({tuple(apply_sym(encode(Position.initial().play(parse_sq("f5"))), k).ravel()) for k in range(8)})
        == 8
    )


def test_play_and_match_are_paired():
    ops = random_openings(5, 4, seed=0)
    assert len({o.to_str() for o in ops}) == 5
    res = match(GreedyPlayer(1), RandomPlayer(2), ops)
    assert res.games == 10 and res.wins + res.draws + res.losses == 10
    assert res.score > 0.5  # greedy should beat random on most of 10 games
    g = play_game(RandomPlayer(0), RandomPlayer(1), Position.initial())
    assert -64 <= g.black_diff <= 64


def test_wilson():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-9


def test_edax_reply_parsing():
    # Lines copied from Edax 786421f in -nboard mode.
    assert parse_go_reply("=== f5 0.00 0.0").move == parse_sq("f5")
    got = parse_go_reply("=== d6 -1.00 0.0")
    assert got.move == parse_sq("d6") and got.score == -1.0
    assert parse_go_reply("=== c5 12.00 0.3").score == 12.0
    for other in ("status Edax is thinking", "nodestats 14969 0.00", "set myname Edax8", "pong 1"):
        assert parse_go_reply(other) is None
    # Older or other NBoard engines.
    assert parse_go_reply("=== F5/2.50/0.01").score == 2.5
    assert parse_go_reply("=== c4").score is None
    assert parse_go_reply("=== PA").move == PASS
    ggf = to_ggf(Position.initial())
    assert "BO[8 " in ggf and ggf.count("*") >= 2


def test_llm_reply_parsing():
    legal = Position.initial().legal_moves()
    assert LLMPlayer.parse("I think d3 is good, but f5 is better. f5", legal) == parse_sq("f5")
    assert LLMPlayer.parse("a1", legal) is None
    assert LLMPlayer.parse("Move: E6.", legal) == parse_sq("e6")


def test_model_and_train_smoke(tmp_path):
    torch = pytest.importorskip("torch")
    from iago import train
    from iago.board import sq_name
    from iago.model import NetPlayer, OthelloNet, load, n_params

    assert n_params(OthelloNet()) < 1_000_000
    # Tiny dataset labelled by the greedy player, so the pipeline runs without Edax.
    rng = random.Random(0)
    g = GreedyPlayer(0)
    with gzip.open(tmp_path / "shard.jsonl.gz", "wt") as f:
        for _ in range(200):
            p = random_position(rng, rng.randrange(0, 50))
            if p.is_over() or p.legal_moves() == [PASS]:
                continue
            f.write(json.dumps({"pos": p.to_str(), "move": sq_name(g.choose(p)), "score": None}) + "\n")
    out = tmp_path / "run"
    train.main(
        [
            "--data",
            str(tmp_path / "*.jsonl.gz"),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--channels",
            "8",
            "--blocks",
            "1",
            "--batch",
            "64",
        ]
    )
    player = NetPlayer(load(str(out / "best.pt")))
    assert n_params(load(str(out / "last.pt"))) == n_params(player.model)
    res = match(player, RandomPlayer(3), random_openings(3, 4, seed=1))
    assert res.games == 6
    torch.manual_seed(0)


def test_train_validates_on_heldout_games(tmp_path, capsys):
    pytest.importorskip("torch")
    from iago import train
    from iago.board import sq_name

    rng = random.Random(1)
    g = GreedyPlayer(0)
    for name, n in (("train", 120), ("heldout", 30)):
        with gzip.open(tmp_path / f"{name}.jsonl.gz", "wt") as f:
            k = 0
            while k < n:
                p = random_position(rng, rng.randrange(0, 50))
                if p.is_over() or p.legal_moves() == [PASS]:
                    continue
                f.write(json.dumps({"pos": p.to_str(), "move": sq_name(g.choose(p)), "score": 1.0}) + "\n")
                k += 1
    args = ["--data", str(tmp_path / "train.jsonl.gz"), "--epochs", "1"]
    args += ["--channels", "8", "--blocks", "1", "--batch", "64"]
    train.main([*args, "--out", str(tmp_path / "a"), "--val-data", str(tmp_path / "heldout.jsonl.gz")])
    assert "120 train / 30 val positions" in capsys.readouterr().out
    train.main(
        [
            *args,
            "--out",
            str(tmp_path / "b"),
            "--val-data",
            str(tmp_path / "nothing-*.jsonl.gz"),
            "--val-frac",
            "0.1",
        ]
    )
    assert "by position instead" in capsys.readouterr().out
