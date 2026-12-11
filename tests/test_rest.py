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
    assert parse_go_reply("=== F5/2.50/0.01").move == parse_sq("f5")
    assert parse_go_reply("=== F5/2.50/0.01").score == 2.5
    assert parse_go_reply("=== c4").score is None
    assert parse_go_reply("=== PA").move == PASS
    assert parse_go_reply("status thinking") is None
    ggf = to_ggf(Position.initial())
    assert "BO[8 " in ggf and ggf.count("*") >= 2


def test_llm_reply_parsing():
    legal = Position.initial().legal_moves()
    assert LLMPlayer.parse("I think d3 is good, but f5 is better. f5", legal) == parse_sq("f5")
    assert LLMPlayer.parse("a1", legal) is None
    assert LLMPlayer.parse("Move: E6.", legal) == parse_sq("e6")


def test_llm_cost_and_timing(monkeypatch):
    monkeypatch.delenv("IAGO_LLM_PRICE_IN", raising=False)
    monkeypatch.delenv("IAGO_LLM_PRICE_OUT", raising=False)
    p = LLMPlayer("m")
    p.prompt_tokens, p.completion_tokens = 1_000_000, 500_000
    assert p.stats()["usd"] is None  # no price set: report None, never a guess
    monkeypatch.setenv("IAGO_LLM_PRICE_IN", "2")
    monkeypatch.setenv("IAGO_LLM_PRICE_OUT", "8")
    p = LLMPlayer("m")
    p.prompt_tokens, p.completion_tokens = 1_000_000, 500_000
    assert abs(p.stats()["usd"] - 6.0) < 1e-9
    assert p.stats()["sec_per_move"] is None  # no moves yet
    p.moves, p.seconds = 4, 2.0
    assert p.stats()["sec_per_move"] == 0.5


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
    out = tmp_path / "net.pt"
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
    player = NetPlayer(load(str(out)))
    res = match(player, RandomPlayer(3), random_openings(3, 4, seed=1))
    assert res.games == 6
    torch.manual_seed(0)
