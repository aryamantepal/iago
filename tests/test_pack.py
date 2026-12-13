import gzip
import json
import random

import numpy as np
import pytest

from iago import pack
from iago.board import PASS, Position, parse_sq, sq_name
from iago.cli import main as cli
from iago.encode import apply_sym, encode, sym_move
from iago.players import GreedyPlayer


def write_shards(tmp_path, n_train=1000, n_held=50, seed=0):
    """Positions from random games, labelled by the greedy player; every third has no score."""
    rng = random.Random(seed)
    g = GreedyPlayer(0)
    positions = []
    for name, n in (("train", n_train), ("heldout", n_held)):
        with gzip.open(tmp_path / f"{name}.jsonl.gz", "wt") as f:
            k = 0
            while k < n:
                p = Position.initial()
                for _ in range(rng.randrange(0, 58)):
                    if p.is_over():
                        break
                    p = p.play(rng.choice(p.legal_moves()))
                if p.is_over() or p.legal_moves() == [PASS]:
                    continue
                score = None if k % 3 == 0 else rng.randrange(-64, 65)
                r = {"pos": p.to_str(), "move": sq_name(g.choose(p)), "score": score, "exact": k % 5 == 0}
                f.write(json.dumps(r) + "\n")
                positions.append((p, r))
                k += 1
    return positions


def test_pack_round_trip_equals_encode(tmp_path):
    positions = write_shards(tmp_path)
    out = tmp_path / "packed.npz"
    cli(["pack", str(tmp_path / "*.jsonl.gz"), "--out", str(out)])
    a = pack.load(str(out))
    assert len(a["me"]) == 1050
    assert {k: a[k].dtype.name for k in pack.FIELDS} == {
        "me": "uint64",
        "opp": "uint64",
        "legal": "uint64",
        "move": "int8",
        "score": "float16",
        "exact": "uint8",
        "phase": "uint8",
        "split": "uint8",
    }
    # Files are read in path order: heldout.jsonl.gz before train.jsonl.gz.
    held, train = positions[1000:], positions[:1000]
    expected = encode_all([p for p, _ in held + train])
    np.testing.assert_array_equal(pack.planes_numpy(a["me"], a["opp"], a["legal"]), expected)
    assert a["split"].tolist() == [1] * 50 + [0] * 1000
    rows = [r for _, r in held + train]
    assert a["move"].tolist() == [parse_sq(r["move"]) for r in rows]
    assert np.isnan(a["score"][[i for i, r in enumerate(rows) if r["score"] is None]]).all()
    with_score = [i for i, r in enumerate(rows) if r["score"] is not None]
    assert a["score"][with_score].tolist() == [rows[i]["score"] for i in with_score]
    assert a["exact"].tolist() == [int(r["exact"]) for r in rows]
    assert a["phase"].tolist() == [pack.phase_id(Position.from_str(r["pos"]).empties()) for r in rows]


def test_planes_torch_and_augment_match_numpy(tmp_path):
    torch = pytest.importorskip("torch")
    from iago.train import DeviceData

    positions = write_shards(tmp_path, n_train=300, n_held=0, seed=1)
    a = pack.read(str(tmp_path / "train.jsonl.gz"))
    data = DeviceData(a, "cpu")
    idx = torch.arange(len(data))
    x, y, v, hv = data.batch(idx)
    np.testing.assert_array_equal(x.numpy(), encode_all([p for p, _ in positions]))
    assert hv.tolist() == [r["score"] is not None for _, r in positions]
    sym = torch.arange(len(data)) % 8
    xs, ys, _, _ = data.batch(idx, sym)
    for i, (p, r) in enumerate(positions):
        k = i % 8
        np.testing.assert_array_equal(xs[i].numpy(), apply_sym(encode(p), k))
        assert int(ys[i]) == sym_move(parse_sq(r["move"]), k)


def test_train_reads_packed_file(tmp_path, capsys):
    pytest.importorskip("torch")
    from iago import train

    write_shards(tmp_path, n_train=200, n_held=40, seed=2)
    out = tmp_path / "packed.npz"
    pack.main([str(tmp_path / "*.jsonl.gz"), "--out", str(out)])
    assert "sha256" in capsys.readouterr().out
    args = ["--data", str(out), "--out", str(tmp_path / "net.pt"), "--epochs", "1"]
    train.main([*args, "--channels", "8", "--blocks", "1", "--batch", "64"])
    assert "200 train / 40 val positions" in capsys.readouterr().out


def encode_all(positions):
    return np.stack([encode(p) for p in positions])
