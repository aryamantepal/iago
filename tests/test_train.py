import json
import os
import signal

import numpy as np
import pytest

from iago import pack

torch = pytest.importorskip("torch")
from iago import train  # noqa: E402
from iago.model import load  # noqa: E402


@pytest.fixture
def packed(tmp_path):
    """400 training and 80 held-out positions with random legal moves and scores, packed."""
    from iago.board import PASS, Position

    rng = np.random.default_rng(0)
    cols = {k: [] for k in pack.FIELDS}
    while len(cols["me"]) < 480:
        p = Position.initial()
        for _ in range(int(rng.integers(0, 58))):
            if p.is_over():
                break
            moves = p.legal_moves()
            p = p.play(moves[int(rng.integers(len(moves)))])
        if p.is_over() or p.legal_moves() == [PASS]:
            continue
        moves = p.legal_moves()
        cols["me"].append(p.me)
        cols["opp"].append(p.opp)
        cols["legal"].append(p.legal())
        cols["move"].append(moves[int(rng.integers(len(moves)))])
        cols["score"].append(np.nan if len(cols["me"]) % 4 == 0 else float(rng.integers(-64, 65)))
        cols["exact"].append(0)
        cols["phase"].append(pack.phase_id(p.empties()))
        cols["split"].append(len(cols["me"]) > 400)
    types = dict(me=np.uint64, opp=np.uint64, legal=np.uint64, move=np.int8, score=np.float16)
    arrays = {k: np.array(v, dtype=types.get(k, np.uint8)) for k, v in cols.items()}
    path = str(tmp_path / "packed.npz")
    pack.save(arrays, path)
    return path


def run(packed, out, *extra):
    args = ["--data", packed, "--out", str(out), "--channels", "8", "--blocks", "1", "--batch", "32"]
    train.main([*args, "--steps", "50", "--eval-every", "10", *extra])


def metrics(out):
    with open(out / "metrics.jsonl") as f:
        return [json.loads(line) for line in f]


def params(path):
    return {k: v.clone() for k, v in load(str(path)).state_dict().items()}


def test_resume_matches_one_run(packed, tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        compare_resume(packed, tmp_path)
    finally:
        torch.set_num_threads(threads)


def compare_resume(packed, tmp_path):
    run(packed, tmp_path / "one")
    run(packed, tmp_path / "two", "--stop-after", "25")
    assert metrics(tmp_path / "two")[-1]["step"] == 25
    run(packed, tmp_path / "two", "--resume")
    one, two = metrics(tmp_path / "one"), metrics(tmp_path / "two")
    assert [m["step"] for m in one] == [10, 20, 30, 40, 50]
    assert [m["step"] for m in two] == [10, 20, 25, 30, 40, 50]
    assert two[-1]["loss"] == pytest.approx(one[-1]["loss"], abs=1e-6)
    assert two[-1]["val_top1"] == one[-1]["val_top1"]
    a, b = params(tmp_path / "one" / "last.pt"), params(tmp_path / "two" / "last.pt")
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=1e-6)


def test_metrics_and_checkpoints(packed, tmp_path):
    run(packed, tmp_path / "r")
    m = metrics(tmp_path / "r")[-1]
    assert set(m) >= {
        "step",
        "loss",
        "policy_loss",
        "value_loss",
        "lr",
        "val_top1",
        "val_top1_by_phase",
        "val_value_mae_discs",
        "steps_per_s",
    }
    assert set(m["val_top1_by_phase"]) == set(pack.PHASES)
    assert 0 <= m["val_top1"] <= 1 and m["val_value_mae_discs"] >= 0
    best = torch.load(tmp_path / "r" / "best.pt", weights_only=True)
    assert best["meta"]["best_val_top1"] == max(x["val_top1"] for x in metrics(tmp_path / "r"))
    assert "opt" not in best and "opt" in torch.load(tmp_path / "r" / "last.pt", weights_only=False)


def test_refuses_to_overwrite_or_resume_other_settings(packed, tmp_path):
    run(packed, tmp_path / "r", "--stop-after", "10")
    with pytest.raises(SystemExit, match="--resume"):
        run(packed, tmp_path / "r")
    with pytest.raises(SystemExit, match="other settings"):
        run(packed, tmp_path / "r", "--resume", "--lr", "0.01")
    with pytest.raises(SystemExit, match="no "):
        run(packed, tmp_path / "fresh", "--resume")


def test_signal_saves_last_and_exits(packed, tmp_path, monkeypatch, capsys):
    real = train.Batches.__call__

    def batches(self, step):
        if step == 7:
            os.kill(os.getpid(), signal.SIGUSR1)
        return real(self, step)

    monkeypatch.setattr(train.Batches, "__call__", batches)
    run(packed, tmp_path / "r")
    assert "SIGUSR1: saved" in capsys.readouterr().out
    assert torch.load(tmp_path / "r" / "last.pt", weights_only=False)["step"] == 8
    monkeypatch.setattr(train.Batches, "__call__", real)
    run(packed, tmp_path / "r", "--resume")
    assert metrics(tmp_path / "r")[-1]["step"] == 50
