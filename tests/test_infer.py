import json

import pytest

torch = pytest.importorskip("torch")
from iago.cli import main as cli  # noqa: E402
from iago.infer import same_moves, sample_positions  # noqa: E402
from iago.model import NetConfig, NetPlayer, OthelloNet, n_params, save  # noqa: E402
from iago.players import make_player  # noqa: E402


@pytest.fixture
def ckpt(tmp_path):
    torch.manual_seed(0)
    model = OthelloNet(NetConfig(16, 2))
    # Random init leaves BatchNorm at identity; perturb its running stats so export must carry them.
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2)
    path = tmp_path / "net.pt"
    save(model, str(path))
    return str(path), model


def test_params(ckpt, capsys):
    path, model = ckpt
    cli(["params", path])
    assert f"{n_params(model):,} parameters (16 channels x 2 blocks)" in capsys.readouterr().out


def test_export_picks_the_same_moves_on_1000_positions(ckpt, tmp_path, capsys):
    path, model = ckpt
    out = str(tmp_path / "net.pt2")
    cli(["export", path, "--out", out, "--check", "1000"])
    assert "same move on 1000/1000 positions" in capsys.readouterr().out
    exported = make_player(f"net:{out}")
    positions = sample_positions(200, seed=3)
    assert same_moves(NetPlayer(model), exported, positions) == 200
    assert exported.choose(positions[0]) in positions[0].legal_moves()


def test_bench(ckpt, tmp_path, capsys):
    path, _ = ckpt
    out = tmp_path / "bench.json"
    cli(["bench", f"net:{path}", "--positions", "60", "--json", str(out)])
    assert "ms/move" in capsys.readouterr().out
    s = json.loads(out.read_text())
    assert s["positions"] == 60 and s["threads"] == 1 and 0 < s["median_ms"] <= s["p95_ms"]
    cli(["bench", "--size", "8x1", "--positions", "20"])
    assert "random-init 8x1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli(["bench", "--positions", "20"])


def test_sample_positions_are_playable():
    ps = sample_positions(300, seed=1)
    assert len(ps) == 300 and all(p.legal() for p in ps)
    assert len({p.empties() for p in ps}) > 30
