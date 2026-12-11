"""Datagen against a fake Edax that answers legal moves (tests/fake_edax.py), so no Edax is needed."""

import gzip
import json
import sys
from pathlib import Path

import pytest

from iago import datagen
from iago.board import Position, parse_sq

FAKE = Path(__file__).with_name("fake_edax.py")


@pytest.fixture
def fake_edax(tmp_path, monkeypatch):
    # The wrapper sets the fake's environment itself, because worker processes started by a
    # forkserver (the default from Python 3.14) don't see monkeypatched variables.
    exe = tmp_path / "fake-edax"
    src = Path(datagen.__file__).resolve().parent.parent
    exe.write_text(
        f'#!/bin/sh\nexport FAKE_EDAX_LEGAL=1 FAKE_EDAX_PLAN="{tmp_path / "plan"}" PYTHONPATH="{src}"\n'
        f'exec "{sys.executable}" "{FAKE}" "$@"\n'
    )
    exe.chmod(0o755)
    monkeypatch.setenv("IAGO_EDAX", str(exe))
    return exe


def read_lines(out: Path) -> list[dict]:
    rows = []
    for path in sorted(out.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            rows += [json.loads(line) for line in f]
    return rows


def run(out: Path, *args: str) -> list[dict]:
    datagen.main(["--out", str(out), "--games", "2", "--workers", "1", "--epsilon", "0.3", *args])
    return read_lines(out)


def test_exact_labels_below_the_cutoff(fake_edax, tmp_path):
    rows = run(tmp_path / "d", "--label-level", "8", "--exact-empties", "18")
    assert rows
    assert {r["exact"] for r in rows} == {True, False}
    for r in rows:
        p = Position.from_str(r["pos"])
        assert parse_sq(r["move"]) in p.legal_moves()
        assert r["empties"] == p.empties()
        if r["empties"] <= 18:
            # The fake answers with its depth as the score, so this shows which process labelled it.
            assert r["exact"] and r["level"] == datagen.EXACT_LEVEL and r["score"] == datagen.EXACT_LEVEL
        else:
            assert not r["exact"] and r["level"] == 8 and r["score"] == 8


def test_exact_off(fake_edax, tmp_path):
    rows = run(tmp_path / "d", "--label-level", "5", "--exact-empties", "0")
    assert rows and not any(r["exact"] for r in rows)
    assert {r["level"] for r in rows} == {5}


def test_defaults_follow_the_budget():
    ap_defaults = {a.dest: a.default for a in datagen.build_parser()._actions}
    assert ap_defaults["label_level"] == 8 and ap_defaults["exact_empties"] == 18


def test_manifest(fake_edax, tmp_path):
    out = tmp_path / "d"
    datagen.main(["--out", str(out), "--games", "4", "--workers", "2", "--seed", "3"])
    m = json.loads((out / "manifest.json").read_text())
    assert m["settings"]["games"] == 4 and m["settings"]["seed"] == 3 and m["settings"]["exact_empties"] == 18
    assert m["complete"] and m["positions"] == len(read_lines(out))
    assert m["start"] <= m["end"] and len(m["runs"]) == 1
    for k in ("edax_commit", "iago_commit", "start", "end"):
        assert m["runs"][0][k]


def test_progress_lines(fake_edax, tmp_path, capsys):
    # In-process: worker processes' stdout isn't captured the same way under every start method.
    a = datagen.build_parser().parse_args(["--out", str(tmp_path), "--progress-every", "2"])
    datagen._worker((7, 5, a))
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("[worker 007]")]
    assert [x.split(",")[0] for x in lines] == [
        "[worker 007] 2/5 games",
        "[worker 007] 4/5 games",
        "[worker 007] 5/5 games",
    ]
    assert all("positions/s" in x for x in lines)


def test_rerun_skips_done_shards_and_redoes_the_rest(fake_edax, tmp_path, capsys):
    out = tmp_path / "d"
    args = ["--out", str(out), "--games", "4", "--workers", "2", "--epsilon", "0.3"]
    datagen.main(args)
    first = {p.name: gzip.open(p, "rt").read() for p in out.glob("*.jsonl.gz")}
    assert len(first) == 4 and len(list(out.glob("*.done"))) == 2  # a training and a held-out file each
    # Pretend worker 1 was killed mid-shard: no marker, a half-written .part, no shard.
    shard1 = datagen.shard_path(out, 0, 1)
    datagen.done_path(shard1).unlink()
    shard1.rename(shard1.with_name(shard1.name + ".part"))
    capsys.readouterr()
    datagen.main(args)
    text = capsys.readouterr().out
    assert "shard-0-000.jsonl.gz: already done" in text
    assert "shard-0-001.jsonl.gz: " in text and "shard-0-001.jsonl.gz: already done" not in text
    assert {p.name: gzip.open(p, "rt").read() for p in out.glob("*.jsonl.gz")} == first
    assert not list(out.glob("*.part"))
    m = json.loads((out / "manifest.json").read_text())
    assert len(m["runs"]) == 2 and m["runs"][1]["shards_skipped"] == 1 and m["complete"]


def test_rerun_with_other_settings_is_refused(fake_edax, tmp_path):
    out = tmp_path / "d"
    datagen.main(["--out", str(out), "--games", "2", "--workers", "1"])
    with pytest.raises(SystemExit, match="other settings"):
        datagen.main(["--out", str(out), "--games", "2", "--workers", "1", "--label-level", "9"])


def test_heldout_split_is_by_whole_game(fake_edax, tmp_path):
    from iago import dataset

    out = tmp_path / "d"
    datagen.main(["--out", str(out), "--games", "8", "--workers", "2", "--heldout-frac", "0.5"])
    split_of = {}
    for path in sorted(out.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                split = path.name.split("-")[0]
                assert split_of.setdefault(r["game"], split) == split
                assert datagen.is_heldout(r["game"], 0.5) == (split == "heldout")
    assert set(split_of.values()) == {"shard", "heldout"}
    assert len(split_of) == 8
    m = json.loads((out / "manifest.json").read_text())
    held = sum(1 for p in out.glob("heldout-*.jsonl.gz") for _ in gzip.open(p, "rt"))
    assert m["heldout_positions"] == held > 0 and m["settings"]["heldout_frac"] == 0.5
    st = dataset.check(str(out / "*.jsonl.gz"))
    assert st.invalid == 0 and st.heldout == held and len(st.games) == 8


def test_heldout_fraction():
    ids = [datagen.game_id(0, w, g) for w in range(4) for g in range(2500)]
    share = sum(datagen.is_heldout(i, 0.02) for i in ids) / len(ids)
    assert 0.015 < share < 0.025
    assert not any(datagen.is_heldout(i, 0.0) for i in ids)
