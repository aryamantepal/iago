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
    exe = tmp_path / "fake-edax"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    exe.chmod(0o755)
    monkeypatch.setenv("IAGO_EDAX", str(exe))
    monkeypatch.setenv("FAKE_EDAX_LEGAL", "1")
    monkeypatch.setenv("FAKE_EDAX_PLAN", str(tmp_path / "plan"))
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
