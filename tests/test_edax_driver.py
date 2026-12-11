"""The driver's handling of hangs, crashes and shutdown, against a fake Edax (tests/fake_edax.py)."""

import sys
import time
from pathlib import Path

import pytest

from iago.board import Position, parse_sq
from iago.edax import Edax, EdaxError, EdaxTimeout, default_timeout

FAKE = Path(__file__).with_name("fake_edax.py")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Returns (binary, plan file, command log)."""
    exe = tmp_path / "fake-edax"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    exe.chmod(0o755)
    plan, log = tmp_path / "plan", tmp_path / "log"
    monkeypatch.setenv("FAKE_EDAX_PLAN", str(plan))
    monkeypatch.setenv("FAKE_EDAX_LOG", str(log))
    return exe, plan, log


def wait_dead(proc, seconds=5.0):
    end = time.monotonic() + seconds
    while proc.poll() is None and time.monotonic() < end:
        time.sleep(0.02)
    return proc.poll() is not None


def test_answers(fake):
    exe, _, log = fake
    with Edax(5, binary=exe, timeout=2) as e:
        assert e.best(Position.initial()).move == parse_sq("d3")
        assert e.restarts == 0
    sent = log.read_text().splitlines()
    assert sent[:2] == ["nboard 1", "set depth 5"]
    assert not any(c.startswith("ping") for c in sent)  # no per-label round trip


def test_command_line(fake, tmp_path, monkeypatch):
    exe, _, _ = fake
    argv = tmp_path / "argv"
    exe.write_text(f'#!/bin/sh\necho "$@" > "{argv}"\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    with Edax(4, binary=exe):
        pass
    assert argv.read_text().split() == ["-nboard", "-n", "1", "-h", "16", "-book-usage", "on"]
    with Edax(14, binary=exe, threads=2, book=False):
        pass
    assert argv.read_text().split() == ["-nboard", "-n", "2", "-h", "20", "-book-usage", "off"]
    with Edax(4, binary=exe, hash_bits=18):
        pass
    assert argv.read_text().split()[4] == "18"


def test_hang_restarts_and_replays_level(fake):
    exe, plan, log = fake
    plan.write_text("hang\n")
    with Edax(3, binary=exe, timeout=0.5) as e:
        e.set_level(7)
        t0 = time.monotonic()
        got = e.best(Position.initial())
        assert got.move == parse_sq("d3") and got.score == 1.0
        assert e.restarts == 1
        assert time.monotonic() - t0 < 3
    sent = log.read_text().splitlines()
    assert sent.count("nboard 1") == 2
    assert sent[-4:] == ["set depth 7", f"set game {sent[-3].split(' ', 2)[2]}", "go", "quit"]


def test_crash_restarts(fake):
    exe, plan, _ = fake
    plan.write_text("exit\n")
    with Edax(3, binary=exe, timeout=2) as e:
        assert e.best(Position.initial()).move == parse_sq("d3")
        assert e.restarts == 1


def test_dead_process_is_restarted_on_next_call(fake):
    exe, _, _ = fake
    with Edax(3, binary=exe, timeout=2) as e:
        e.proc.kill()
        assert wait_dead(e.proc)
        e.set_level(4)  # must not raise on a dead pipe
        assert e.best(Position.initial()).move == parse_sq("d3")
        assert e.restarts == 1


def test_second_failure_raises(fake):
    exe, plan, _ = fake
    plan.write_text("hang\nhang\n")
    with Edax(3, binary=exe, timeout=0.3) as e:
        with pytest.raises(EdaxTimeout):
            e.best(Position.initial())
        # It recovers on the next call once the plan is used up.
        assert e.best(Position.initial()).move == parse_sq("d3")

    plan.write_text("exit\nexit\n")
    with Edax(3, binary=exe, timeout=2) as e, pytest.raises(EdaxError):
        e.best(Position.initial())


def test_close_kills_a_process_that_ignores_quit(fake, monkeypatch):
    exe, _, _ = fake
    monkeypatch.setenv("FAKE_EDAX_IGNORE_QUIT", "1")
    e = Edax(3, binary=exe, timeout=2)
    proc = e.proc
    t0 = time.monotonic()
    e.close()
    assert proc.poll() is not None
    assert 4 < time.monotonic() - t0 < 10
    e.close()  # twice is fine


def test_close_on_hung_search(fake):
    exe, plan, _ = fake
    plan.write_text("hang\nhang\n")
    e = Edax(3, binary=exe, timeout=0.2)
    with pytest.raises(EdaxTimeout):
        e.best(Position.initial())
    proc = e.proc
    e.close()
    assert proc.poll() is not None


def test_del_kills_the_process(fake):
    exe, _, _ = fake
    e = Edax(3, binary=exe, timeout=2)
    proc = e.proc
    del e
    assert wait_dead(proc)


def test_default_timeout_grows_with_level(fake):
    exe, _, _ = fake
    assert default_timeout(1) < default_timeout(12) < default_timeout(21)
    with Edax(4, binary=exe) as e:
        t4 = e.timeout
        e.set_level(16)
        assert e.timeout > t4
    with Edax(4, binary=exe, timeout=1.5) as e:
        e.set_level(16)
        assert e.timeout == 1.5
