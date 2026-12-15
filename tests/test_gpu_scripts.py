"""The Slurm job script, run under bash with stand-ins for iago and scontrol."""

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SBATCH = ROOT / "scripts" / "gpu" / "train.sbatch"

FAKE_IAGO = textwrap.dedent(
    f"""\
    #!{sys.executable}
    import signal, sys, time
    open("iago-args.txt", "w").write(" ".join(sys.argv[1:]))
    def save(signum, frame):
        open("iago-saved.txt", "w").write(signal.Signals(signum).name)
        sys.exit(0)
    signal.signal(signal.SIGUSR1, save)
    signal.signal(signal.SIGTERM, save)
    if "--quick" in sys.argv:
        sys.exit(3)
    time.sleep(30)
    sys.exit(1)
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="bash and POSIX signals")
@pytest.mark.parametrize("resume", [False, True])
def test_usr1_saves_and_requeues(tmp_path, resume):
    (tmp_path / "iago").write_text(FAKE_IAGO)
    (tmp_path / "scontrol").write_text('#!/bin/sh\necho "$@" > scontrol-args.txt\n')
    for f in ("iago", "scontrol"):
        os.chmod(tmp_path / f, 0o755)
    if resume:
        (tmp_path / "run").mkdir()
        (tmp_path / "run" / "last.pt").write_text("")
    env = {
        **os.environ,
        "IAGO": str(tmp_path / "iago"),
        "SCONTROL": str(tmp_path / "scontrol"),
        "SLURM_JOB_ID": "123",
        "OUT": "run",
        "STEPS": "77",
        "EXTRA": "--channels 32 --blocks 4",
    }
    job = subprocess.Popen(["bash", str(SBATCH)], cwd=tmp_path, env=env, stdout=subprocess.PIPE, text=True)
    for _ in range(100):
        if (tmp_path / "iago-args.txt").exists():
            break
        time.sleep(0.05)
    time.sleep(0.2)  # let the fake set its handlers
    job.send_signal(signal.SIGUSR1)
    out, _ = job.communicate(timeout=20)
    assert job.returncode == 0, out
    args = (tmp_path / "iago-args.txt").read_text().split()
    assert args[:5] == ["train", "--data", "data/edax/final/packed.npz", "--out", "run"]
    assert "--steps 77" in " ".join(args) and "--channels 32 --blocks 4" in " ".join(args)
    assert ("--resume" in args) == resume
    assert (tmp_path / "iago-saved.txt").read_text() == "SIGUSR1"
    assert (tmp_path / "scontrol-args.txt").read_text().split() == ["requeue", "123"]


def test_exit_status_passes_through(tmp_path):
    (tmp_path / "iago").write_text(FAKE_IAGO)
    os.chmod(tmp_path / "iago", 0o755)
    env = {**os.environ, "IAGO": str(tmp_path / "iago"), "EXTRA": "--quick", "OUT": "run"}
    env.pop("SLURM_JOB_ID", None)
    r = subprocess.run(
        ["bash", str(SBATCH)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20
    )
    assert r.returncode == 3 and "exited with 3" in r.stdout
