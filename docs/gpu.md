# GPU runbook (#19)

Everything a GPU session needs, so GPU time goes to training. Anyone with a Unity login can run the dry run from this page alone. Unity facts below come from Unity's own docs (partitions and GPU pages, read 2026-12-13); check them there if a command is refused.

## Where it runs

1. **Unity (UMass, Slurm)** first. `gpu-preempt` is general access and the fastest to start, but a job there can be preempted after two hours; `gpu` is not preemptible and runs up to 48 hours. Every partition defaults to 1 hour unless `-t` says otherwise. The net is small (0.46M params), so the cheapest GPU with bf16 is plenty; don't ask for high-VRAM nodes.
2. **A rented single GPU** second (any 16 GB+ card). Same scripts without Slurm: `bash scripts/gpu/train.sbatch` runs it directly, and `--resume` works the same after a restart.

## 1. Set up (once)

```bash
git clone https://github.com/aryamantepal/iago && cd iago
srun -p gpu-preempt --gpus=1 -c 2 --mem=8G -t 00:30:00 --pty bash scripts/gpu/setup.sh
```

`setup.sh` needs Python 3.11+ (`module spider python`, or `module load conda/latest` on Unity), makes `.venv` with the CUDA torch wheel from PyPI, prints the GPU, its memory and whether it does bf16, and runs the pack and train tests. It must print `cuda available: True`.

## 2. Copy the data in

From the machine that made the data (`docs/data-run.md` step 7 writes `packed.npz` and prints its sha256):

```bash
rsync -avP data/edax/l8/final/packed.npz <you>@<unity login host>:iago/data/edax/final/
# on Unity:
sha256sum data/edax/final/packed.npz     # must equal the sum iago pack printed
```

## 3. Dry run: 10 minutes, then record the numbers

```bash
OUT=checkpoints/dryrun STEPS=200000 REQUEUE=0 sbatch -t 00:13:00 scripts/gpu/train.sbatch
squeue --me
tail -f logs/iago-train-<jobid>.out
```

Slurm sends USR1 three minutes before the limit, so the run trains for about 10 minutes, saves `last.pt` and stops without requeueing. Then from `checkpoints/dryrun/metrics.jsonl`:

```bash
tail -n 3 checkpoints/dryrun/metrics.jsonl | .venv/bin/python -c "import sys, json
for l in sys.stdin:
    m = json.loads(l); print(m['step'], round(m['steps_per_s'], 1), 'steps/s', round(m['gpu_max_mem_gb'] or 0, 2), 'GB', round(m['val_top1'], 3), round(m['loss'], 3))"
```

Record in the table below, and on #19: the GPU (from the job log), steps/s and positions/s at batch 4096, peak GPU memory, and whether the loss fell. Then time a resume: `OUT=checkpoints/dryrun STEPS=200000 REQUEUE=0 sbatch -t 00:05:00 scripts/gpu/train.sbatch` must log `resumed from checkpoints/dryrun/last.pt`.

| Date | GPU | Batch | steps/s | positions/s | Peak GB | Notes |
|---|---|---|---|---|---|---|
| | | 4096 | | | | |

Every later GPU estimate uses these numbers: hours = steps / (steps/s × 3600).

## 4. Real runs

```bash
OUT=checkpoints/base STEPS=<from the dry run> sbatch scripts/gpu/train.sbatch                       # #20
OUT=checkpoints/c32x4 STEPS=<...> EXTRA="--channels 32 --blocks 4" sbatch scripts/gpu/train.sbatch  # #21
```

On `gpu-preempt` a job saves before its 2-hour limit and requeues itself with `--resume`; a preemption sends SIGTERM, which also saves `last.pt` (the work since the last eval, at most `EVAL_EVERY` steps, is all that's lost when the kill comes before the save). If a preempted job doesn't come back on its own, submit the same command again: it resumes from `last.pt`. For a long run that shouldn't be preempted, add `-p gpu -t 24:00:00` to `sbatch`.

Settings come from the environment: `DATA`, `OUT`, `STEPS`, `BATCH` (default 4096), `EVAL_EVERY` (default 500), `REQUEUE` (1), `EXTRA` (more `iago train` flags). `--lr` defaults to 2e-3, chosen for batch 512 on CPU; check in the dry run that the loss falls at 4096, and pass `EXTRA="--lr ..."` if it doesn't.

## 5. Copy results out

```bash
rsync -avP <you>@<unity login host>:iago/checkpoints/base/{best.pt,last.pt,metrics.jsonl} checkpoints/base/
rsync -avP <you>@<unity login host>:iago/logs/ logs/
.venv/bin/iago params checkpoints/base/best.pt
```

The results table and exact commands go in `results/bc-<date>/README.md` (see #3).
