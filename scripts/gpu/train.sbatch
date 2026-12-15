#!/bin/bash
# One training run on one GPU. Submit from the repository root, settings in the environment:
#   OUT=checkpoints/base STEPS=20000 sbatch scripts/gpu/train.sbatch
#   OUT=checkpoints/c32 STEPS=20000 EXTRA="--channels 32 --blocks 4" sbatch scripts/gpu/train.sbatch
# Before the time limit Slurm sends USR1 (--signal below); the trap passes it on, iago train saves
# last.pt and exits, and the job requeues itself to carry on with --resume (REQUEUE=0 to stop there).
# A preemption sends SIGTERM, which iago train also turns into a save.
#SBATCH -J iago-train
#SBATCH -p gpu-preempt
#SBATCH --gpus=1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x-%j.out
set -uo pipefail

IAGO="${IAGO:-.venv/bin/iago}"
SCONTROL="${SCONTROL:-scontrol}"
DATA="${DATA:-data/edax/final/packed.npz}"
OUT="${OUT:-checkpoints/base}"
STEPS="${STEPS:-20000}"
BATCH="${BATCH:-4096}"
EVAL_EVERY="${EVAL_EVERY:-500}"
REQUEUE="${REQUEUE:-1}"
EXTRA="${EXTRA:-}"

mkdir -p logs "$OUT"
RESUME=""
[ -f "$OUT/last.pt" ] && RESUME="--resume"
echo "$(date -Is) job ${SLURM_JOB_ID:-local} restart ${SLURM_RESTART_COUNT:-0} on $(hostname): out $OUT ${RESUME:-fresh}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# shellcheck disable=SC2086  # EXTRA is a list of flags
"$IAGO" train --data "$DATA" --out "$OUT" --steps "$STEPS" --batch "$BATCH" --eval-every "$EVAL_EVERY" $RESUME $EXTRA &
pid=$!

on_usr1() {
  echo "$(date -Is) time limit near: asking iago train to save"
  kill -USR1 "$pid" 2>/dev/null
  wait "$pid"
  if [ "$REQUEUE" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "$(date -Is) requeueing job $SLURM_JOB_ID"
    "$SCONTROL" requeue "$SLURM_JOB_ID"
  fi
  exit 0
}
trap on_usr1 USR1

wait "$pid"
status=$?
echo "$(date -Is) iago train exited with $status"
exit "$status"
