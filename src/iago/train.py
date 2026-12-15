"""Behaviour cloning on Edax labels: cross-entropy on the move, MSE on the eval.

    iago train --data data/edax/final/packed.npz --out checkpoints/base --steps 20000 --batch 4096
    iago train --out checkpoints/base --resume ...same arguments...     (after a preemption)

Reads a packed ``.npz`` (``iago pack``) or, for small runs, a glob of JSONL shards, which are
packed in memory. The bitboards stay on the device as int64 and are expanded to input planes
per batch there. Every position is shown under a random one of the 8 board symmetries. The
value target is Edax's eval divided by 64, clipped to [-1, 1]; positions with no eval train
the policy only.

Training runs by steps. Every ``--eval-every`` steps it scores the held-out positions, appends
a line to ``<out>/metrics.jsonl`` and writes ``<out>/last.pt`` (model, optimizer, scheduler,
step) and, when held-out agreement improves, ``<out>/best.pt``. Batches and symmetries are a
pure function of the seed and the step, so ``--resume`` continues exactly where ``last.pt``
stopped. SIGTERM or SIGUSR1 (Slurm's warning before the time limit) saves ``last.pt`` after
the current step and exits.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import signal
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import torch
from torch.nn import functional as F

from . import pack
from .encode import SYMS
from .model import NetConfig, OthelloNet, n_params


def load_data(path: str) -> dict[str, np.ndarray]:
    return pack.load(path) if path.endswith(".npz") else pack.read(path)


class DeviceData:
    """The packed arrays as tensors on one device: bitboards as int64, targets ready to use."""

    def __init__(self, arrays: dict[str, np.ndarray], dev: str):
        def t(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

        self.me, self.opp, self.legal = (t(arrays[k].view(np.int64)) for k in ("me", "opp", "legal"))
        self.move = t(arrays["move"].astype(np.int64))
        score = arrays["score"].astype(np.float32)
        self.has_v = t(~np.isnan(score))
        self.v = t(np.clip(np.nan_to_num(score) / 64, -1, 1).astype(np.float32))
        self.phase = t(arrays["phase"].astype(np.int64))
        self.syms = torch.from_numpy(np.stack(SYMS)).to(dev)  # (8, 64)

    def __len__(self) -> int:
        return len(self.move)

    def batch(self, idx: torch.Tensor, sym: torch.Tensor | None = None):
        """Planes, move, value and has-value for the rows ``idx``. ``sym`` (one 0..7 per row)
        transforms each position and its move like ``encode.apply_sym`` and ``sym_move``."""
        x = pack.planes_torch(self.me[idx], self.opp[idx], self.legal[idx])
        y = self.move[idx]
        if sym is not None:
            x, y = augment(x, y, sym, self.syms)
        return x, y, self.v[idx], self.has_v[idx]


def augment(x: torch.Tensor, y: torch.Tensor, sym: torch.Tensor, syms: torch.Tensor):
    x, y = x.clone(), y.clone()
    for k in range(1, 8):
        rows = sym == k
        if not rows.any():
            continue
        t = torch.rot90(x[rows], k % 4, dims=(-2, -1))
        if k >= 4:
            t = t.transpose(-1, -2)
        x[rows] = t
        y[rows] = syms[k][y[rows]]
    return x, y


def split(arrays: dict[str, np.ndarray], a: argparse.Namespace, rng: np.random.Generator):
    """(arrays, train rows, val rows). Validation comes from held-out games when there are any:
    rows packed from ``heldout*`` files, else ``--val-data``. Otherwise ``--val-frac`` is split
    off by position, which overstates agreement."""
    held = arrays["split"] == 1
    if held.any():
        print(f"validation: {int(held.sum())} positions from held-out games ({a.data})")
    elif glob.glob(a.val_data):
        val_arrays = load_data(a.val_data)
        val_arrays["split"][:] = 1
        arrays = {k: np.concatenate([arrays[k], val_arrays[k]]) for k in arrays}
        held = arrays["split"] == 1
        print(f"validation: {int(held.sum())} positions from held-out games ({a.val_data})")
    if held.any():
        return arrays, np.flatnonzero(~held), np.flatnonzero(held)
    perm = rng.permutation(len(held))
    n_val = max(1, int(len(held) * a.val_frac))
    print(
        f"validation: no held-out games in {a.data} or {a.val_data}; split {n_val} positions off by position instead"
    )
    return arrays, perm[n_val:], perm[:n_val]


@torch.no_grad()
def evaluate(model: OthelloNet, data: DeviceData, rows: torch.Tensor, chunk: int = 8192) -> dict:
    """Held-out top-1 agreement with Edax, overall and by phase, and the value error in discs."""
    model.eval()
    hit = torch.zeros(len(pack.PHASES), device=rows.device)
    cnt = torch.zeros(len(pack.PHASES), device=rows.device)
    abs_err, n_v = 0.0, 0
    for i in range(0, len(rows), chunk):
        idx = rows[i : i + chunk]
        x, y, v, hv = data.batch(idx)
        logits, vpred = model(x)
        ph = data.phase[idx]
        hit += torch.bincount(ph, weights=(logits.argmax(1) == y).float(), minlength=len(pack.PHASES))
        cnt += torch.bincount(ph, minlength=len(pack.PHASES)).float()
        abs_err += float((vpred.float()[hv] - v[hv]).abs().sum()) * 64
        n_v += int(hv.sum())
    model.train()
    by_phase = {name: (float(hit[i] / cnt[i]) if cnt[i] else None) for i, name in enumerate(pack.PHASES)}
    return {
        "val_top1": float(hit.sum() / cnt.sum()),
        "val_top1_by_phase": by_phase,
        "val_value_mae_discs": abs_err / n_v if n_v else None,
    }


class Batches:
    """Batch ``step`` is fixed by the seed: epoch ``e`` shuffles the training rows and draws a
    symmetry per row with ``default_rng([seed, e])``, and step ``s`` takes slice ``s % per_epoch``
    of epoch ``s // per_epoch``. Nothing to save, so a resumed run sees the same batches."""

    def __init__(self, rows: np.ndarray, batch: int, seed: int, dev: str):
        self.rows, self.batch, self.seed, self.dev = rows, batch, seed, dev
        self.per_epoch = math.ceil(len(rows) / batch)
        self._epoch = -1

    def __call__(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        e, j = divmod(step, self.per_epoch)
        if e != self._epoch:
            rng = np.random.default_rng([self.seed, e])
            self._order = torch.from_numpy(self.rows[rng.permutation(len(self.rows))]).to(self.dev)
            self._sym = torch.from_numpy(rng.integers(0, 8, len(self.rows))).to(self.dev)
            self._epoch = e
        sl = slice(j * self.batch, (j + 1) * self.batch)
        return self._order[sl], self._sym[sl]


# Arguments that must match to resume a run.
RUN_ARGS = ("data", "channels", "blocks", "steps", "batch", "lr", "value_weight", "seed", "val_frac")


def save_ckpt(path: str, model: OthelloNet, meta: dict, extra: dict | None = None) -> None:
    """Writes atomically, so a kill mid-save leaves the previous file."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"cfg": asdict(model.cfg), "state": state, "meta": meta, **(extra or {})}, path + ".part")
    os.replace(path + ".part", path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="iago train", description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--data",
        default="data/edax/final/packed.npz",
        help="a packed .npz from iago pack (fast), or a glob of JSONL shards (packed in memory)",
    )
    ap.add_argument(
        "--val-data",
        default="data/edax/final/heldout.jsonl.gz",
        help="validation positions from held-out games, used when --data holds none; if nothing "
        "matches, --val-frac of --data is split off by position instead, which overstates agreement",
    )
    ap.add_argument("--out", default="checkpoints/run", help="directory for last.pt, best.pt, metrics.jsonl")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--steps", type=int, help="optimizer steps in the whole run (default: --epochs worth)")
    ap.add_argument("--epochs", type=float, default=10, help="sets --steps when it isn't given")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000, help="steps between evals and saves of last.pt")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument(
        "--stop-after", type=int, help="stop after this many steps of this process (a time budget)"
    )
    ap.add_argument("--no-amp", action="store_true", help="no bf16 autocast on CUDA")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    arrays, tr, val = split(load_data(a.data), a, np.random.default_rng(a.seed))
    data = DeviceData(arrays, dev)
    val_t = torch.from_numpy(val).to(dev)
    batches = Batches(tr, a.batch, a.seed, dev)
    if a.steps is None:
        a.steps = max(1, round(a.epochs * batches.per_epoch))
    model = OthelloNet(NetConfig(a.channels, a.blocks)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    amp = dev == "cuda" and not a.no_amp
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if amp else nullcontext
    run = {k: getattr(a, k) for k in RUN_ARGS}

    os.makedirs(a.out, exist_ok=True)
    last, best_path, metrics_path = (os.path.join(a.out, f) for f in ("last.pt", "best.pt", "metrics.jsonl"))
    step, best = 0, -1.0
    if a.resume:
        if not os.path.exists(last):
            raise SystemExit(f"--resume: no {last}")
        ck = torch.load(last, map_location=dev, weights_only=False)
        diff = {k: (ck["meta"]["run"].get(k), v) for k, v in run.items() if ck["meta"]["run"].get(k) != v}
        if diff:
            raise SystemExit(f"--resume: {last} was trained with other settings: {diff}")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        print(f"resumed from {last} at step {step}")
    elif os.path.exists(last):
        raise SystemExit(f"{last} exists: pass --resume to continue it, or use another --out")
    print(
        f"{len(tr)} train / {len(val)} val positions, {n_params(model):,} params, device {dev}"
        f"{', bf16 autocast' if amp else ''}, steps {step}..{a.steps}, {batches.per_epoch} steps per epoch"
    )

    stop = {"sig": None}

    def on_signal(signum, _frame):
        stop["sig"] = signal.Signals(signum).name

    # Signal handlers can only be set from the main thread; elsewhere a kill just kills.
    main_thread = threading.current_thread() is threading.main_thread()
    sigs = (signal.SIGTERM, signal.SIGUSR1) if main_thread else ()
    old = {s: signal.signal(s, on_signal) for s in sigs}

    def meta() -> dict:
        return {"data": a.data, "run": run, "args": vars(a), "step": step, "best_val_top1": best}

    def save_last() -> None:
        save_ckpt(
            last,
            model,
            meta(),
            {"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best},
        )

    model.train()
    sums = torch.zeros(3, device=dev)  # loss, policy, value since the last eval
    n_since, t0, start = 0, time.perf_counter(), step
    try:
        while step < a.steps:
            idx, sym = batches(step)
            x, y, v, hv = data.batch(idx, sym)
            with autocast():
                logits, vpred = model(x)
                pol = F.cross_entropy(logits.float(), y)
                # Masked mean without a host sync: rows with no eval train the policy only.
                val_l = ((vpred.float() - v) ** 2 * hv).sum() / hv.sum().clamp(min=1)
                loss = pol + a.value_weight * val_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            n_since += 1
            sums += torch.stack([loss.detach(), pol.detach(), val_l.detach()]).float()
            done = step == a.steps or (a.stop_after is not None and step - start >= a.stop_after)
            if step % a.eval_every == 0 or done or stop["sig"]:
                dt = time.perf_counter() - t0
                m = evaluate(model, data, val_t)
                loss_m, pol_m, val_m = (sums / n_since).tolist()
                rec = {
                    "step": step,
                    "epoch": step / batches.per_epoch,
                    "loss": loss_m,
                    "policy_loss": pol_m,
                    "value_loss": val_m,
                    "lr": sched.get_last_lr()[0],
                    **m,
                    "steps_per_s": n_since / dt,
                    "positions_per_s": n_since * a.batch / dt,
                    "gpu_max_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None,
                }
                if m["val_top1"] > best:
                    best = m["val_top1"]
                    save_ckpt(best_path, model, meta())
                save_last()
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                ph = ", ".join(f"{k} {v:.1%}" for k, v in m["val_top1_by_phase"].items() if v is not None)
                print(
                    f"step {step}: loss {loss_m:.4f}, val top-1 agreement with Edax {m['val_top1']:.1%} ({ph}), "
                    f"{rec['steps_per_s']:.1f} steps/s"
                )
                sums.zero_()
                n_since, t0 = 0, time.perf_counter()
            if stop["sig"]:
                print(f"{stop['sig']}: saved {last} at step {step}; rerun with --resume")
                return
            if done:
                break
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    print(f"step {step} of {a.steps}: {last}, best held-out agreement {best:.1%} in {best_path}")


if __name__ == "__main__":
    main()
