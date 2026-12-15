"""Behaviour cloning on Edax labels: cross-entropy on the move, MSE on the eval.

Reads a packed ``.npz`` (``iago pack``) or, for small runs, a glob of JSONL shards, which are
packed in memory. The bitboards stay on the device as int64 and are expanded to input planes
per batch there. Every position is shown under a random one of the 8 board symmetries. The
value target is Edax's eval divided by 64, clipped to [-1, 1]; positions with no eval train
the policy only.
"""

from __future__ import annotations

import argparse
import glob
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import pack
from .encode import SYMS
from .model import NetConfig, OthelloNet, n_params, save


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
def evaluate(model: OthelloNet, data: DeviceData, rows: torch.Tensor, chunk: int = 8192) -> float:
    model.eval()
    hits = 0
    for i in range(0, len(rows), chunk):
        x, y, _, _ = data.batch(rows[i : i + chunk])
        logits, _ = model(x)
        hits += int((logits.argmax(1) == y).sum())
    return hits / max(len(rows), 1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="iago train")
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
    ap.add_argument("--out", default="checkpoints/net.pt")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    arrays, tr, val = split(load_data(a.data), a, rng)
    data = DeviceData(arrays, dev)
    val_t = torch.from_numpy(val).to(dev)
    model = OthelloNet(NetConfig(a.channels, a.blocks)).to(dev)
    print(f"{len(tr)} train / {len(val)} val positions, {n_params(model):,} params, device {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)

    for ep in range(a.epochs):
        model.train()
        t0 = time.perf_counter()
        rng.shuffle(tr)
        tot = 0.0
        for i in range(0, len(tr), a.batch):
            idx = torch.from_numpy(tr[i : i + a.batch]).to(dev)
            sym = torch.from_numpy(rng.integers(0, 8, len(idx))).to(dev)
            xb, yb, vb, mask = data.batch(idx, sym)
            logits, vpred = model(xb)
            loss = F.cross_entropy(logits, yb)
            if mask.any():
                loss = loss + a.value_weight * F.mse_loss(vpred[mask], vb[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc = evaluate(model, data, val_t)
        print(
            f"epoch {ep + 1}: loss {tot / len(tr):.4f}, val top-1 agreement with Edax {acc:.1%}, "
            f"{time.perf_counter() - t0:.0f}s"
        )
    save(model.cpu(), a.out, {"data": a.data, "args": vars(a), "val_top1": float(acc)})
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
