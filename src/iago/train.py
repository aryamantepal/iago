"""Behaviour cloning on Edax labels: cross-entropy on the move, MSE on the eval.

Every position is shown under a random one of the 8 board symmetries. The
value target is Edax's eval divided by 64, clipped to [-1, 1]; positions with
no eval train the policy only.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from .board import Position, parse_sq
from .encode import apply_sym, encode, sym_move
from .model import NetConfig, OthelloNet, n_params, save


def load_shards(pattern: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, vs, has_v = [], [], [], []
    for path in sorted(glob.glob(pattern)):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                xs.append(encode(Position.from_str(r["pos"])))
                ys.append(parse_sq(r["move"]))
                s = r.get("score")
                vs.append(0.0 if s is None else max(-1.0, min(1.0, s / 64)))
                has_v.append(s is not None)
    if not xs:
        raise SystemExit(f"no data matched {pattern}")
    return np.stack(xs), np.array(ys), np.array(vs, dtype=np.float32), np.array(has_v)


def augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    ks = rng.integers(0, 8, len(x))
    x2 = np.empty_like(x)
    y2 = np.empty_like(y)
    for i, k in enumerate(ks):
        x2[i] = apply_sym(x[i], int(k))
        y2[i] = sym_move(int(y[i]), int(k))
    return x2, y2


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="iago train")
    ap.add_argument("--data", default="data/edax/final/train.jsonl.gz")
    ap.add_argument(
        "--val-data",
        default="data/edax/final/heldout.jsonl.gz",
        help="validation positions, from held-out games (iago data-dedup); if nothing matches, "
        "--val-frac of --data is split off by position instead, which overstates agreement",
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
    x, y, v, hv = load_shards(a.data)
    if glob.glob(a.val_data):
        n_tr = len(x)
        xv, yv, vv, hvv = load_shards(a.val_data)
        x, y, v, hv = (np.concatenate(z) for z in ((x, xv), (y, yv), (v, vv), (hv, hvv)))
        tr, val = np.arange(n_tr), np.arange(n_tr, len(x))
        print(f"validation: {len(val)} positions from held-out games ({a.val_data})")
    else:
        perm = rng.permutation(len(x))
        n_val = max(1, int(len(x) * a.val_frac))
        val, tr = perm[:n_val], perm[n_val:]
        print(f"validation: no file matches {a.val_data}; split {n_val} positions off by position instead")
    model = OthelloNet(NetConfig(a.channels, a.blocks)).to(dev)
    print(f"{len(tr)} train / {len(val)} val positions, {n_params(model):,} params, device {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)

    def t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(arr).to(dev)

    for ep in range(a.epochs):
        model.train()
        t0 = time.perf_counter()
        rng.shuffle(tr)
        tot = 0.0
        for i in range(0, len(tr), a.batch):
            idx = tr[i : i + a.batch]
            xb, yb = augment(x[idx], y[idx], rng)
            logits, vpred = model(t(xb))
            loss = F.cross_entropy(logits, t(yb))
            mask = t(hv[idx])
            if mask.any():
                loss = loss + a.value_weight * F.mse_loss(vpred[mask], t(v[idx])[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            logits, _ = model(t(x[val]))
            acc = (logits.argmax(1).cpu().numpy() == y[val]).mean()
        print(
            f"epoch {ep + 1}: loss {tot / len(tr):.4f}, val top-1 agreement with Edax {acc:.1%}, "
            f"{time.perf_counter() - t0:.0f}s"
        )
    save(model.cpu(), a.out, {"data": a.data, "args": vars(a), "val_top1": float(acc)})
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
