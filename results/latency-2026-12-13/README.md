# CPU latency per move, sandbox, 2026-12-13

ms per `choose()` call on one CPU thread (`torch.set_num_threads(1)`): legal moves, encoding and one forward pass, no search. 1,000 positions from random games (`iago.infer.sample_positions`, seed 0), after 50 untimed warm-up moves. **Random weights**: latency depends on the size, not the training, so these stand in until a trained checkpoint exists. Rerun on the trained `best.pt` for the write-up.

Machine: cloud sandbox, Intel Xeon @ 2.30 GHz, 4 vCPU (1 used), Linux x86_64, Python 3.13, torch 2.15.0 (CPU), iago branch `infer-bench` on main `ff3453d`.

| Net | Params | Median ms/move | p95 | 30 moves |
|---|---:|---:|---:|---:|
| 32 ch × 4 blocks | 77,378 | 0.45 | 0.53 | 0.01 s |
| 64 × 6 (default) | 450,050 | 1.28 | 1.39 | 0.04 s |
| 96 × 6 | 1,006,786 | 2.11 | 2.22 | 0.06 s |
| 64 × 6, exported (`.pt2`) | 450,050 | 1.41 | 1.63 | 0.04 s |
| greedy (no net, reference) | 0 | 0.03 | 0.04 | 0.00 s |

So "a full game in about a second" holds with a wide margin: the net's 30 moves take about 0.04 s on this CPU. The exported program picked the same move as the PyTorch model on 1,000/1,000 positions (max value difference 0) and is not faster here.

Note for the size sweep (#21): 96 × 6 is 1,006,786 parameters, just over the 1M budget. 95 × 6 (986,040) or 96 × 5 (840,514) would stay under it.

Commands:

```bash
for s in 32x4 64x6 96x6; do
  .venv/bin/iago bench --size $s --positions 1000 --json results/latency-2026-12-13/eager-$s.json
done
.venv/bin/python -c "import torch; from iago.model import *; torch.manual_seed(0); save(OthelloNet(NetConfig(64,6)),'/tmp/lat/random-64x6.pt')"
.venv/bin/iago export /tmp/lat/random-64x6.pt --out /tmp/lat/random-64x6.pt2
.venv/bin/iago bench net:/tmp/lat/random-64x6.pt2 --positions 1000 --json results/latency-2026-12-13/exported-64x6.json
.venv/bin/iago bench greedy --positions 1000
```
