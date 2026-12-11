# Timing, 2026-12-11 (sandbox)

**Machine:** cloud sandbox, 4 vCPU x86-64, Linux. **Edax:** commit 786421f, `x86-64-v3` build from `scripts/install_edax.sh`, v4.4 weights, opening book on (Edax's default). **Driver:** iago at the `timing-budget` branch (#34's driver): one thread per Edax (`-n 1`), hash `-h 16` up to level 10 and `-h 20` above, no per-label ping. The Mac numbers are still to come; this machine is a lower bound per core.

## Labels/s by level

```
python scripts/timing.py --edax 1 4 8 12 14 16 18
```

200 positions after 6 random opening plies and 4–33 further random plies (seed 0), so mostly midgame from random play.

| Level | Labels/s on one core | ms each | Before #34 (ms) |
|---|---|---|---|
| 1 | 1,219 | 0.8 | 8.0 |
| 4 | 781 | 1.3 | 8.3 |
| 8 | 55.6 | 18.0 | 28.9 |
| 12 | 6.6 | 151 | 204 |
| 14 | 2.0 | 495 | 715 |
| 16 | 1.9 | 524 | 741 |
| 18 | 1.8 | 542 | 750 |

The "before" column is the first timing comment on #8 (same command, scaffold driver, `-h 22`). Levels 14–18 sit close together because this position set reaches 20 empties, where Edax's level tables switch to exact or near-exact endgame search (see #8's second comment, where nodes grow steadily from 12 to 21 on 36–48 empties). Board: perft(7) at 507k leaves/s in pure Python.

## Label cost by game phase

```
python scripts/label_cost.py --exact 10 12 14 16 18 20
```

40 games played like `iago datagen` (6 random plies, then Edax level 4 with ε = 0.1, seed 1): 2,158 positions, **54 labels a game**, of which 36 have more than 18 empties and 34 more than 20. Midgame cost is on 150 sampled positions with more than 20 empties; exact solves (`set depth 60`, `-h 20`) are on 25 positions at each empty count. A `timing.py` run was using one other core at the same time.

| Label | ms each |
|---|---|
| Level 8, midgame | 17.2 |
| Level 12, midgame | 86 (106 in a repeat run) |
| Exact, 10 empties | 8.7 |
| Exact, 12 empties | 8.3 |
| Exact, 14 empties | 9.2 |
| Exact, 16 empties | 15.7 |
| Exact, 18 empties | 31.2 |
| Exact, 20 empties | 141.6 |

## Budget (24 core-hours, sandbox speed)

Per game: 36 midgame labels at the label level, 18 exact labels at 18 or fewer empties (about 0.22 s in all from the table, rounding every count up), and about 48 level-4 moves for the mover (about 0.06 s).

| Plan | s per game | Positions per core-hour | Positions in 24 core-hours |
|---|---|---|---|
| Level 8 + exact ≤ 18 | 36 × 17.2 ms + 0.28 s ≈ 0.90 | ~216k | **~5.2M** |
| Level 12 + exact ≤ 18 | 36 × 86–106 ms + 0.28 s ≈ 3.4–4.1 | ~47–57k | **~1.1–1.4M** |
| Exact ≤ 20 instead of ≤ 18 | adds ≈ 0.25 s per game | | about −25% at level 8 |

Proposal for #2, to confirm with the Mac numbers: bulk labels at level 8 with exact solves at 18 or fewer empties (#12), plus a ~300k-position slice at level 12 to measure how much teacher depth matters. On this machine that's about 5 core-hours for the level-12 slice and ~4.1M level-8 positions in the remaining 19. Exact at ≤ 20 isn't worth it: 20-empty solves are 4.5× the cost of 18.

Open questions for the run: positions inside Edax's opening book get book moves, not level-L search, at any level (fine for labels, but it matters for the ladder's "Edax level K", #4); and these 40 games are correlated, so the duplicate rate after symmetry (#2) is still unmeasured.
