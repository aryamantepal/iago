# Exact endgame solve times, 2026-12-11 (sandbox)

For #12: what an exact label costs at the `--exact-empties` cutoffs we considered.

**Machine:** cloud sandbox, 4 vCPU x86-64, Linux, nothing else running. **Edax:** commit 786421f, `lEdax-x86-64-v3` from `scripts/install_edax.sh`, v4.4 weights. **Solver:** `set depth 60`, one thread (`-n 1`), `-h 20`, the settings `datagen.Labeler` uses for exact labels.

```
python scripts/label_cost.py --games 300 --levels --exact 14 16 18 20 --exact-sample 200
```

Positions come from 300 games played the way `iago datagen` plays them (6 random plies, then Edax level 4 with ε = 0.1, seed 1): 16,183 positions, 53.9 labels a game. For each empty count, 200 positions with exactly that many empties are sampled and solved.

| Empties | ms per exact label (200 positions) | Earlier run, 25 positions (ms) |
|---|---|---|
| 14 | 5.9 | 9.2 |
| 16 | 13.7 | 15.7 |
| 18 | 43.2 | 31.2 |
| 20 | 152.6 | 141.6 |

The earlier column is from `results/timing-2026-12-11/`. A game reaches each empty count about once, so moving the cutoff from 18 to 20 adds about two solves at 19-20 empties, roughly 0.2-0.3 s a game, against about 0.9 s for a whole level-8 game. The budget's choice of 18 stands. The cutoff is `--exact-empties` (default 18).

Correctness: `tests/test_edax_live.py::test_exact_labels_match_brute_force` checks the solver's score and move against a Python alpha-beta search on 30 positions at 4-10 empties; it passed here and runs in CI.
