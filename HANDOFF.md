# iago handoff

Read this before you start. Add to the **Log** when you finish a step, before you stop, or when you get stuck.

## Goal
A publishable result in about one week: a sub-1M-param, no-search Othello net, its Edax level on a 100-opening paired ladder, and an LLM ladder on the same harness. Plan and risks are in `docs/plan.md`.

## State
- Rules engine done and tested (perft 1–7 match the published counts; 200 random games keep the invariants). Pure Python: about 375k perft leaves/s, which is plenty for matches and data generation, where Edax is the bottleneck.
- Arena, greedy and random players work: greedy beats random 70% (95% Wilson 55–82%) over 20 paired openings.
- Edax driver verified (#7): `scripts/install_edax.sh` builds the pinned commit and unpacks the v4.4 weights; the live tests in `tests/test_edax_live.py` run wherever it's installed.
- **Not yet run at scale:** datagen and training. The train smoke test is skipped when torch is missing. The scaffold was written in a sandbox that couldn't install torch, so the model code has only been checked by CI.

## Next
See the GitHub issues, in order: timing test and Edax verification → data → train → ladder → LLM ladder → write-up.

## Log
- 2026-12-10, scaffold session: wrote the scaffold and opened the roadmap issues.
- 2026-12-11, edax-driver session: verified the driver against Edax 786421f (#7). Fixes: `nboard 1`, space-separated `=== move eval time` replies, run from `bin/`, `-n 1`. Eval sign confirmed (side to move). Split the roadmap into epics #1–#6 with sub-issues #7–#32 and milestones M1–M6. Next: #8 timing write-up (numbers taken, see the PR), then #10 and #9.
- 2026-12-11, edax-robust session (#10): the driver now reads with a timeout (10 s + 5 s per level by default), restarts Edax once per call after a hang or crash and replays the level, and `close()` kills Edax if `quit` takes over 5 s. Dropped the per-label ping. The real cause of the ~8 ms floor at low levels was Edax clearing its 2^22-entry hash table on every `set game`: the driver now passes `-h 16` up to level 10 (`-h 20` above). Same moves on 100 positions; `scripts/timing.py --edax 1 4 8 12` on the sandbox (4 vCPU, Edax 786421f, `-n 1`, 200 positions at 10-40 plies) went from 147/88/38/~6 to 1385/921/61/6.9 labels/s. Edax also plays from its opening book by default; `Edax(book=False)` turns it off.
- 2026-12-11, pr-template session (#11): added `.github/pull_request_template.md` with the review checklist.
- 2026-12-11, ci-edax session (#9): CI builds the pinned Edax (cached on the install script) and runs the live tests with `IAGO_REQUIRE_EDAX=1`, so a missing Edax fails instead of skipping.
- 2026-12-11, timing-budget session (#8): sandbox timing with the #34 driver and a label-cost-by-phase run are in `results/timing-2026-12-11/`, with `scripts/label_cost.py`. Proposal: level 8 + exact solves at ≤18 empties, plus a 300k level-12 slice: about 4M+ positions in 24 core-hours at sandbox speed. Still needed for #8: the same two commands on the Mac.
- 2026-12-11, exact-endgame session (#12): `iago datagen --exact-empties E` (default 18) solves positions with E or fewer empties with a second Edax at depth 60 (`-h 20`) and writes `"exact": true, "level": 60`; other lines carry `"exact": false`. Default `--label-level` is now 8, per the budget on #2. The fake Edax can answer legal moves (`FAKE_EDAX_LEGAL=1`), so datagen runs end to end in tests without Edax; a live test checks exact labels against a Python minimax at 4-10 empties.
- 2026-12-11, data-manifest session (#13): datagen writes `manifest.json` (settings, Edax and iago commits, start and end of every run, total positions, whether every shard is done). Shards are written to `.part`, renamed when finished and marked with a `.done` file; rerunning the same command skips finished shards and redoes the others from their first game. A rerun with other settings into the same `--out` is refused. Each worker prints a progress line every `--progress-every` games (default 50).
- 2026-12-11, data-check session (#14): `iago data-check '<glob>' [--json stats.json]` validates every line (parses, position not over, side to move has a square, move legal, score within ±64, exact scores whole, `empties` matches) and prints counts by phase (40+, 20-39, <20 empties), exact share, labels by level, duplicate rate under the 8 symmetries and the move-label classes (corner, X-, C-square, edge, inner). Exits 1 on any invalid line. Symmetry-canonical keys live in `iago.dataset` (vectorised bit tricks, checked against `encode.SYMS`).
- 2026-12-11, heldout-split session (#15): every datagen line carries a `game` id (`<seed>-<worker>-<game>`), and `--heldout-frac` (default 0.02) sends whole games, picked by a hash of the id, to `heldout-<seed>-<worker>.jsonl.gz`. `iago data-dedup '<glob>' --out data/edax/final` writes `train.jsonl.gz` and `heldout.jsonl.gz` with one line per symmetry-canonical position (deepest label wins: exact, then higher level; then the first line), drops from training any position that is held out, and writes `dedup.json` with the counts. `iago train` now validates on `--val-data` (held-out games) and only falls back to a by-position split when no file matches. `data-check` reports games and flags a game id in both splits.
