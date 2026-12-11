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
