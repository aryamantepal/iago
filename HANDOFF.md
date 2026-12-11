# iago handoff

Read this before you start. Add to the **Log** when you finish a step, before you stop, or when you get stuck.

## Goal
A publishable result in about one week: a sub-1M-param, no-search Othello net, its Edax level on a 100-opening paired ladder, and an LLM ladder on the same harness. Plan and risks are in `docs/plan.md`.

## State
- Rules engine done and tested (perft 1–7 match the published counts; 200 random games keep the invariants). Pure Python: about 375k perft leaves/s, which is plenty for matches and data generation, where Edax is the bottleneck.
- Arena, greedy and random players work: greedy beats random 70% (95% Wilson 55–82%) over 20 paired openings.
- **Not yet run:** the Edax driver (`iago/edax.py` is written from the NBoard protocol description and needs verification), datagen, and training with torch. The train smoke test is skipped when torch is missing. The scaffold was written in a sandbox that couldn't install torch, so the model code has only been checked by CI.

## Next
See the GitHub issues, in order: timing test and Edax verification → data → train → ladder → LLM ladder → write-up.

## Log
- 2026-12-10, scaffold session: wrote the scaffold and opened the roadmap issues.
- 2026-12-11, LLM ladder (issue 5): `LLMPlayer.stats()` now reports moves, USD (from `IAGO_LLM_PRICE_IN/OUT`, `None` if unset), seconds and seconds per move, next to retries and fallbacks. Edits and a unit test only; nothing was run (static-only session, no shell), so pytest/ruff are still unverified. No `results/llm-ladder-*` yet: the runs need an endpoint, a spend cap and the Edax commit, none of which are set here.
