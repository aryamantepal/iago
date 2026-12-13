# iago

A sub-1M-parameter Othello net that plays with **no search**: one forward pass per move. It is distilled from [Edax](https://github.com/abulmo/edax-reversi), a strong Othello engine, and measured on one ladder against Edax levels and LLMs.

The target headline: *"N-parameter net, no search, beats Edax level K and every LLM we tried."* Edax level K is the claim that matters. LLMs are known to be weak at Othello, so beating them is the floor, not the result.

Status: scaffold. The rules engine is tested against published perft counts. The Edax driver is verified against Edax 786421f with the v4.4 weights. Data generation and training haven't been run at scale. See [`HANDOFF.md`](HANDOFF.md) and [`docs/plan.md`](docs/plan.md); GPU training follows [`docs/gpu.md`](docs/gpu.md).

## Why Othello

- **Perfect information and no dice.** pokemon-stockfish's tiny policy, copied from a mid-strength bot, only matched Alakazam (18.6% vs 18.2% against Mewtwo). Its weak points were hidden sets and chance. Othello has neither, and Edax is a much stronger teacher.
- **Connect 4 is solved.** "Matches the solver" doesn't make much of a headline. Othello 8x8 is weakly solved, but no small net plays it perfectly.
- **Prior art to position against:** the searchless chess transformer ("Grandmaster-level chess without search", 2024, 9M to 270M params), Othello-GPT (a world-model probe, not a strong player) and the small-net chess bots. Our angle is **under 1M parameters, with an Edax level ladder and an LLM ladder on the same harness.**

## Layout

| Module | What it does |
|---|---|
| `iago.board` | Bitboard rules: legal moves, flips, passes, end of game, scoring with empties going to the winner. Positions are immutable. |
| `iago.players` | `random`, `greedy`, `edax:<level>`, `net:<ckpt>`, `llm:<model>`, all built from spec strings. |
| `iago.arena` | Matches on paired openings (each opening played once with each colour), Wilson 95% intervals, and JSONL game logs. |
| `iago.edax` | Edax over the NBoard protocol, one thread per process, verified against the pinned build. |
| `iago.datagen` | Edax self-play with random openings and ε-random moves, where every position is labelled with Edax's move and eval at a fixed level. |
| `iago.dataset` | `data-check` validates shards and prints stats (phases, exact share, duplicates under the 8 symmetries, move classes); `data-dedup` merges them into train and held-out files, one line per position. |
| `iago.pack` | `iago pack` turns shards into one `.npz` of bitboards and labels (about 30 bytes a position), so training never parses JSON. |
| `iago.encode` | 3×8×8 input planes (mine, theirs, legal) and the 8 board symmetries. |
| `iago.model` | A small ResNet with policy and value heads. The default is 64 channels × 6 blocks ≈ 0.46M params. |
| `iago.train` | Behaviour cloning: cross-entropy on Edax's move plus MSE on its eval, with symmetry augmentation. Bitboards are expanded to planes per batch on the device. Trains by steps with `metrics.jsonl`, `last.pt` and `best.pt`, and resumes exactly after a stop. |
| `iago.train` | Behaviour cloning: cross-entropy on Edax's move plus MSE on its eval, with symmetry augmentation. |
| `iago.infer` | `iago params` (exact count), `iago bench` (ms per move on one CPU thread) and `iago export` (a `torch.export` `.pt2`, checked move for move; `net:<file>.pt2` plays with it). |
| `iago.llm` | An LLM player through any OpenAI-compatible endpoint (Ollama, vLLM, OpenRouter, …). It counts retries, random fallbacks and tokens. |

## Run it

```bash
uv venv && uv pip install -e '.[dev,train]'
.venv/bin/pytest -q                      # rules, symmetries, arena, parsers, train smoke test
.venv/bin/iago perft 8                   # 390216
.venv/bin/iago match greedy random --openings 50

scripts/install_edax.sh                  # then: python scripts/timing.py --edax 4 8 12 16
.venv/bin/iago datagen --games 2000 --label-level 8 --exact-empties 18 --play-level 4
.venv/bin/iago data-check 'data/edax/*.jsonl.gz'
.venv/bin/iago data-dedup 'data/edax/*.jsonl.gz' --out data/edax/final
.venv/bin/iago pack 'data/edax/final/*.jsonl.gz' --out data/edax/final/packed.npz
.venv/bin/iago train --data data/edax/final/packed.npz --out checkpoints/base --steps 20000   # --resume after a stop
.venv/bin/iago match net:checkpoints/base/best.pt edax:4 --openings 100 --log runs/net-vs-edax4.jsonl

IAGO_LLM_BASE_URL=http://localhost:11434/v1 .venv/bin/iago match llm:qwen3:8b greedy --openings 10
```
