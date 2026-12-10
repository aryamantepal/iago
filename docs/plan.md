# Plan: one week to a headline

All costs here are estimates until the timing test (issue 1) replaces them with measurements.

## The claim and how it is measured

- **Main result:** the net's score against `edax:K` for K = 1, 2, … over 100 paired openings (200 games each), with Wilson 95% intervals. The headline K is the highest level where the interval's lower bound is above 50%.
- **LLM ladder:** the same 100 openings against `greedy` and `edax:1`, then net vs. each LLM head to head. Report illegal-move retries and fallbacks per game, and $ per game. The legal move list is in the prompt, with a hidden-list ablation.
- **The clip:** the net plays a full game in about a second (64 forward passes at roughly 1 ms each on CPU). Do a side-by-side against an LLM that is still thinking.
- **Fairness:** every match uses the same seeded opening set (`--seed`), and both colours are played. Report Edax's version, commit and level, and the net's parameter count, data size and label level with every number.

## Steps

1. **Timing test (2 h).** Build Edax, verify the NBoard driver, and measure labels/s at levels 4, 8, 12 and 16 on one core. Then pick the label level and dataset size that fit about 24 CPU-hours.
2. **Data (1–2 days of CPU).** Generate about 2–5M labelled positions. Rough maths: at roughly 20 labels/s per core at level 12 on 8 cores, that's about 580k/hour. To be replaced by the timing numbers.
3. **Train (a few GPU-hours).** Run BC at 0.46M params, then sweep the size (0.1M, 0.46M, 1M) so the "N params" claim has a curve behind it.
4. **Ladder (1 day).** Net vs. random, greedy and edax:1..K.
5. **LLM ladder (1 day, API spend).** Two or three frontier models plus one local model, capped at 20 openings each if the cost needs it.
6. **Write-up and clip (1 day).**

## Risks

- **It reads as a clone of the searchless chess paper.** The fixes are the size (under 1M, not 9M+), the explicit engine-level ladder, and the LLM ladder on the same harness.
- **The net plateaus below Edax level 2–3.** Endgames are where a searchless net is weakest. Report agreement with Edax and strength per game phase (empties 40+/20–40/<20) so a plateau is still a result.
- **Edax driver or licence.** Edax is GPL-3. We call it as a separate process and don't link it, and we never vendor it (`third_party/` is gitignored). Verify the NBoard reply format first (issue 1).
- **LLM cost.** A 60-move game is about 30 LLM calls per side. Cap the openings and log tokens.
