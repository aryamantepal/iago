# Data pipeline pilot, 2026-12-11 (sandbox)

An end-to-end check of the M2 pipeline (#12-#15) before the full run (#16): datagen, resume, `data-check`, `data-dedup`, `data-check` again. Not training data: too small, and made on the sandbox.

**Machine:** cloud sandbox, 4 vCPU x86-64, Linux. **Edax:** commit 786421f, `lEdax-x86-64-v3`, v4.4 weights, book on. **iago:** the `heldout-split` branch (#41), commit d0cfbd5; the same code is at 8182bc0 after a rebase.

```
iago datagen --out runs/pilot --games 150 --workers 3 --label-level 8 --exact-empties 18 \
  --play-level 4 --opening-plies 6 --epsilon 0.1 --seed 101 --heldout-frac 0.1 --progress-every 25
iago datagen ...same command...          # resume check: all 3 shards skipped, 0 new
iago data-check 'runs/pilot/*.jsonl.gz' --json runs/pilot_stats.json
iago data-dedup 'runs/pilot/*.jsonl.gz' --out runs/pilot/final
iago data-check 'runs/pilot/final/*.jsonl.gz'
```

## Speed

150 games, 8,093 positions in 52 s wall on 3 workers: about 52 positions/s per worker, **1.04 s per game per core**, 54 labels a game. That's about 187k positions per core-hour, close to the 216k the budget on #2 assumed for level 8 + exact at 18 or fewer empties.

## data-check on the raw shards

```
8093 lines, 0 invalid
phase (empties): 40+ 2250 (27.8%), 20-39 3000 (37.1%), <20 2843 (35.1%)
games: 150, 13 held out; held-out lines 702 (8.7%)
exact labels: 2693 (33.3%); with a score: 100.0%
labels by level: 8 5400, exact 2693
after the 8 symmetries: 7967 unique, duplicate rate 1.6%
move labels: corner 7.5%, x-square 6.5%, c-square 14.3%, other edge 30.7%, inner 41.0%
```

## After data-dedup

7,391 training and 702 held-out lines in; 7,265 and 702 out; no training line shared a position with a held-out one. `data-check` on the output: 7,967 lines, 0 invalid, duplicate rate 0.0%. Of the 126 duplicates removed, 116 had 40 or more empties (early positions just after the random opening), so expect the rate to grow with the number of games.
