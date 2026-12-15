# Runbook: the full data run on the Mac (#16)

The distillation set, made on the Mac with the merged M2 pipeline (#12-#15). Everything below runs from the repo root. Each step is resumable or cheap to redo; nothing here costs money.

**Plan** (from the budget on #2): a bulk set labelled at level 8 with exact solves at 18 or fewer empties, about 3.8M positions, plus a separate ~300k-position slice at level 12 to measure how much teacher depth matters. The two are kept apart (different `--out` and seeds), because mixing them would hide that comparison.

## 0. Once: tools and Edax

```bash
xcode-select -p || xcode-select --install          # the compiler (clang)
git checkout main && git pull
uv venv && uv pip install -e '.[dev,train]'
ARCH=armv8.5-a OS=osx bash scripts/install_edax.sh  # builds third_party/edax/bin/mEdax-armv8.5-a
.venv/bin/pytest -q -rs                             # the live Edax tests must run, not skip
```

If clang rejects `armv8.5-a`, use `ARCH=armv8-a`. Note: Edax's own README says `armv8-5a`, which clang rejects.

## 1. Timing on the Mac (closes #8)

```bash
.venv/bin/python scripts/timing.py --edax 1 4 8 12 14 16 18
.venv/bin/python scripts/label_cost.py --games 300 --levels 8 12 --exact 14 16 18 20 --exact-sample 200
```

Put both outputs in `results/timing-mac-<date>/README.md` with the Mac model and core count (`sysctl -n machdep.cpu.brand_string hw.ncpu hw.perflevel0.physicalcpu`).

## 2. Pilot (10 minutes)

```bash
W=$(( $(sysctl -n hw.ncpu) - 1 ))
.venv/bin/iago datagen --out data/edax/pilot --games 300 --workers $W --label-level 8 --exact-empties 18 \
  --play-level 4 --opening-plies 6 --epsilon 0.1 --seed 100 --heldout-frac 0.02 --progress-every 25
.venv/bin/iago data-check 'data/edax/pilot/*.jsonl.gz'
```

From the progress lines, note positions/s per worker. On the sandbox it was about 52 (1.04 s a game per core; `results/pilot-2026-12-11/`). Hours for the bulk run ≈ games × 54 ÷ (positions/s per worker × W) ÷ 3600. If that's far over a night, lower `--games` below; if well under, keep it, more data isn't needed yet.

## 3. Bulk set: level 8 + exact at 18 or fewer empties

```bash
caffeinate -i .venv/bin/iago datagen --out data/edax/l8 --games 70000 --workers $W \
  --label-level 8 --exact-empties 18 --play-level 4 --opening-plies 6 --epsilon 0.1 \
  --seed 1 --heldout-frac 0.02 --progress-every 200 2>&1 | tee -a data/edax/l8.log
```

About 3.8M positions. At sandbox speed that's about 20 core-hours, so roughly 2.3 hours with 9 workers; the Mac should be faster per core. `caffeinate -i` keeps the Mac awake while it runs; keep it on power. **If it stops for any reason, run the same command again:** finished shards are skipped and the rest start over. Changing any setting into the same `--out` is refused on purpose.

## 4. Depth slice: level 12

```bash
caffeinate -i .venv/bin/iago datagen --out data/edax/l12 --games 5500 --workers $W \
  --label-level 12 --exact-empties 18 --play-level 4 --opening-plies 6 --epsilon 0.1 \
  --seed 2 --heldout-frac 0.02 --progress-every 50 2>&1 | tee -a data/edax/l12.log
```

About 300k positions, about 4 s a game per core at sandbox speed (level 12 costs about 6× level 8 in the midgame): roughly 6 core-hours.

## 5. Check, dedup, checksum

```bash
for s in l8 l12; do
  .venv/bin/iago data-check "data/edax/$s/*.jsonl.gz" --json data/edax/$s-stats.json || echo "$s HAS INVALID LINES"
  .venv/bin/iago data-dedup "data/edax/$s/*.jsonl.gz" --out data/edax/$s/final
  .venv/bin/iago data-check "data/edax/$s/final/*.jsonl.gz" --json data/edax/$s-final-stats.json
done
shasum -a 256 data/edax/*/final/*.jsonl.gz | tee data/edax/SHA256SUMS
du -sh data/edax/*/final
```

`data-check` exits 1 on any invalid line; don't copy a set that fails. Each `manifest.json` must say `"complete": true`.

## 6. Record it

`data/` is gitignored, so the record goes in git under `results/data-<date>/README.md`: both datagen commands, the Edax and iago commits from each `manifest.json` (`runs[].edax_commit`, `runs[].iago_commit`), wall time, positions/s, the two `data-check` outputs (raw and after dedup), the dedup counts from `final/dedup.json`, the checksums, and where the files live. Paste the stats on #16.

## 7. Train on it

```bash
.venv/bin/iago pack 'data/edax/l8/final/*.jsonl.gz' --out data/edax/l8/final/packed.npz
.venv/bin/iago train --data data/edax/l8/final/packed.npz --out checkpoints/l8.pt
```

`iago pack` prints the position counts, the file size and its sha256; about 4M positions come to about 120 MB and pack in about a minute. Validation comes only from the held-out games (the rows packed from `heldout.jsonl.gz`), so the agreement number is honest. Copy `packed.npz` and its checksum to wherever training runs, and check the sum there.
