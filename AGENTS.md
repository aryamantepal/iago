# Notes for coding agents

- Read `HANDOFF.md` first and add a dated Log entry when you stop.
- Use `.venv/bin/python`. Run `.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q` before you commit, and run `pytest -m slow` when you touch `board.py`.
- `board.py` is the referee: a change there must keep the perft counts (depth 1–7) and the random-game invariants passing.
- Every reported number carries its settings: players and levels, opening seed and count, Edax commit, net checkpoint with parameter count, data size and label level. Put results under `results/<name>-<date>/README.md` with the exact command.
- Don't vendor Edax (GPL-3). It lives in the gitignored `third_party/`.
- Commit or push only when the user asks.
