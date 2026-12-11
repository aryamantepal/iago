"""A stand-in for Edax in -nboard mode, for testing how the driver handles hangs and crashes.

Each ``go`` takes the next action from the file named by FAKE_EDAX_PLAN (one per line, shared
across restarts, so a test can say "hang, then answer"): ``ok`` answers ``=== d3 1.00 0.0``,
``hang`` never answers, ``exit`` dies mid-search. With the plan empty it answers ``ok``.
FAKE_EDAX_IGNORE_QUIT=1 makes it ignore ``quit``. FAKE_EDAX_LOG, if set, gets one line per
command so a test can check what the driver sent. FAKE_EDAX_LEGAL=1 makes ``ok`` answer the first
legal move of the last ``set game`` with the current depth as its score, so datagen can play whole
games against it and a test can tell which level labelled a position.
"""

import os
import sys
import time
from pathlib import Path


def next_action() -> str:
    plan = Path(os.environ["FAKE_EDAX_PLAN"])
    lines = plan.read_text().splitlines() if plan.exists() else []
    if not lines:
        return "ok"
    plan.write_text("".join(x + "\n" for x in lines[1:]))
    return lines[0].strip()


def first_legal(ggf: str) -> str:
    from iago.board import Position, sq_name

    board, side = ggf.split("BO[8 ", 1)[1].split("]", 1)[0].split()
    p = Position.from_str(board.replace("*", "X") + " " + ("X" if side == "*" else "O"))
    return sq_name(p.legal_moves()[0])


def main() -> None:
    log = os.environ.get("FAKE_EDAX_LOG")
    legal = os.environ.get("FAKE_EDAX_LEGAL") == "1"
    depth, game = "0", ""
    for line in sys.stdin:
        cmd = line.strip()
        if log:
            with open(log, "a") as f:
                f.write(cmd + "\n")
        if cmd.startswith("set depth"):
            depth = cmd.split()[-1]
            print(f"set myname Fake{depth}", flush=True)
        elif cmd.startswith("set game"):
            game = cmd
        elif cmd.startswith("ping"):
            print("pong " + cmd.split()[-1], flush=True)
        elif cmd == "go":
            act = next_action()
            print("status Fake is thinking", flush=True)
            if act == "hang":
                while True:
                    time.sleep(60)
            if act == "exit":
                os._exit(3)
            print("nodestats 100 0.00", flush=True)
            if legal:
                print(f"=== {first_legal(game)} {depth}.00 0.0", flush=True)
            else:
                print("=== d3 1.00 0.0", flush=True)
        elif cmd == "quit" and os.environ.get("FAKE_EDAX_IGNORE_QUIT") != "1":
            return


if __name__ == "__main__":
    main()
