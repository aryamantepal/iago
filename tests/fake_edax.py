"""A stand-in for Edax in -nboard mode, for testing how the driver handles hangs and crashes.

Each ``go`` takes the next action from the file named by FAKE_EDAX_PLAN (one per line, shared
across restarts, so a test can say "hang, then answer"): ``ok`` answers ``=== d3 1.00 0.0``,
``hang`` never answers, ``exit`` dies mid-search. With the plan empty it answers ``ok``.
FAKE_EDAX_IGNORE_QUIT=1 makes it ignore ``quit``. FAKE_EDAX_LOG, if set, gets one line per
command so a test can check what the driver sent.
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


def main() -> None:
    log = os.environ.get("FAKE_EDAX_LOG")
    for line in sys.stdin:
        cmd = line.strip()
        if log:
            with open(log, "a") as f:
                f.write(cmd + "\n")
        if cmd.startswith("set depth"):
            print(f"set myname Fake{cmd.split()[-1]}", flush=True)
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
            print("=== d3 1.00 0.0", flush=True)
        elif cmd == "quit" and os.environ.get("FAKE_EDAX_IGNORE_QUIT") != "1":
            return


if __name__ == "__main__":
    main()
