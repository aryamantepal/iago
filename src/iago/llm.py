"""An LLM as an Othello player, through any OpenAI-compatible chat endpoint.

Configure with environment variables:

- ``IAGO_LLM_BASE_URL`` (default ``http://localhost:11434/v1``, Ollama)
- ``IAGO_LLM_API_KEY`` (optional)
- ``IAGO_LLM_PRICE_IN`` and ``IAGO_LLM_PRICE_OUT``: USD per million prompt and
  completion tokens, from the provider's price list (optional; without them the
  cost is reported as ``None`` rather than guessed)

The prompt shows the board, whose turn it is, and the list of legal moves (so
the test is choosing well, not finding legal squares; ``show_legal=False`` is
the harder ablation). If the reply has no legal square the model is asked once
more with the error; after that the move is random and counted as a fallback.
Fallbacks and token use are kept on the player for the report.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.request

from .board import BLACK, PASS, Position, sq_name

SQUARE = re.compile(r"\b([a-hA-H][1-8])\b")

SYSTEM = (
    "You are playing Othello (Reversi). Squares are named by column a-h and row 1-8; "
    "row 1 is at the top. Reply with your move as a single square, for example: f5"
)


def render(pos: Position, show_legal: bool) -> str:
    me = "Black (X)" if pos.color == BLACK else "White (O)"
    text = f"{pos.pretty() if show_legal else pos.pretty().replace('*', '.')}\n\nYou are {me}."
    if show_legal:
        text += " Legal moves (also marked * on the board): " + ", ".join(
            sq_name(m) for m in pos.legal_moves()
        )
    return text + "\nYour move:"


class LLMPlayer:
    def __init__(self, model: str, seed: int = 0, show_legal: bool = True, temperature: float = 0.0):
        self.model = model
        self.name = f"llm:{model}"
        self.show_legal = show_legal
        self.temperature = temperature
        self.rng = random.Random(seed)
        self.base = os.environ.get("IAGO_LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        self.key = os.environ.get("IAGO_LLM_API_KEY", "")
        self.price_in = _env_float("IAGO_LLM_PRICE_IN")
        self.price_out = _env_float("IAGO_LLM_PRICE_OUT")
        self.calls = self.retries = self.fallbacks = self.moves = 0
        self.prompt_tokens = self.completion_tokens = 0
        self.seconds = 0.0

    def _chat(self, messages: list[dict]) -> str:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature}
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.key}"} if self.key else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)
        self.calls += 1
        usage = data.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        return data["choices"][0]["message"]["content"] or ""

    @staticmethod
    def parse(reply: str, legal: list[int]) -> int | None:
        """The last legal square named in the reply (models often reason before answering)."""
        names = {sq_name(m): m for m in legal}
        found = [s.lower() for s in SQUARE.findall(reply)]
        for s in reversed(found):
            if s in names:
                return names[s]
        return None

    def choose(self, pos: Position) -> int:
        t0 = time.perf_counter()
        m = self._pick(pos)
        self.seconds += time.perf_counter() - t0
        self.moves += 1
        return m

    def _pick(self, pos: Position) -> int:
        legal = pos.legal_moves()
        if legal == [PASS]:
            return PASS
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": render(pos, self.show_legal)},
        ]
        reply = self._chat(msgs)
        m = self.parse(reply, legal)
        if m is None:
            self.retries += 1
            msgs += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": "That is not a legal move. Reply with one legal square only."},
            ]
            m = self.parse(self._chat(msgs), legal)
        if m is None:
            self.fallbacks += 1
            m = self.rng.choice(legal)
        return m

    def usd(self) -> float | None:
        if self.price_in is None or self.price_out is None:
            return None
        return (self.prompt_tokens * self.price_in + self.completion_tokens * self.price_out) / 1e6

    def stats(self) -> dict:
        """Totals since this player was built; divide by games played for per-game figures."""
        return {
            "moves": self.moves,
            "calls": self.calls,
            "retries": self.retries,
            "fallbacks": self.fallbacks,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "usd": self.usd(),
            "seconds": round(self.seconds, 3),
            "sec_per_move": round(self.seconds / self.moves, 3) if self.moves else None,
        }


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "")
    return float(raw) if raw else None
