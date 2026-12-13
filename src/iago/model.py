"""The searchless net: a small residual CNN with a policy and a value head.

Default size (64 channels, 6 blocks) is about 0.46M parameters, under the
project's 1M budget. ``NetPlayer`` plays the arg-max legal move of one forward
pass: no search, no lookahead.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .board import PASS, Position
from .encode import N_PLANES, encode


@dataclass
class NetConfig:
    channels: int = 64
    blocks: int = 6


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(x + y)


class OthelloNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg or NetConfig()
        c = self.cfg.channels
        self.stem = nn.Sequential(
            nn.Conv2d(N_PLANES, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()
        )
        self.body = nn.Sequential(*[Block(c) for _ in range(self.cfg.blocks)])
        self.policy = nn.Conv2d(c, 1, 1)
        self.value = nn.Sequential(nn.Linear(c, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 3, 8, 8). Returns policy logits (B, 64), illegal squares at -inf, and value (B,) in [-1, 1]."""
        h = self.body(self.stem(x))
        logits = self.policy(h).flatten(1)
        legal = x[:, 2].flatten(1) > 0.5
        logits = logits.masked_fill(~legal, float("-inf"))
        v = self.value(h.mean(dim=(2, 3))).squeeze(-1)
        return logits, v


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save(model: OthelloNet, path: str, meta: dict | None = None) -> None:
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(), "meta": meta or {}}, path)


def load(path: str) -> OthelloNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = OthelloNet(NetConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


class NetPlayer:
    def __init__(self, model: nn.Module, name: str = "net"):
        """``model``: an ``OthelloNet``, or the module of an exported program (``iago export``)."""
        if isinstance(model, OthelloNet):
            model.eval()
        self.model = model
        self.name = name
        torch.set_num_threads(1)

    @staticmethod
    def load(path: str) -> NetPlayer:
        if path.endswith(".pt2"):
            from .infer import load_exported

            return NetPlayer(load_exported(path), name=f"net:{path}")
        return NetPlayer(load(path), name=f"net:{path}")

    @torch.inference_mode()
    def choose(self, pos: Position) -> int:
        moves = pos.legal_moves()
        if moves == [PASS]:
            return PASS
        x = torch.from_numpy(encode(pos)[None])
        logits, _ = self.model(x)
        return int(np.argmax(logits[0].numpy()))
