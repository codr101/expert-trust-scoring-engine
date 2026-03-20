from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    correct_pass: float = 1.0
    correct_flag: float = 0.85
    false_flag: float = -0.35
    false_pass: float = -1.15
    continue_step_cost: float = -0.08
    max_steps: int = 3


CONTINUE = 0
PASS = 1
FLAG = 2
