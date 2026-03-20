"""Tabular Q-learning; state = discretized observation bins."""

from __future__ import annotations

from collections import defaultdict
import random

from expert_trust.synthetic import discretize_features


def observation_to_state(obs: list[float], bins_per_dim: int = 4) -> tuple[int, ...]:
    feats = [_clip(x, 0.0, 1.0) for x in obs[:-1]]
    prog = _clip(obs[-1], 0.0, 1.0)
    prog_bin = min(bins_per_dim - 1, int(prog * bins_per_dim))
    base = discretize_features(feats, bins_per_dim=bins_per_dim)
    return base + (prog_bin,)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class TabularQLearningAgent:
    def __init__(
        self,
        *,
        learning_rate: float = 0.18,
        gamma: float = 0.92,
        epsilon: float = 0.12,
        epsilon_decay: float = 0.9995,
        epsilon_min: float = 0.03,
        bins_per_dim: int = 4,
    ) -> None:
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.bins_per_dim = bins_per_dim
        self.q: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    def select_action(self, obs: list[float], rng: random.Random, greedy: bool = False) -> int:
        s = observation_to_state(obs, self.bins_per_dim)
        if not greedy and rng.random() < self.epsilon:
            return rng.randrange(0, 3)
        q = self.q[s]
        max_q = max(q)
        best = [i for i, v in enumerate(q) if v >= max_q - 1e-9]
        return rng.choice(best)

    def update(
        self,
        obs: list[float],
        action: int,
        reward: float,
        next_obs: list[float],
        terminated: bool,
    ) -> None:
        s = observation_to_state(obs, self.bins_per_dim)
        s2 = observation_to_state(next_obs, self.bins_per_dim)
        q_sa = self.q[s][action]
        next_max = 0.0 if terminated else max(self.q[s2])
        target = reward + self.gamma * next_max
        self.q[s][action] = q_sa + self.lr * (target - q_sa)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
