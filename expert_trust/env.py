"""Expert screening as a small MDP: partial observations, CONTINUE / PASS / FLAG."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from expert_trust.rewards import CONTINUE, FLAG, PASS, RewardConfig
from expert_trust.synthetic import ExpertSample, discretize_features, expert_to_feature_vector, sample_expert


@dataclass
class StepResult:
    observation: list[float]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class ExpertEvaluationEnv:
    def __init__(
        self,
        *,
        seed: int | None = None,
        fraud_prior: float = 0.22,
        reward_config: RewardConfig | None = None,
        bins_per_dim: int = 4,
        obs_noise: float = 0.04,
    ) -> None:
        self._rng = random.Random(seed)
        self.fraud_prior = fraud_prior
        self.reward_config = reward_config or RewardConfig()
        self.bins_per_dim = bins_per_dim
        self.obs_noise = obs_noise
        self._sample: ExpertSample | None = None
        self._true_vec: list[float] | None = None
        self._step: int = 0

    def reset(self) -> tuple[list[float], dict[str, Any]]:
        self._sample = sample_expert(self._rng, fraud_prior=self.fraud_prior)
        self._true_vec = expert_to_feature_vector(self._sample)
        self._step = 0
        obs = self._build_obs()
        info = {"is_fraud": self._sample.is_fraud}
        return obs, info

    def _disclosure_for_step(self, t: int) -> list[float]:
        masks = [
            [1, 1, 0, 0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ]
        return masks[min(t, len(masks) - 1)]

    def _build_obs(self) -> list[float]:
        assert self._true_vec is not None
        mask = self._disclosure_for_step(self._step)
        partial: list[float] = []
        for tv, m in zip(self._true_vec, mask):
            noise = self._rng.gauss(0.0, self.obs_noise)
            partial.append(_clip(tv * m + noise * m, 0.0, 1.0))
        denom = max(1, self.reward_config.max_steps - 1)
        progress = self._step / denom
        partial.append(progress)
        return partial

    def step(self, action: int) -> StepResult:
        assert self._sample is not None and self._true_vec is not None
        cfg = self.reward_config

        if action == CONTINUE:
            r = cfg.continue_step_cost
            self._step += 1
            if self._step >= cfg.max_steps:
                terminated = True
                reward = _terminal_reward(self._sample.is_fraud, PASS, cfg) + r
                obs = self._build_obs()
                info = _info(self._sample, self._true_vec, PASS, self.bins_per_dim, forced=True)
                return StepResult(obs, reward, terminated, False, info)
            obs = self._build_obs()
            return StepResult(obs, r, False, False, _info(self._sample, self._true_vec, None, self.bins_per_dim))

        if action not in (PASS, FLAG):
            raise ValueError(f"Invalid action {action}")

        reward = _terminal_reward(self._sample.is_fraud, action, cfg)
        terminated = True
        obs = self._build_obs()
        return StepResult(obs, reward, terminated, False, _info(self._sample, self._true_vec, action, self.bins_per_dim))


def _terminal_reward(is_fraud: bool, action: int, cfg: RewardConfig) -> float:
    if action == PASS:
        return cfg.false_pass if is_fraud else cfg.correct_pass
    if action == FLAG:
        return cfg.correct_flag if is_fraud else cfg.false_flag
    raise ValueError(action)


def _info(
    sample: ExpertSample,
    true_vec: list[float],
    action: int | None,
    bins_per_dim: int,
    forced: bool = False,
) -> dict[str, Any]:
    state_tuple = discretize_features(true_vec, bins_per_dim)
    return {
        "action_taken": action,
        "is_fraud": sample.is_fraud,
        "discrete_state": state_tuple,
        "forced_resolution": forced,
    }
