"""Synthetic experts for the toy MDP."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class ExpertSample:
    is_fraud: bool
    profile_delta_volatility: float
    keyword_inflation_index: float
    grounding_density: float
    answer_length_uniformity: float
    temporal_inconsistency: float
    corroboration_gap: float
    session_edit_spike: float
    tenure_seniority_mismatch: float


def _trunc_normal(rng: random.Random, mean: float, std: float, low: float, high: float) -> float:
    x = rng.gauss(mean, std)
    return max(low, min(high, x))


def sample_expert(rng: random.Random, fraud_prior: float = 0.22) -> ExpertSample:
    """Draw features conditional on hidden is_fraud (inflated profile / weak grounding vs. baseline)."""
    is_fraud = rng.random() < fraud_prior

    if is_fraud:
        profile_delta_volatility = _trunc_normal(rng, 0.75, 0.12, 0.2, 1.0)
        keyword_inflation_index = _trunc_normal(rng, 0.72, 0.14, 0.2, 1.0)
        grounding_density = _trunc_normal(rng, 0.28, 0.12, 0.0, 0.85)
        answer_length_uniformity = _trunc_normal(rng, 0.78, 0.1, 0.2, 1.0)
        temporal_inconsistency = _trunc_normal(rng, 0.62, 0.15, 0.1, 1.0)
        corroboration_gap = _trunc_normal(rng, 0.68, 0.14, 0.1, 1.0)
        session_edit_spike = _trunc_normal(rng, 0.55, 0.18, 0.0, 1.0)
        tenure_seniority_mismatch = _trunc_normal(rng, 0.7, 0.12, 0.15, 1.0)
    else:
        profile_delta_volatility = _trunc_normal(rng, 0.35, 0.18, 0.0, 0.95)
        keyword_inflation_index = _trunc_normal(rng, 0.38, 0.2, 0.0, 0.95)
        grounding_density = _trunc_normal(rng, 0.68, 0.16, 0.1, 1.0)
        answer_length_uniformity = _trunc_normal(rng, 0.42, 0.2, 0.0, 0.9)
        temporal_inconsistency = _trunc_normal(rng, 0.32, 0.18, 0.0, 0.9)
        corroboration_gap = _trunc_normal(rng, 0.36, 0.2, 0.0, 0.95)
        session_edit_spike = _trunc_normal(rng, 0.35, 0.2, 0.0, 0.9)
        tenure_seniority_mismatch = _trunc_normal(rng, 0.34, 0.18, 0.0, 0.9)

    return ExpertSample(
        is_fraud=is_fraud,
        profile_delta_volatility=profile_delta_volatility,
        keyword_inflation_index=keyword_inflation_index,
        grounding_density=grounding_density,
        answer_length_uniformity=answer_length_uniformity,
        temporal_inconsistency=temporal_inconsistency,
        corroboration_gap=corroboration_gap,
        session_edit_spike=session_edit_spike,
        tenure_seniority_mismatch=tenure_seniority_mismatch,
    )


def expert_to_feature_vector(sample: ExpertSample) -> list[float]:
    return [
        sample.profile_delta_volatility,
        sample.keyword_inflation_index,
        sample.grounding_density,
        sample.answer_length_uniformity,
        sample.temporal_inconsistency,
        sample.corroboration_gap,
        sample.session_edit_spike,
        sample.tenure_seniority_mismatch,
    ]


def discretize_features(vec: list[float], bins_per_dim: int = 4) -> tuple[int, ...]:
    idx: list[int] = []
    n = bins_per_dim
    for v in vec:
        edges = [i / n for i in range(1, n)]
        b = 0
        for j, e in enumerate(edges):
            if v <= e:
                b = j
                break
        else:
            b = n - 1
        idx.append(b)
    return tuple(idx)


def batch_experts(n: int, seed: int | None = None, fraud_prior: float = 0.22) -> list[ExpertSample]:
    rng = random.Random(seed)
    return [sample_expert(rng, fraud_prior=fraud_prior) for _ in range(n)]
