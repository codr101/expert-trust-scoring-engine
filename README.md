# Expert trust scoring (take-home)

Synthetic experts, a small MDP with partial feature disclosure, and tabular Q-learning for pass / flag / gather-more.

## Layout

- `STRATEGY_MEMO.md` — write-up (thesis + bonus)
- `expert_trust/synthetic.py` — generator + feature vector
- `expert_trust/env.py` — `ExpertEvaluationEnv`
- `expert_trust/rewards.py` — `RewardConfig`, action ids
- `expert_trust/agent.py` — Q-table agent
- `train.py` — training loop

Stdlib only.

```bash
python3 train.py --episodes 12000 --eval-every 2000 --eval-n 800
```

## Observations

Eight features in `[0, 1]` (profile volatility, keyword inflation, grounding, answer uniformity, temporal inconsistency, corroboration gap, session edits, tenure/seniority mismatch) plus one progress scalar. Early timesteps zero out parts of the vector; `CONTINUE` spends budget to reveal more.

Terminal actions: `PASS`, `FLAG`. Exceeding the step limit forces `PASS` with full features visible.

## Rewards

`RewardConfig` in `rewards.py`: false pass costs more than false flag; `CONTINUE` has a negative step cost.

The agent bins the 9-D observation for the Q-table. Training labels in the code come from the hidden `is_fraud` bit in the synthetic data.
