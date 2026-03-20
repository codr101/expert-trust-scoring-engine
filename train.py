#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random

from expert_trust.agent import TabularQLearningAgent
from expert_trust.env import ExpertEvaluationEnv
from expert_trust.rewards import FLAG, PASS


def run_episode(env: ExpertEvaluationEnv, agent: TabularQLearningAgent, rng: random.Random) -> dict:
    obs, info = env.reset()
    total_reward = 0.0
    steps = 0
    terminal_info = info

    while True:
        action = agent.select_action(obs, rng)
        res = env.step(action)
        total_reward += res.reward
        steps += 1
        agent.update(obs, action, res.reward, res.observation, res.terminated)
        terminal_info = res.info
        if res.terminated or res.truncated:
            break
        obs = res.observation

    act = terminal_info.get("action_taken")
    pred_fraud = act == FLAG
    true_fraud = bool(terminal_info.get("is_fraud"))
    correct = pred_fraud == true_fraud and act in (PASS, FLAG)
    return {
        "reward": total_reward,
        "steps": steps,
        "true_fraud": true_fraud,
        "action": act,
        "correct": correct,
    }


def evaluate(env: ExpertEvaluationEnv, agent: TabularQLearningAgent, n: int, seed: int) -> dict:
    rng = random.Random(seed)
    correct = 0
    fp = fn = 0
    for _ in range(n):
        obs, _ = env.reset()
        while True:
            action = agent.select_action(obs, rng, greedy=True)
            res = env.step(action)
            if res.terminated or res.truncated:
                act = res.info.get("action_taken")
                fraud = bool(res.info.get("is_fraud"))
                pred_fraud = act == FLAG
                if pred_fraud == fraud and act in (PASS, FLAG):
                    correct += 1
                if fraud and not pred_fraud:
                    fn += 1
                if not fraud and pred_fraud:
                    fp += 1
                break
            obs = res.observation
    return {"accuracy": correct / n, "false_positives": fp, "false_negatives": fn}


def main() -> None:
    p = argparse.ArgumentParser(description="Train tabular Q agent")
    p.add_argument("--episodes", type=int, default=12_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-n", type=int, default=800)
    args = p.parse_args()

    train_rng = random.Random(args.seed)
    env = ExpertEvaluationEnv(seed=args.seed, fraud_prior=0.22)
    eval_env = ExpertEvaluationEnv(seed=10_000 + args.seed, fraud_prior=0.22)
    agent = TabularQLearningAgent()

    window = 500
    recent_correct: list[int] = []

    for ep in range(1, args.episodes + 1):
        stats = run_episode(env, agent, train_rng)
        recent_correct.append(1 if stats["correct"] else 0)
        if len(recent_correct) > window:
            recent_correct.pop(0)
        agent.decay_epsilon()

        if ep % args.eval_every == 0:
            acc = sum(recent_correct) / max(1, len(recent_correct))
            ev = evaluate(eval_env, agent, args.eval_n, seed=20_000 + ep)
            print(
                f"episode={ep:6d}  train_window_acc={acc:.3f}  "
                f"eval_acc={ev['accuracy']:.3f}  fp={ev['false_positives']}  fn={ev['false_negatives']}"
            )

    print("final eval:")
    print(evaluate(eval_env, agent, args.eval_n, seed=99_999))


if __name__ == "__main__":
    main()
