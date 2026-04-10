# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Beta, Categorical

from lpiradar.power_mgmt.env_config import RLConfig
from lpiradar.power_mgmt.gym_env import RadarGymEnv
from lpiradar.utils.paths import RunPaths


class ActorCritic(nn.Module):
    """Hybrid-action PPO Actor-Critic (continuous power/dwell + discrete waveform)."""

    def __init__(self, state_dim: int, action_dim_cont: int, action_dim_disc: int):
        super().__init__()

        self.base = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )

        self.actor_cont_alpha = nn.Sequential(nn.Linear(64, action_dim_cont), nn.Softplus())
        self.actor_cont_beta = nn.Sequential(nn.Linear(64, action_dim_cont), nn.Softplus())
        self.actor_disc_logits = nn.Linear(64, action_dim_disc)
        self.critic = nn.Linear(64, 1)

    def forward(self, state):
        feature = self.base(state)
        alpha = self.actor_cont_alpha(feature) + 1.0
        beta = self.actor_cont_beta(feature) + 1.0
        logits = self.actor_disc_logits(feature)
        value = self.critic(feature)
        return alpha, beta, logits, value


class PPOAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim_cont: int,
        action_dim_disc: int,
        lr: float = RLConfig.LEARNING_RATE,
        max_grad_norm: float = 0.5,
        gae_lambda: float = RLConfig.GAE_LAMBDA,
        entropy_coef: float = RLConfig.ENTROPY_COEF,
        value_coef: float = RLConfig.VALUE_COEF,
        minibatch_size: int = RLConfig.MINIBATCH_SIZE,
    ):
        self.policy = ActorCritic(state_dim, action_dim_cont, action_dim_disc)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = RLConfig.GAMMA
        self.eps_clip = RLConfig.EPS_CLIP
        self.k_epochs = RLConfig.K_EPOCHS

        self.max_grad_norm = float(max_grad_norm)
        self.gae_lambda = float(gae_lambda)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.minibatch_size = int(minibatch_size)

    def select_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            alpha, beta, logits, value = self.policy(state_t)

        dist_cont = Beta(alpha, beta)
        dist_disc = Categorical(logits=logits)

        action_cont = dist_cont.sample()
        action_disc = dist_disc.sample()

        log_prob = dist_cont.log_prob(action_cont).sum() + dist_disc.log_prob(action_disc)

        gym_cont = action_cont.numpy()[0] * 2.0 - 1.0
        action_dict = {
            "continuous": gym_cont.astype(np.float32),
            "waveform": int(action_disc.item()),
        }
        return action_dict, action_cont, int(action_disc.item()), log_prob, float(value.item())

    def _compute_gae(self, rewards, values, next_values, dones):
        rewards_t = torch.FloatTensor(rewards)
        values_t = torch.FloatTensor(values)
        next_values_t = torch.FloatTensor(next_values)
        dones_t = torch.FloatTensor(dones)

        deltas = rewards_t + self.gamma * (1.0 - dones_t) * next_values_t - values_t
        advantages = torch.zeros_like(deltas)

        gae = 0.0
        for t in reversed(range(len(deltas))):
            gae = deltas[t] + self.gamma * self.gae_lambda * (1.0 - dones_t[t]) * gae
            advantages[t] = gae

        returns = advantages + values_t
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns

    def update(self, memory):
        n_samples = len(memory.states)
        if n_samples == 0:
            return

        states = torch.FloatTensor(np.array(memory.states))
        old_actions_cont = torch.FloatTensor(np.array(memory.actions_cont)).view(-1, 2)
        old_actions_disc = torch.LongTensor(np.array(memory.actions_disc)).view(-1)
        old_logprobs = torch.FloatTensor(np.array(memory.logprobs)).view(-1)

        advantages, returns = self._compute_gae(
            rewards=memory.rewards,
            values=memory.values,
            next_values=memory.next_values,
            dones=memory.is_terminals,
        )

        for _ in range(self.k_epochs):
            indices = torch.randperm(n_samples)
            for start in range(0, n_samples, self.minibatch_size):
                batch_idx = indices[start : start + self.minibatch_size]

                batch_states = states[batch_idx]
                batch_actions_cont = old_actions_cont[batch_idx]
                batch_actions_disc = old_actions_disc[batch_idx]
                batch_old_logprobs = old_logprobs[batch_idx]
                batch_adv = advantages[batch_idx]
                batch_returns = returns[batch_idx]

                alpha, beta, logits, state_values = self.policy(batch_states)
                dist_cont = Beta(alpha, beta)
                dist_disc = Categorical(logits=logits)

                logprobs_cont = dist_cont.log_prob(batch_actions_cont).sum(dim=-1)
                logprobs_disc = dist_disc.log_prob(batch_actions_disc)
                logprobs = logprobs_cont + logprobs_disc

                entropy = dist_cont.entropy().sum(dim=-1) + dist_disc.entropy()

                ratios = torch.exp(logprobs - batch_old_logprobs)
                surr1 = ratios * batch_adv
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * batch_adv

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.MSELoss()(state_values.view(-1), batch_returns)
                entropy_bonus = entropy.mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_bonus

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()


class Memory:
    def __init__(self):
        self.states = []
        self.actions_cont = []
        self.actions_disc = []
        self.logprobs = []
        self.rewards = []
        self.values = []
        self.next_values = []
        self.is_terminals = []

    def clear(self):
        del self.states[:]
        del self.actions_cont[:]
        del self.actions_disc[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.values[:]
        del self.next_values[:]
        del self.is_terminals[:]


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _deterministic_action(policy: ActorCritic, state: np.ndarray) -> dict:
    t_state = torch.FloatTensor(state).unsqueeze(0)
    with torch.no_grad():
        alpha, beta, logits, _ = policy(t_state)
        a_mean = (alpha / (alpha + beta)).numpy()[0]
        wf = int(torch.argmax(logits, dim=-1).item())
    return {
        "continuous": (a_mean * 2.0 - 1.0).astype(np.float32),
        "waveform": wf,
    }


def _evaluate_policy(
    env: RadarGymEnv,
    policy: ActorCritic,
    episodes: int,
    max_steps: int,
    seed_base: int | None = None,
) -> tuple[float, float, float, float]:
    returns: list[float] = []
    detect_pass = 0
    alpha_gt1 = 0
    n_steps = 0
    for idx in range(episodes):
        eval_seed = None if seed_base is None else int(seed_base + idx)
        t_state, _ = env.reset(seed=eval_seed)
        t_done = False
        t_truncated = False
        t_reward = 0.0
        t_steps = 0

        while not (t_done or t_truncated) and t_steps < max_steps:
            t_steps += 1
            t_act = _deterministic_action(policy, t_state)
            t_state, t_rew, t_done, t_truncated, t_info = env.step(t_act)
            t_reward += float(t_rew)
            n_steps += 1
            detect_pass += int(bool(t_info.get("detect_pass", False)))
            alpha_gt1 += int(float(t_info.get("alpha", 0.0)) > 1.0)

        returns.append(t_reward)

    arr = np.asarray(returns, dtype=np.float64)
    denom = max(1, n_steps)
    detect_pass_rate = detect_pass / denom
    alpha_gt1_rate = alpha_gt1 / denom
    return float(arr.mean()), float(arr.std()), float(detect_pass_rate), float(alpha_gt1_rate)


def _moving_average(values: list[float], window: int = 20) -> list[float]:
    if not values:
        return []
    w = max(1, int(window))
    arr = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(arr)
    csum = np.cumsum(arr)
    for i in range(len(arr)):
        left = max(0, i - w + 1)
        total = csum[i] - (csum[left - 1] if left > 0 else 0.0)
        out[i] = total / (i - left + 1)
    return out.tolist()


def _save_training_curve(
    run_paths: RunPaths,
    episode_rewards: list[float],
    eval_means: list[float],
    eval_scores: list[float],
) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episode_rewards, label="episode_reward(raw)", color="tab:blue", alpha=0.25)

    smooth = _moving_average(episode_rewards, window=20)
    ax.plot(smooth, label="episode_reward(ma20)", color="tab:blue", linewidth=2)

    if eval_means:
        x = np.linspace(1, len(episode_rewards), num=len(eval_means), dtype=int)
        ax.plot(x, eval_means, label="eval_mean_reward", color="tab:orange", linewidth=2)
        ax.plot(x, eval_scores, label="eval_score", color="tab:red", linewidth=2)

    ax.set_title("Training Reward Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plot_path = run_paths.plots / "train_reward_curve.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(plot_path)


def train_ppo(
    run_paths: RunPaths,
    max_episodes: int | None = None,
    max_steps: int | None = None,
    update_timestep: int | None = None,
    eval_interval: int = 50,
    test_episodes: int = 10,
    seed: int | None = 42,
    max_grad_norm: float = 0.5,
    target_model_path: str | None = None,
) -> dict:
    _set_seed(seed)

    best_model_path = run_paths.models / "best_ppo_radar_model.pth"
    last_model_path = run_paths.models / "ppo_radar_model.pth"

    env = RadarGymEnv(target_model_path=target_model_path)
    state_dim = RLConfig.STATE_DIM

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim_cont=2,
        action_dim_disc=12,
        max_grad_norm=max_grad_norm,
        gae_lambda=RLConfig.GAE_LAMBDA,
        entropy_coef=RLConfig.ENTROPY_COEF,
        value_coef=RLConfig.VALUE_COEF,
        minibatch_size=RLConfig.MINIBATCH_SIZE,
    )
    memory = Memory()

    max_episodes = int(max_episodes or RLConfig.MAX_EPISODES)
    max_steps = int(max_steps or RLConfig.MAX_STEPS)
    update_timestep = int(update_timestep or RLConfig.UPDATE_TIMESTEP)
    timestep = 0

    reward_clip_low = float(RLConfig.REWARD_CLIP_LOW)
    reward_clip_high = float(RLConfig.REWARD_CLIP_HIGH)

    best_reward = -float("inf")
    best_score = -float("inf")

    episode_rewards: list[float] = []
    eval_means: list[float] = []
    eval_stds: list[float] = []
    eval_scores: list[float] = []
    eval_detect_pass_rates: list[float] = []
    eval_alpha_gt1_rates: list[float] = []

    for episode in range(1, max_episodes + 1):
        ep_seed = None if seed is None else int(seed + episode)
        state, _ = env.reset(seed=ep_seed)
        ep_reward = 0.0

        for t in range(max_steps):
            timestep += 1
            action_dict, action_cont, action_disc, log_prob, value = agent.select_action(state)

            next_state, reward, done, truncated, _ = env.step(action_dict)
            episode_terminal = bool(done or truncated or (t == max_steps - 1))

            if episode_terminal:
                next_value = 0.0
            else:
                t_next_state = torch.FloatTensor(next_state).unsqueeze(0)
                with torch.no_grad():
                    _, _, _, v_next = agent.policy(t_next_state)
                next_value = float(v_next.item())

            clipped_reward = float(np.clip(reward, reward_clip_low, reward_clip_high))

            memory.states.append(state)
            memory.actions_cont.append(action_cont.numpy()[0].astype(np.float32))
            memory.actions_disc.append(int(action_disc))
            memory.logprobs.append(float(log_prob.item()))
            memory.rewards.append(clipped_reward)
            memory.values.append(float(value))
            memory.next_values.append(float(next_value))
            memory.is_terminals.append(float(episode_terminal))

            state = next_state
            ep_reward += float(reward)

            if timestep % update_timestep == 0:
                agent.update(memory)
                memory.clear()

            if episode_terminal:
                break

        episode_rewards.append(ep_reward)

        if episode % eval_interval == 0:
            eval_seed_base = None if seed is None else int(seed + 100000 + episode * 100)
            avg_test_reward, std_test_reward, detect_pass_rate, alpha_gt1_rate = _evaluate_policy(
                env=env,
                policy=agent.policy,
                episodes=test_episodes,
                max_steps=max_steps,
                seed_base=eval_seed_base,
            )
            eval_score = (
                avg_test_reward
                - 0.35 * std_test_reward
                + 200.0 * (detect_pass_rate - 0.7)
                - 60.0 * alpha_gt1_rate
            )

            eval_means.append(avg_test_reward)
            eval_stds.append(std_test_reward)
            eval_scores.append(eval_score)
            eval_detect_pass_rates.append(detect_pass_rate)
            eval_alpha_gt1_rates.append(alpha_gt1_rate)

            if eval_score > best_score:
                best_score = eval_score
                best_reward = avg_test_reward
                torch.save(agent.policy.state_dict(), str(best_model_path))

    if len(memory.states) > 0:
        agent.update(memory)
        memory.clear()

    torch.save(agent.policy.state_dict(), str(last_model_path))

    history = {
        "episode_rewards": episode_rewards,
        "episode_reward_ma20": _moving_average(episode_rewards, window=20),
        "eval_mean_rewards": eval_means,
        "eval_std_rewards": eval_stds,
        "eval_scores": eval_scores,
        "eval_detect_pass_rates": eval_detect_pass_rates,
        "eval_alpha_gt1_rates": eval_alpha_gt1_rates,
        "eval_interval": int(eval_interval),
        "reward_clip": [reward_clip_low, reward_clip_high],
        "stability_profile": {
            "gae_lambda": float(agent.gae_lambda),
            "entropy_coef": float(agent.entropy_coef),
            "value_coef": float(agent.value_coef),
            "minibatch_size": int(agent.minibatch_size),
            "eval_std_penalty": 0.35,
            "eval_alpha_penalty": 60.0,
        },
    }
    history_path = run_paths.metrics / "train_history.json"
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    curve_path = _save_training_curve(run_paths, episode_rewards, eval_means, eval_scores)

    return {
        "best_model": str(best_model_path),
        "last_model": str(last_model_path),
        "best_reward": float(best_reward),
        "best_score": float(best_score),
        "episodes": max_episodes,
        "steps_per_episode": max_steps,
        "seed": seed,
        "test_episodes": int(test_episodes),
        "eval_detect_pass_rate_last": float(eval_detect_pass_rates[-1]) if eval_detect_pass_rates else 0.0,
        "eval_alpha_gt1_rate_last": float(eval_alpha_gt1_rates[-1]) if eval_alpha_gt1_rates else 0.0,
        "max_grad_norm": float(max_grad_norm),
        "gae_lambda": float(agent.gae_lambda),
        "entropy_coef": float(agent.entropy_coef),
        "value_coef": float(agent.value_coef),
        "minibatch_size": int(agent.minibatch_size),
        "target_model_path": target_model_path,
        "history": str(history_path),
        "train_curve": curve_path,
        "reward_clip": [reward_clip_low, reward_clip_high],
    }
