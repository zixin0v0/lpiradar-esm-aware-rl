# -*- coding: utf-8 -*-
from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from lpiradar.power_mgmt.env_config import RLConfig, RadarConfig
from lpiradar.power_mgmt.gym_env import RadarGymEnv
from lpiradar.power_mgmt.train import ActorCritic
from lpiradar.utils.paths import RunPaths


def _resolve_checkpoint(run_paths: RunPaths, ckpt: str) -> Path:
    if ckpt == "best":
        path = run_paths.models / "best_ppo_radar_model.pth"
    elif ckpt == "last":
        path = run_paths.models / "ppo_radar_model.pth"
    else:
        path = Path(ckpt)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_state_dict(model: ActorCritic, ckpt_path: Path, device: torch.device) -> None:
    try:
        state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(state)


def _run_single_episode(
    env: RadarGymEnv,
    model: ActorCritic,
    device: torch.device,
    max_steps: int,
    seed: int | None,
):
    state, _ = env.reset(seed=seed)
    done = False
    truncated = False

    history = {
        "dist": [],
        "p_cw": [],
        "t_dwell": [],
        "snr": [],
        "alpha": [],
        "waveform": [],
        "target_confidence": [],
        "target_threat": [],
        "esm_detect_prob": [],
        "rewards": [],
    }

    steps = 0
    total_reward = 0.0
    detect_pass_steps = 0
    alpha_gt1_steps = 0

    while not (done or truncated) and steps < max_steps:
        steps += 1
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            alpha, beta, logits, _ = model(state_t)
            action_cont = (alpha / (alpha + beta)).cpu().numpy()[0]
            waveform = int(torch.argmax(logits, dim=-1).item())
            gym_cont = action_cont * 2.0 - 1.0

        action_dict = {
            "continuous": gym_cont,
            "waveform": waveform,
        }

        raw_dist = env.state[0]
        next_state, reward, done, truncated, info = env.step(action_dict)

        history["dist"].append(raw_dist / 1000.0)
        history["p_cw"].append(float(info["power_w"]))
        history["t_dwell"].append(float(info["t_dwell_s"]) * 1000.0)
        history["snr"].append(float(info["snr"]))
        history["alpha"].append(float(info["alpha"]))
        history["waveform"].append(int(info.get("waveform_idx", waveform)))
        history["target_confidence"].append(float(info.get("target_confidence", 0.0)))
        history["target_threat"].append(float(info.get("target_threat", 0.0)))
        history["esm_detect_prob"].append(float(info.get("esm_detect_prob", 0.0)))
        history["rewards"].append(float(reward))

        detect_pass_steps += int(bool(info.get("detect_pass", False)))
        alpha_gt1_steps += int(float(info.get("alpha", 0.0)) > 1.0)

        total_reward += float(reward)
        state = next_state

    return {
        "history": history,
        "steps": int(steps),
        "total_reward": float(total_reward),
        "final_reward": float(history["rewards"][-1]) if history["rewards"] else 0.0,
        "detect_pass_steps": int(detect_pass_steps),
        "alpha_gt1_steps": int(alpha_gt1_steps),
    }


def _plot_history(history: dict, plot_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    plt.subplots_adjust(hspace=0.3, wspace=0.3)

    axs[0, 0].plot(history["dist"], history["p_cw"], "b-o", markersize=3)
    axs[0, 0].set_title("Transmit Power Management (LPI Strategy)")
    axs[0, 0].set_xlabel("Distance (km)")
    axs[0, 0].set_ylabel("Transmit Power P_CW (W)")
    axs[0, 0].invert_xaxis()
    axs[0, 0].grid(True)

    axs[0, 1].plot(history["dist"], history["snr"], "r-")
    axs[0, 1].axhline(
        y=RadarConfig.SNR_MIN_R_DB,
        color="g",
        linestyle="--",
        label="Detection Threshold",
    )
    axs[0, 1].set_title("Radar Detection SNR Performance")
    axs[0, 1].set_xlabel("Distance (km)")
    axs[0, 1].set_ylabel("SNR (dB)")
    axs[0, 1].invert_xaxis()
    axs[0, 1].legend()
    axs[0, 1].grid(True)

    axs[1, 0].plot(history["dist"], history["alpha"], "m-")
    axs[1, 0].axhline(y=1.0, color="k", linestyle="--", label="Intercept Threshold")
    axs[1, 0].set_yscale("log")
    axs[1, 0].set_title("Intercept Factor (Alpha - Log Scale)")
    axs[1, 0].set_xlabel("Distance (km)")
    axs[1, 0].set_ylabel("Alpha (Linear)")
    axs[1, 0].invert_xaxis()
    axs[1, 0].legend()
    axs[1, 0].grid(True)

    axs[1, 1].plot(history["rewards"], "g-", label="Reward")
    axs[1, 1].plot(history["target_confidence"], "b-", label="Target Conf")
    axs[1, 1].plot(history["esm_detect_prob"], "r-", label="ESM Detect Prob")
    axs[1, 1].set_title("Reward / Recognition / ESM Risk")
    axs[1, 1].set_xlabel("Step")
    axs[1, 1].set_ylabel("Value")
    axs[1, 1].legend()
    axs[1, 1].grid(True)

    plt.savefig(str(plot_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_policy(
    run_paths: RunPaths,
    ckpt: str = "best",
    eval_episodes: int = 10,
    seed: int | None = 42,
    target_model_path: str | None = None,
    max_steps: int | None = None,
) -> dict:
    _set_seed(seed)

    env = RadarGymEnv(target_model_path=target_model_path)

    state_dim = RLConfig.STATE_DIM
    action_dim_cont = 2
    action_dim_disc = 12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic(state_dim, action_dim_cont, action_dim_disc).to(device)

    ckpt_path = _resolve_checkpoint(run_paths, ckpt)
    _load_state_dict(model, ckpt_path, device)
    model.eval()

    episodes = max(1, int(eval_episodes))
    horizon = int(max_steps or RLConfig.MAX_STEPS)

    returns = []
    steps_arr = []
    detect_pass_steps_total = 0
    alpha_gt1_steps_total = 0
    total_steps = 0

    first_history = None
    first_final_reward = 0.0

    for idx in range(episodes):
        ep_seed = None if seed is None else int(seed + idx)
        result = _run_single_episode(
            env=env,
            model=model,
            device=device,
            max_steps=horizon,
            seed=ep_seed,
        )
        returns.append(result["total_reward"])
        steps_arr.append(result["steps"])
        total_steps += int(result["steps"])
        detect_pass_steps_total += int(result["detect_pass_steps"])
        alpha_gt1_steps_total += int(result["alpha_gt1_steps"])

        if idx == 0:
            first_history = result["history"]
            first_final_reward = result["final_reward"]

    plot_path = run_paths.plots / "rl_evaluation_result.png"
    if first_history is not None:
        _plot_history(first_history, plot_path)

    returns_np = np.asarray(returns, dtype=np.float64)
    steps_np = np.asarray(steps_arr, dtype=np.float64)
    denom = max(1, int(total_steps))

    return {
        "checkpoint": str(ckpt_path),
        "plot": str(plot_path),
        "eval_episodes": int(episodes),
        "max_steps": int(horizon),
        "mean_total_reward": float(returns_np.mean()),
        "std_total_reward": float(returns_np.std()),
        "mean_steps": float(steps_np.mean()),
        "final_reward": float(first_final_reward),
        "detect_pass_rate": float(detect_pass_steps_total / denom),
        "alpha_gt1_rate": float(alpha_gt1_steps_total / denom),
        "seed": seed,
        "target_model_path": target_model_path,
    }
