from gymnasium.utils.env_checker import check_env

from lpiradar.power_mgmt.gym_env import RadarGymEnv


def verify_env(max_steps: int = 10) -> dict:
    env = RadarGymEnv()
    check_env(env)

    obs, _ = env.reset()
    total_reward = 0.0
    done = False
    truncated = False
    step_count = 0

    while not (done or truncated) and step_count < max_steps:
        action = env.action_space.sample()
        obs, reward, done, truncated, _ = env.step(action)
        total_reward += float(reward)
        step_count += 1

    return {
        "initial_obs_shape": [int(v) for v in obs.shape],
        "steps": int(step_count),
        "total_reward": float(total_reward),
    }
