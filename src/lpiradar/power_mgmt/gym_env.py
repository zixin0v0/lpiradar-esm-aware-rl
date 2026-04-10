# -*- coding: utf-8 -*-
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from lpiradar.power_mgmt.env_config import (
    ESMConfig,
    RLConfig,
    RLWeights,
    RadarConfig,
    TargetConfig,
)
from lpiradar.recognition.target import TargetRecognizer


class RadarGymEnv(gym.Env):
    """
    LPI 雷达智能功率管理 Gymnasium 环境。
    状态:
    [距离, RCS, ESM方位, 上一步SNR, 进度, 上一步功率动作, 上一步驻留动作,
     目标识别置信度, 目标威胁评分, ESM检测概率]
    动作: {continuous:[功率动作,驻留动作], waveform:离散波形索引}
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, target_model_path: str | None = None):
        super(RadarGymEnv, self).__init__()

        self.action_space = spaces.Dict(
            {
                "continuous": spaces.Box(
                    low=np.array([-1.0, -1.0], dtype=np.float32),
                    high=np.array([1.0, 1.0], dtype=np.float32),
                    dtype=np.float32,
                ),
                "waveform": spaces.Discrete(12),
            }
        )

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(RLConfig.STATE_DIM,),
            dtype=np.float32,
        )

        self.state = None
        self.target_class_idx = 0
        self.last_snr_db = 0.0
        self.current_step = 0
        self.max_steps = RLConfig.MAX_STEPS
        self.last_action_cont = np.zeros(2, dtype=np.float32)
        self.low_snr_streak = 0
        self.target_probs = np.full((len(TargetConfig.TARGET_CLASSES),), 1.0 / len(TargetConfig.TARGET_CLASSES), dtype=np.float32)
        self.target_confidence = 1.0 / len(TargetConfig.TARGET_CLASSES)
        self.target_threat = float(np.mean(TargetConfig.TARGET_CLASS_THREAT))
        self.esm_detect_prob = 0.5

        self.target_recognizer = None
        if target_model_path:
            p = Path(target_model_path)
            if p.exists():
                self.target_recognizer = TargetRecognizer.load(p)

    def _max_detectable_distance(self, rcs: float) -> float:
        """在 Pmax/Tmax 条件下的理论最远可探测距离（忽略截获约束）。"""
        p_cw = RadarConfig.P_CW_MAX_W
        t_dwell = RadarConfig.T_DWELL_MAX_S
        gp_linear = RadarConfig.B_TX_HZ * t_dwell

        snr_target = RadarConfig.SNR_MIN_R_DB
        noise_floor_db = 10.0 * np.log10(
            RadarConfig.K_BOLTZMANN
            * RadarConfig.T_0
            * RadarConfig.B_R
            * RadarConfig.F_R
        )

        const_db = (
            10.0 * np.log10(p_cw)
            + RadarConfig.G_T_DB
            + RadarConfig.G_R_DB
            + 20.0 * np.log10(RadarConfig.LAMBDA)
            + 10.0 * np.log10(max(rcs, 1e-8))
            - 10.0 * np.log10((4.0 * np.pi) ** 3)
            - RadarConfig.LOSS_RADAR_DB
            - noise_floor_db
            + 10.0 * np.log10(gp_linear)
        )

        # snr = const - 40log10(R) => R = 10^((const-snr)/40)
        log_r = (const_db - snr_target) / 40.0
        return float(10 ** log_r)

    def _get_obs(self):
        dist, rcs, esm_mode = self.state

        norm_dist = (
            2.0
            * (dist - TargetConfig.DISTANCE_MIN)
            / (TargetConfig.DISTANCE_MAX - TargetConfig.DISTANCE_MIN)
            - 1.0
        )

        log_rcs = np.log10(max(rcs, 1e-8))
        log_min = np.log10(TargetConfig.RCS_MIN)
        log_max = np.log10(TargetConfig.RCS_MAX)
        norm_rcs = 2.0 * (log_rcs - log_min) / (log_max - log_min) - 1.0

        norm_esm = 1.0 if esm_mode else -1.0

        norm_snr = np.clip(
            2.0 * (self.last_snr_db - (-20.0)) / (60.0 - (-20.0)) - 1.0,
            -1.0,
            1.0,
        )

        norm_step = 2.0 * (self.current_step / self.max_steps) - 1.0

        norm_last_p = self.last_action_cont[0]
        norm_last_t = self.last_action_cont[1]

        norm_target_conf = np.clip(2.0 * self.target_confidence - 1.0, -1.0, 1.0)
        norm_target_threat = np.clip(2.0 * self.target_threat - 1.0, -1.0, 1.0)
        norm_esm_detect_prob = np.clip(2.0 * self.esm_detect_prob - 1.0, -1.0, 1.0)

        return np.array(
            [
                norm_dist,
                norm_rcs,
                norm_esm,
                norm_snr,
                norm_step,
                norm_last_p,
                norm_last_t,
                norm_target_conf,
                norm_target_threat,
                norm_esm_detect_prob,
            ],
            dtype=np.float32,
        )

    def _estimate_target_probs(self, rcs_m2: float, snr_db: float, dist_m: float) -> np.ndarray:
        if self.target_recognizer is not None:
            probs = self.target_recognizer.predict_proba(
                rcs_m2=rcs_m2,
                snr_db=snr_db,
                distance_m=dist_m,
                micro_hint=0.5,
            )
            return probs.astype(np.float32)

        # Fallback: 使用 RCS 与 SNR 的启发式后验
        log_rcs = np.log10(max(rcs_m2, 1e-8))
        log_means = np.log10(np.maximum(TargetConfig.TARGET_CLASS_RCS_MEAN_M2, 1e-8))
        sigma = 0.18 + max(0.0, (10.0 - snr_db)) / 35.0
        score = -0.5 * ((log_rcs - log_means) / max(sigma, 1e-3)) ** 2
        score = score - np.max(score)
        probs = np.exp(score)
        probs = probs / np.sum(probs)
        return probs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.target_class_idx = int(self.np_random.integers(low=0, high=len(TargetConfig.TARGET_CLASSES)))
        class_rcs_mean = float(TargetConfig.TARGET_CLASS_RCS_MEAN_M2[self.target_class_idx])
        rcs_jitter = float(10.0 ** self.np_random.normal(loc=0.0, scale=0.25))
        init_rcs = float(np.clip(class_rcs_mean * rcs_jitter, TargetConfig.RCS_MIN, TargetConfig.RCS_MAX))
        init_esm_main = bool(
            self.np_random.choice(
                [True, False],
                p=[ESMConfig.ESM_MAIN_LOBE_PROB, 1.0 - ESMConfig.ESM_MAIN_LOBE_PROB],
            )
        )

        # 让初始距离更多落在“本回合可达到检测门限”的区间，降低无解状态比例。
        closure_budget = self.max_steps * TargetConfig.DISTANCE_CLOSURE_PER_STEP_M
        max_detect = self._max_detectable_distance(init_rcs)
        max_init = min(TargetConfig.DISTANCE_MAX, max_detect + closure_budget)
        min_init = TargetConfig.DISTANCE_MIN
        if max_init <= min_init:
            max_init = min_init + 1.0

        init_dist = float(self.np_random.uniform(min_init, max_init))

        self.state = (init_dist, init_rcs, init_esm_main)
        self.last_snr_db = 0.0
        self.current_step = 0
        self.last_action_cont = np.zeros(2, dtype=np.float32)
        self.low_snr_streak = 0
        self.target_probs = self._estimate_target_probs(init_rcs, self.last_snr_db, init_dist)
        self.target_confidence = float(np.max(self.target_probs))
        self.target_threat = float(np.dot(self.target_probs, TargetConfig.TARGET_CLASS_THREAT))
        self.esm_detect_prob = 0.5

        return self._get_obs(), {}

    def step(self, action):
        dist, rcs, esm_is_main = self.state

        cont_action = np.asarray(action["continuous"], dtype=np.float32)
        cont_action = np.clip(cont_action, -1.0, 1.0)

        waveform_idx = int(action.get("waveform", 0))
        waveform_idx = int(np.clip(waveform_idx, 0, 11))

        t_dwell = RadarConfig.dwell_from_action(float(cont_action[1]))
        p_required = RadarConfig.required_power_for_snr(
            distance_m=dist,
            rcs_m2=rcs,
            t_dwell_s=t_dwell,
            snr_target_db=RadarConfig.SNR_MIN_R_DB,
        )
        p_cw = RadarConfig.power_from_relative_action(float(cont_action[0]), p_required)

        # 探测链路
        gp_linear = RadarConfig.B_TX_HZ * t_dwell

        pr_db = (
            10.0 * np.log10(p_cw)
            + RadarConfig.G_T_DB
            + RadarConfig.G_R_DB
            + 20.0 * np.log10(RadarConfig.LAMBDA)
            + 10.0 * np.log10(max(rcs, 1e-8))
            - 10.0 * np.log10((4.0 * np.pi) ** 3)
            - 40.0 * np.log10(max(dist, 1.0))
            - RadarConfig.LOSS_RADAR_DB
        )

        noise_floor_db = 10.0 * np.log10(
            RadarConfig.K_BOLTZMANN * RadarConfig.T_0 * RadarConfig.B_R * RadarConfig.F_R
        )
        snr_actual_db = pr_db - noise_floor_db + 10.0 * np.log10(gp_linear)

        # 截获链路
        gt_esm_db = RadarConfig.G_T_DB if esm_is_main else RadarConfig.G_T_SIDELOBE_DB
        pi_db = (
            10.0 * np.log10(p_cw)
            + gt_esm_db
            + ESMConfig.G_I_DB
            + 20.0 * np.log10(RadarConfig.LAMBDA)
            - 10.0 * np.log10((4.0 * np.pi * max(dist, 1.0)) ** 2)
            - ESMConfig.LOSS_ESM_DB
        )

        noise_floor_esm_db = 10.0 * np.log10(
            RadarConfig.K_BOLTZMANN * RadarConfig.T_0 * ESMConfig.B_I * ESMConfig.F_I
        )
        snr_esm_db = pi_db - noise_floor_esm_db

        waveform_bonus = float(ESMConfig.WAVEFORM_STEALTH_BONUS_DB[waveform_idx])
        snr_i_effective = ESMConfig.SNR_MIN_I_DB + waveform_bonus
        alpha_linear = 10.0 ** ((snr_esm_db - snr_i_effective) / 10.0)
        # alpha=1 对应 0.5；alpha>>1 -> 接近1
        self.esm_detect_prob = float(1.0 / (1.0 + np.exp(-2.0 * np.log10(alpha_linear + 1e-8))))
        self.esm_detect_prob = float(np.clip(self.esm_detect_prob, 0.0, 1.0))

        self.target_probs = self._estimate_target_probs(rcs, snr_actual_db, dist)
        self.target_confidence = float(np.max(self.target_probs))
        self.target_threat = float(np.dot(self.target_probs, TargetConfig.TARGET_CLASS_THREAT))

        reward_details = RLWeights.calculate_reward_details(
            snr_actual_db,
            RadarConfig.SNR_MIN_R_DB,
            alpha_linear,
            p_cw,
            target_confidence=self.target_confidence,
            target_threat=self.target_threat,
            esm_detect_prob=self.esm_detect_prob,
        )
        reward = float(reward_details["total"])

        severe_snr_fail = snr_actual_db < (RadarConfig.SNR_MIN_R_DB - RLConfig.EARLY_FAIL_MARGIN_DB)
        if severe_snr_fail:
            self.low_snr_streak += 1
        else:
            self.low_snr_streak = 0

        new_dist = max(
            TargetConfig.DISTANCE_MIN,
            dist - TargetConfig.DISTANCE_CLOSURE_PER_STEP_M,
        )

        self.current_step += 1
        done_by_distance = bool(new_dist <= TargetConfig.DISTANCE_MIN)
        done_by_early_fail = bool(self.low_snr_streak >= RLConfig.EARLY_FAIL_STREAK)
        if done_by_early_fail:
            reward += float(RLConfig.EARLY_FAIL_PENALTY)
            reward_details["early_fail_penalty"] = float(RLConfig.EARLY_FAIL_PENALTY)
        else:
            reward_details["early_fail_penalty"] = 0.0

        done = bool(done_by_distance or done_by_early_fail)
        truncated = bool(self.current_step >= self.max_steps)

        self.state = (new_dist, rcs, esm_is_main)
        self.last_snr_db = snr_actual_db
        self.last_action_cont = cont_action

        info = {
            "snr": float(snr_actual_db),
            "alpha": float(alpha_linear),
            "power_w": float(p_cw),
            "power_required_w": float(p_required),
            "power_ratio": float(p_cw / max(p_required, 1e-8)),
            "t_dwell_s": float(t_dwell),
            "waveform_idx": waveform_idx,
            "esm_main_lobe": esm_is_main,
            "detect_pass": bool(snr_actual_db >= RadarConfig.SNR_MIN_R_DB),
            "done_by_early_fail": done_by_early_fail,
            "low_snr_streak": int(self.low_snr_streak),
            "reward_detect_term": float(reward_details["detect_term"]),
            "reward_stealth_term": float(reward_details["stealth_term"]),
            "reward_cost_term": float(reward_details["cost_term"]),
            "reward_class_term": float(reward_details["class_term"]),
            "reward_hard_penalty": float(reward_details["hard_penalty"]),
            "reward_early_fail_penalty": float(reward_details["early_fail_penalty"]),
            "target_class_true": TargetConfig.TARGET_CLASSES[self.target_class_idx],
            "target_probs": self.target_probs.tolist(),
            "target_confidence": float(self.target_confidence),
            "target_threat": float(self.target_threat),
            "esm_detect_prob": float(self.esm_detect_prob),
        }
        return self._get_obs(), float(reward), done, truncated, info

    def render(self):
        pass
