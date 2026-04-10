# -*- coding: utf-8 -*-
"""
LPI 雷达与 ESM 对抗环境参数配置（含来源标注）。

引用规范：
- [SRC:SENSORS-2020-5944-T2]  Xue et al., Sensors 2020, 20(20):5944, Table 2, DOI 10.3390/s20205944
- [SRC:RADAR-ECM-2014-T1]      肖鹏等, 雷达与对抗, 2014, 表1, DOI 10.19341/j.cnki.issn.1009-0401.2014.04.003
- [ASSUMPTION]                 工程假设/调参值（非论文原值）
"""

import numpy as np


class RadarConfig:
    """雷达端参数。"""

    FC = 10e9                             # [ASSUMPTION] 10 GHz X 波段
    LAMBDA = 3e8 / FC

    G_T_DB = 30.0                         # [ASSUMPTION] 工程可行主瓣增益
    G_R_DB = 30.0                         # [ASSUMPTION]

    G_T_SIDELOBE_DB = -30.0               # [SRC:SENSORS-2020-5944-T2]

    LOSS_RADAR_DB = 5.0                   # [ASSUMPTION]

    K_BOLTZMANN = 1.38e-23
    T_0 = 290.0

    F_R_DB = 3.0                          # [ASSUMPTION]
    F_R = 10 ** (F_R_DB / 10.0)

    B_R = 100e6                           # [ASSUMPTION] 与当前处理链保持一致
    B_TX_HZ = 100e6                       # [ASSUMPTION]

    # [SRC:SENSORS-2020-5944-T2] 中 gamma_th=10 dB
    SNR_MIN_R_DB = 10.0
    SNR_MIN_R = 10 ** (SNR_MIN_R_DB / 10.0)

    DELTA_R = K_BOLTZMANN * T_0 * F_R * B_R * SNR_MIN_R

    P_CW_MIN_W = 1.0                      # [ASSUMPTION]
    P_CW_MAX_W = 1000.0                   # [SRC:SENSORS-2020-5944-T2]
    # [ASSUMPTION] 动作输出与理论需求功率的比例范围
    P_REL_MIN = 0.5
    P_REL_MAX = 2.0

    # [SRC:SENSORS-2020-5944-T2] Tmax=0.1s, Tmin~Tr
    T_DWELL_MIN_S = 1e-3                  # [ASSUMPTION] 训练稳定性
    T_DWELL_MAX_S = 0.1

    @staticmethod
    def power_from_action(norm_action: float) -> float:
        """[-1,1] -> [Pmin,Pmax] (log scale)."""
        a = float(np.clip(norm_action, -1.0, 1.0))
        log_min = np.log10(RadarConfig.P_CW_MIN_W)
        log_max = np.log10(RadarConfig.P_CW_MAX_W)
        p_log = (a + 1.0) * 0.5 * (log_max - log_min) + log_min
        return float(10 ** p_log)

    @staticmethod
    def dwell_from_action(norm_action: float) -> float:
        """[-1,1] -> [Tmin,Tmax] (linear scale)."""
        a = float(np.clip(norm_action, -1.0, 1.0))
        return float(
            (a + 1.0) * 0.5 * (RadarConfig.T_DWELL_MAX_S - RadarConfig.T_DWELL_MIN_S)
            + RadarConfig.T_DWELL_MIN_S
        )

    @staticmethod
    def required_power_for_snr(
        distance_m: float,
        rcs_m2: float,
        t_dwell_s: float,
        snr_target_db: float,
    ) -> float:
        """反解满足探测门限所需功率（W）。"""
        dist = max(float(distance_m), 1.0)
        rcs = max(float(rcs_m2), 1e-8)
        dwell = max(float(t_dwell_s), 1e-8)

        gp_linear = RadarConfig.B_TX_HZ * dwell
        gp_linear = max(gp_linear, 1e-8)

        noise_floor_db = 10.0 * np.log10(
            RadarConfig.K_BOLTZMANN * RadarConfig.T_0 * RadarConfig.B_R * RadarConfig.F_R
        )

        # snr = 10log10(P) + K => 10log10(P_req) = snr_target - K
        k_db = (
            RadarConfig.G_T_DB
            + RadarConfig.G_R_DB
            + 20.0 * np.log10(RadarConfig.LAMBDA)
            + 10.0 * np.log10(rcs)
            - 10.0 * np.log10((4.0 * np.pi) ** 3)
            - 40.0 * np.log10(dist)
            - RadarConfig.LOSS_RADAR_DB
            - noise_floor_db
            + 10.0 * np.log10(gp_linear)
        )

        p_req_db = float(snr_target_db) - k_db
        p_req_w = 10.0 ** (p_req_db / 10.0)
        return float(np.clip(p_req_w, RadarConfig.P_CW_MIN_W, RadarConfig.P_CW_MAX_W))

    @staticmethod
    def power_from_relative_action(norm_action: float, required_power_w: float) -> float:
        """
        [-1,1] -> [P_REL_MIN,P_REL_MAX]（log scale）后乘以需求功率。
        """
        a = float(np.clip(norm_action, -1.0, 1.0))
        log_rel_min = np.log10(RadarConfig.P_REL_MIN)
        log_rel_max = np.log10(RadarConfig.P_REL_MAX)
        rel_log = (a + 1.0) * 0.5 * (log_rel_max - log_rel_min) + log_rel_min
        rel = 10.0 ** rel_log
        p = float(required_power_w) * rel
        return float(np.clip(p, RadarConfig.P_CW_MIN_W, RadarConfig.P_CW_MAX_W))


class ESMConfig:
    """ESM 截获接收机参数。"""

    G_I_DB = 10.0                         # [ASSUMPTION]

    LOSS_ESM_DB = 3.0                     # [ASSUMPTION]

    F_I_DB = 4.0                          # [ASSUMPTION]
    F_I = 10 ** (F_I_DB / 10.0)

    B_I = 500e6                           # [ASSUMPTION]

    # [ASSUMPTION] LPI 复杂体制下，ESM确认门限高于纯检测门限
    SNR_MIN_I_DB = 20.0

    # [ASSUMPTION] ESM 处于主瓣概率
    ESM_MAIN_LOBE_PROB = 0.2

    # [ASSUMPTION] 波形抗截获修正（dB），长度与 Discrete(12) 对齐
    WAVEFORM_STEALTH_BONUS_DB = np.array(
        [0.0, 0.4, 0.2, 0.8, 1.0, 1.2, 1.4, 1.4, 1.6, 1.6, 1.8, 2.0],
        dtype=np.float32,
    )


class TargetConfig:
    """目标状态参数。"""

    TARGET_CLASSES = ["missile", "uav", "aircraft", "surface"]
    TARGET_CLASS_THREAT = np.array([1.0, 0.6, 0.8, 0.4], dtype=np.float32)
    TARGET_CLASS_RCS_MEAN_M2 = np.array([0.2, 1.0, 5.0, 10.0], dtype=np.float32)

    RCS_TYPES = [0.1, 1.0, 5.0, 10.0]     # [ASSUMPTION] 地基场景常见量级

    RCS_MIN = 0.1
    RCS_MAX = 50.0

    DISTANCE_MIN = 10e3
    DISTANCE_MAX = 150e3                  # [ASSUMPTION] 与功率上限形成可达集

    DISTANCE_CLOSURE_PER_STEP_M = 500.0   # [ASSUMPTION]


class RLWeights:
    """奖励权重。"""

    # 提升探测达标优先级，降低能耗项权重，缓解训练初期坍缩。
    W_DETECT = 2.2
    W_STEALTH = 1.0
    W_COST = 0.3
    W_CLASS = 1.0
    HARD_ALPHA_THRESHOLD = 2.0
    HARD_ALPHA_PENALTY = -8.0

    @staticmethod
    def calculate_reward_details(
        snr_actual_db,
        snr_min_r_db,
        alpha_factor,
        power_used_w,
        target_confidence=0.5,
        target_threat=0.5,
        esm_detect_prob=0.5,
    ):
        # 探测项：鼓励贴阈值，不鼓励长期高于阈值太多
        if snr_actual_db < snr_min_r_db:
            r_detect = -3.0 * (snr_min_r_db - snr_actual_db)
        else:
            snr_overflow = snr_actual_db - snr_min_r_db
            r_detect = 6.0 - 0.25 * snr_overflow

        # 隐身项
        if alpha_factor <= 1.0:
            r_stealth = 6.0 * (1.0 - alpha_factor)
        else:
            r_stealth = -15.0 * np.log10(alpha_factor + 1e-8)

        # 成本项：按对数功率归一化
        p_db = 10.0 * np.log10(max(power_used_w, RadarConfig.P_CW_MIN_W))
        pmin_db = 10.0 * np.log10(RadarConfig.P_CW_MIN_W)
        pmax_db = 10.0 * np.log10(RadarConfig.P_CW_MAX_W)
        r_cost = -((p_db - pmin_db) / (pmax_db - pmin_db + 1e-8))

        # 识别项：探测达标时鼓励高置信度目标识别；未达标时对高威胁目标加重惩罚
        conf = float(np.clip(target_confidence, 0.0, 1.0))
        threat = float(np.clip(target_threat, 0.0, 1.0))
        esm_p = float(np.clip(esm_detect_prob, 0.0, 1.0))
        if snr_actual_db >= snr_min_r_db:
            r_class = 4.0 * conf * threat
        else:
            r_class = -2.0 * threat * (1.0 - conf)
        # ESM高检测概率时，对识别收益做折减。
        r_class *= (1.0 - 0.6 * esm_p)

        total_reward = (
            RLWeights.W_DETECT * r_detect
            + RLWeights.W_STEALTH * r_stealth
            + RLWeights.W_COST * r_cost
            + RLWeights.W_CLASS * r_class
        )

        # 硬违规附加惩罚
        hard_penalty = RLWeights.HARD_ALPHA_PENALTY if alpha_factor > RLWeights.HARD_ALPHA_THRESHOLD else 0.0
        total_reward += hard_penalty

        return {
            "detect_term": float(RLWeights.W_DETECT * r_detect),
            "stealth_term": float(RLWeights.W_STEALTH * r_stealth),
            "cost_term": float(RLWeights.W_COST * r_cost),
            "class_term": float(RLWeights.W_CLASS * r_class),
            "hard_penalty": float(hard_penalty),
            "total": float(total_reward),
        }

    @staticmethod
    def calculate_reward(snr_actual_db, snr_min_r_db, alpha_factor, power_used_w):
        details = RLWeights.calculate_reward_details(
            snr_actual_db, snr_min_r_db, alpha_factor, power_used_w
        )
        return float(details["total"])


class RLConfig:
    """强化学习超参数。"""

    LEARNING_RATE = 3e-4
    GAMMA = 0.99
    EPS_CLIP = 0.2
    K_EPOCHS = 10
    UPDATE_TIMESTEP = 2048
    GAE_LAMBDA = 0.93
    ENTROPY_COEF = 0.0015
    VALUE_COEF = 0.7
    MINIBATCH_SIZE = 512
    REWARD_CLIP_LOW = -40.0
    REWARD_CLIP_HIGH = 15.0
    MAX_EPISODES = 600
    MAX_STEPS = 120
    # [dist, rcs, esm, snr, step, last_p, last_t, target_conf, target_threat, esm_detect_prob]
    STATE_DIM = 10
    # 严重探测失败早停，减少无效长回合对训练造成的高方差噪声。
    EARLY_FAIL_MARGIN_DB = 3.0
    EARLY_FAIL_STREAK = 5
    EARLY_FAIL_PENALTY = -40.0
