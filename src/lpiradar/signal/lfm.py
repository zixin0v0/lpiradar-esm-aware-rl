# -*- coding: utf-8 -*-
"""
线性调频 (LFM) 信号生成器。

数学模型：
    瞬时频率  f(k) = f0 + B * (k * Ts) / tau_pw
    相位偏移  phi(k) = 常数（通常为 0）
    信号      s(k) = exp(j * 2π * integral(f(t)dt))
            = exp(j * 2π * (f0 * k*Ts + 0.5 * B/tau_pw * (k*Ts)^2))

参数随机分布（lpi 4.pdf）：
    f0 ~ U(1/6, 1/5) * fs
    B  ~ U(1/20, 1/16) * fs
"""

import numpy as np
from .base import LPISignal


class LFMSignal(LPISignal):
    """线性调频 (Linear Frequency Modulation) 信号"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 默认参数
        self.f0 = self.fs / 5.5  # 初始频率
        self.B = self.fs / 18.0  # 带宽

    def randomize_params(self):
        """随机化 LFM 参数：f0 ~ U(fs/6, fs/5), B ~ U(fs/20, fs/16)"""
        self.f0 = np.random.uniform(self.fs / 6.0, self.fs / 5.0)
        self.B = np.random.uniform(self.fs / 20.0, self.fs / 16.0)
        # 防混叠截断：确保 f0 + B <= fs/2
        f_max = self.f0 + self.B
        if f_max > self.fs / 2.0:
            self.B = self.fs / 2.0 - self.f0

    def _get_max_freq(self) -> float:
        """LFM 最高瞬时频率 = f0 + B"""
        return self.f0 + self.B

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        生成纯净 LFM 复信号。

        严格遵照文献定义：
        f(k) = f0 + B * t / tau_pw
        theta(k) = 2π * f(k) * t 
                 = 2π * (f0 * t + B / tau_pw * t^2)
        注：这里没有物理上的 0.5 积分系数，完全遵照文献数学表达式。
        """
        t = np.arange(n_samples) * self.ts
        mu = self.B / self.tau_pw  # 调频斜率
        # 修正相位公式：根据 f(t) = f0 + mu*t 积分得到 phi(t) = 2pi * (f0*t + 0.5*mu*t^2)
        phase = 2.0 * np.pi * (self.f0 * t + 0.5 * mu * t ** 2)
        return np.exp(1j * phase)
