# -*- coding: utf-8 -*-
"""
多时码信号生成器：T1, T2, T3, T4。

数学模型（lpi 5.pdf）：
    所有多时码的瞬时频率为常数，通过量化相位偏移 φ(k) 实现调制。
    相位偏移涉及 floor、mod 等量化运算，模拟多时码的阶梯相位特性。

    - T1: φ(k) = (2π/Nps) * floor((Nps/(2π)) * mod((2π/Nps) *
            floor(Nsi*(k*Ts - j*tau_pw) * Nps / (j*Nps*tau_pw)), 2π))
    - T2: 类似 T1，但含二次频率调制项
    - T3: φ(k) = (2π/Nps) * floor((Nps/(2π)) * mod((2π/Nps) *
            floor(Nps*B*(k*Ts)^2 / (2*tau_pw)), 2π))
    - T4: 类似 T3，附加线性频率偏移

参数随机分布（lpi 4.pdf）：
    分段数 k ∈ {4, 5, 6}
"""

import numpy as np
from .base import LPISignal


class _PolytimeBase(LPISignal):
    """多时码共享基类"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.n_segments = 5     # 分段数
        self.fc = self.fs / 5.5  # 载波频率
        self.Nps = 8             # 相位量化级数
        self.B = self.fs / 18.0  # 带宽（T3/T4 使用）

    def randomize_params(self):
        """随机化多时码参数"""
        self.n_segments = int(np.random.choice([4, 5, 6]))
        self.fc = np.random.uniform(self.fs / 6.0, self.fs / 5.0)
        self.Nps = int(np.random.choice([4, 6, 8]))
        self.B = np.random.uniform(self.fs / 20.0, self.fs / 16.0)
        # 防混叠
        if self.fc + self.B > self.fs / 2.0:
            self.B = self.fs / 2.0 - self.fc

    def _get_max_freq(self) -> float:
        """多时码最高频率 = fc + B（T3/T4 含chirp分量）或 fc"""
        return max(self.fc, self.fc + self.B)


class T1Signal(_PolytimeBase):
    """T1 多时码"""

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        T1 码相位 (严格还原 lpi 5.pdf 连续量化方程，无分段简化)：
        φ(k) = (2π/Nps) * floor((Nps/(2π)) *
                mod((2π/Nps) * floor(Nsi*(k*Ts) * Nps/(Nps*τ)), 2π))
        """
        Nps = self.Nps
        Nsi = n_samples
        t = np.arange(n_samples) * self.ts
        
        # 内部运算对应: floor(Nsi * t * Nps / (Nps * tau_pw))
        inner_term = np.floor(Nsi * t / self.tau_pw)
        # 取模前的量化: (2π / Nps) * inner_term
        quantized_term = (2.0 * np.pi / Nps) * inner_term
        # 对 2π 取模
        mod_term = np.mod(quantized_term, 2.0 * np.pi)
        # 外层量化
        phi = (2.0 * np.pi / Nps) * np.floor((Nps / (2.0 * np.pi)) * mod_term)
        
        signal = np.exp(1j * (2.0 * np.pi * self.fc * t + phi))
        return signal


class T2Signal(_PolytimeBase):
    """T2 多时码"""

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        T2 码相位 (连续二次调频量化项)
        """
        Nps = self.Nps
        Nsi = n_samples
        t = np.arange(n_samples) * self.ts
        
        # 对应文献二次项结构
        quad_term = t * (2 - self.n_segments + 1) / (2.0 * self.tau_pw + 1e-30)
        inner_term = np.floor(Nsi * t * quad_term * Nps / (self.tau_pw + 1e-30))
        quantized_term = (2.0 * np.pi / Nps) * inner_term
        mod_term = np.mod(quantized_term, 2.0 * np.pi)
        phi = (2.0 * np.pi / Nps) * np.floor((Nps / (2.0 * np.pi)) * mod_term)
        
        signal = np.exp(1j * (2.0 * np.pi * self.fc * t + phi))
        return signal


class T3Signal(_PolytimeBase):
    """T3 多时码"""

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        T3 码相位 (严格还原文献结构)：
        φ(k) = (2π/Nps) * floor((Nps/(2π)) *
                mod((2π/Nps) * floor(Nps*B*(k*Ts)^2 / (2*τ)), 2π))
        """
        Nps = self.Nps
        t = np.arange(n_samples) * self.ts

        inner_term = np.floor(Nps * self.B * (t ** 2) / (2.0 * self.tau_pw))
        quantized_term = (2.0 * np.pi / Nps) * inner_term
        mod_term = np.mod(quantized_term, 2.0 * np.pi)
        phi = (2.0 * np.pi / Nps) * np.floor((Nps / (2.0 * np.pi)) * mod_term)

        signal = np.exp(1j * (2.0 * np.pi * self.fc * t + phi))
        return signal


class T4Signal(_PolytimeBase):
    """T4 多时码"""

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        T4 码相位 (附加线性频率偏移)：
        """
        Nps = self.Nps
        t = np.arange(n_samples) * self.ts

        chirp_term = Nps * self.B * (t ** 2) / (2.0 * self.tau_pw)
        linear_term = Nps * self.fc * t / 2.0
        inner_term = np.floor(chirp_term - linear_term)
        
        quantized_term = (2.0 * np.pi / Nps) * inner_term
        mod_term = np.mod(quantized_term, 2.0 * np.pi)
        phi = (2.0 * np.pi / Nps) * np.floor((Nps / (2.0 * np.pi)) * mod_term)

        signal = np.exp(1j * (2.0 * np.pi * self.fc * t + phi))
        return signal
