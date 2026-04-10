# -*- coding: utf-8 -*-
"""
BPSK 二相移键控信号生成器。

数学模型：
    s(k) = exp(j * (2π * fc * k*Ts + φ_code(k)))
    其中 φ_code(k) ∈ {0, π}，由 Barker 码序列控制。

参数随机分布（lpi 4.pdf）：
    码长 Nc ∈ {7, 11, 13}（Barker 码）
    载波频率 fc ~ U(1/6, 1/5) * fs
"""

import numpy as np
from .base import LPISignal

# Barker 码序列（经典码表）
BARKER_CODES = {
    7:  [+1, +1, +1, -1, -1, +1, -1],
    11: [+1, +1, +1, -1, -1, -1, +1, -1, -1, +1, -1],
    13: [+1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, -1, +1],
}


class BPSKSignal(LPISignal):
    """BPSK 二相移键控信号"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fc = self.fs / 5.5       # 载波频率
        self.code_length = 13          # Barker 码长
        self.barker_code = BARKER_CODES[13]

    def randomize_params(self):
        """随机化 BPSK 参数"""
        self.fc = np.random.uniform(self.fs / 6.0, self.fs / 5.0)
        self.code_length = int(np.random.choice([7, 11, 13]))
        self.barker_code = BARKER_CODES[self.code_length]

    def _get_max_freq(self) -> float:
        """BPSK 最高频率 = 载波频率"""
        return self.fc

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        生成纯净 BPSK 复信号。

        将脉冲等分为 code_length 个码元，
        每个码元内 φ = 0（码 +1）或 π（码 -1）。
        """
        samples_per_chip = n_samples // self.code_length
        signal = np.zeros(n_samples, dtype=complex)

        for c_idx, code_val in enumerate(self.barker_code):
            start = c_idx * samples_per_chip
            end = (c_idx + 1) * samples_per_chip if c_idx < self.code_length - 1 else n_samples
            length = end - start
            t = np.arange(length) * self.ts
            # 码值 +1 -> φ=0, 码值 -1 -> φ=π
            phase_shift = 0.0 if code_val == 1 else np.pi
            signal[start:end] = np.exp(
                1j * (2.0 * np.pi * self.fc * t + phase_shift)
            )

        return signal
