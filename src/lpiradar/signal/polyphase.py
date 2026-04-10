# -*- coding: utf-8 -*-
"""
多相码信号生成器：Frank, P1, P2, P3, P4。

数学模型（lpi 5.pdf）：
    所有多相码的瞬时频率为常数（载波 fc），通过相位偏移 φ(k) 实现调制。
    - Frank :  φ(k) = (2π/M) * (i-1) * (j-1)
    - P1    :  φ(k) = -(π/M) * [M-(2j-1)] * [(j-1)*M+(i-1)]
    - P2    :  φ(k) = -(π/(2M)) * (2i-1-M) * (2j-1-M)
    - P3    :  φ(k) = (π/ρ) * (i-1)^2
    - P4    :  φ(k) = (π/ρ) * (i-1)^2 - π*(i-1)

    其中 M = Ncc（相位码周期数的平方根 or 阶数），
    ρ = M^2 为码元总数。
    i, j 为行列索引（1-based）。

参数随机分布（lpi 4.pdf）：
    fc  ~ U(1/6, 1/5) * fs
    Ncc ∈ {3, 4, 5}
"""

import numpy as np
from .base import LPISignal


class _PolyphaseBase(LPISignal):
    """多相码共享基类"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fc = self.fs / 5.5     # 载波频率
        self.Ncc = 4                # 相位码周期数（阶数 M）

    def randomize_params(self):
        """随机化多相码参数"""
        self.fc = np.random.uniform(self.fs / 6.0, self.fs / 5.0)
        self.Ncc = int(np.random.choice([3, 4, 5]))

    def _get_max_freq(self) -> float:
        """多相码最高频率 = 载波频率"""
        return self.fc

    def _compute_phase_codes(self, M: int) -> np.ndarray:
        """
        子类实现：返回长度为 M*M 的相位码序列。
        """
        raise NotImplementedError

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        生成纯净多相码复信号。

        将 n_samples 等分为 M^2 个码元，每个码元内频率为 fc，
        相位偏移由 _compute_phase_codes() 给出。
        """
        M = self.Ncc
        total_codes = M * M
        phase_codes = self._compute_phase_codes(M)

        # 每个码元的采样点数
        samples_per_code = n_samples // total_codes
        if samples_per_code < 1:
            samples_per_code = 1

        signal = np.zeros(n_samples, dtype=complex)
        for idx in range(total_codes):
            start = idx * samples_per_code
            end = (idx + 1) * samples_per_code if idx < total_codes - 1 else n_samples
            length = end - start
            t = np.arange(length) * self.ts
            signal[start:end] = np.exp(
                1j * (2.0 * np.pi * self.fc * t + phase_codes[idx])
            )
        return signal


class FrankSignal(_PolyphaseBase):
    """Frank 多相码"""

    def _compute_phase_codes(self, M: int) -> np.ndarray:
        """Frank: φ = (2π/M) * (i-1) * (j-1)"""
        codes = np.zeros(M * M)
        for idx in range(M * M):
            i = idx // M + 1   # 行索引 (1-based)
            j = idx % M + 1    # 列索引 (1-based)
            codes[idx] = (2.0 * np.pi / M) * (i - 1) * (j - 1)
        return codes


class P1Signal(_PolyphaseBase):
    """P1 多相码"""

    def _compute_phase_codes(self, M: int) -> np.ndarray:
        """P1: φ = -(π/M) * [M-(2j-1)] * [(j-1)*M+(i-1)]"""
        codes = np.zeros(M * M)
        for idx in range(M * M):
            i = idx // M + 1
            j = idx % M + 1
            codes[idx] = -(np.pi / M) * (M - (2 * j - 1)) * ((j - 1) * M + (i - 1))
        return codes


class P2Signal(_PolyphaseBase):
    """P2 多相码（M 须为偶数，若为奇数则自动加 1）"""

    def randomize_params(self):
        """P2 需要偶数阶"""
        super().randomize_params()
        if self.Ncc % 2 != 0:
            self.Ncc += 1  # 确保 M 为偶数

    def _compute_phase_codes(self, M: int) -> np.ndarray:
        """P2: φ = -(π/(2M)) * (2i-1-M) * (2j-1-M)"""
        codes = np.zeros(M * M)
        for idx in range(M * M):
            i = idx // M + 1
            j = idx % M + 1
            codes[idx] = -(np.pi / (2.0 * M)) * (2 * i - 1 - M) * (2 * j - 1 - M)
        return codes


class P3Signal(_PolyphaseBase):
    """P3 多相码"""

    def _compute_phase_codes(self, M: int) -> np.ndarray:
        """P3: φ = (π/ρ) * (i-1)^2，其中 ρ = M^2"""
        rho = M * M
        codes = np.zeros(rho)
        for idx in range(rho):
            i = idx + 1  # P3 按线性序列索引
            codes[idx] = (np.pi / rho) * (i - 1) ** 2
        return codes


class P4Signal(_PolyphaseBase):
    """P4 多相码"""

    def _compute_phase_codes(self, M: int) -> np.ndarray:
        """P4: φ = (π/ρ) * (i-1)^2 - π*(i-1)，其中 ρ = M^2"""
        rho = M * M
        codes = np.zeros(rho)
        for idx in range(rho):
            i = idx + 1
            codes[idx] = (np.pi / rho) * (i - 1) ** 2 - np.pi * (i - 1)
        return codes
