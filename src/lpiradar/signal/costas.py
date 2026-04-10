# -*- coding: utf-8 -*-
"""
Costas 跳频码信号生成器。

数学模型：
    在每个跳频子脉冲内，瞬时频率固定为 f(k) = f_j
    跳频序列由 Welch-Costas 排列确定

参数随机分布（lpi 4.pdf）：
    基频     ~ U(1/30, 1/24) * fs
    跳频数   fh ∈ {3, 4, 5, 6}
"""

import numpy as np
from .base import LPISignal


def _welch_costas_sequence(n: int) -> list:
    """
    生成长度为 n 的 Costas 序列（简化的 Welch 构造法）。

    Welch 方法：选取素数 p >= n+1，找原根 g，
    序列 a[i] = (g^i mod p) - 1，取前 n 个有效元素。
    """
    # 查找不小于 n+1 的最小素数
    def _is_prime(x):
        if x < 2:
            return False
        for d in range(2, int(x**0.5) + 1):
            if x % d == 0:
                return False
        return True

    p = n + 1
    while not _is_prime(p):
        p += 1

    # 查找素数 p 的原根
    def _primitive_root(p):
        for g in range(2, p):
            seen = set()
            val = 1
            for _ in range(1, p):
                val = (val * g) % p
                seen.add(val)
            if len(seen) == p - 1:
                return g
        return 2

    g = _primitive_root(p)
    # 生成序列
    seq = []
    val = 1
    for _ in range(n):
        val = (val * g) % p
        seq.append(val - 1)  # 映射到 0-based 索引
    return seq


class CostasSignal(LPISignal):
    """Costas 跳频码信号"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.base_freq = self.fs / 27.0   # 基频
        self.n_hops = 4                    # 跳频数
        self._update_hop_sequence()

    def _update_hop_sequence(self):
        """根据跳频数更新 Costas 跳频序列"""
        self.hop_seq = _welch_costas_sequence(self.n_hops)

    def randomize_params(self):
        """随机化 Costas 参数"""
        self.base_freq = np.random.uniform(self.fs / 30.0, self.fs / 24.0)
        self.n_hops = np.random.choice([3, 4, 5, 6])
        self._update_hop_sequence()
        # 防混叠截断
        f_max = self.base_freq * (max(self.hop_seq) + 1)
        if f_max > self.fs / 2.0:
            self.base_freq = self.fs / 2.0 / (max(self.hop_seq) + 1)

    def _get_max_freq(self) -> float:
        """最高瞬时频率 = base_freq * (最大跳频索引 + 1)"""
        return self.base_freq * (max(self.hop_seq) + 1)

    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """
        生成纯净 Costas 跳频信号。

        将脉冲等分为 n_hops 个子脉冲，每个子脉冲频率 = base_freq * (hop_seq[j]+1)。
        """
        samples_per_hop = n_samples // self.n_hops
        signal = np.zeros(n_samples, dtype=complex)

        for j in range(self.n_hops):
            start = j * samples_per_hop
            # 最后一跳吸收剩余采样点
            end = (j + 1) * samples_per_hop if j < self.n_hops - 1 else n_samples
            length = end - start
            t = np.arange(length) * self.ts
            fj = self.base_freq * (self.hop_seq[j] + 1)
            signal[start:end] = np.exp(1j * 2.0 * np.pi * fj * t)

        return signal
