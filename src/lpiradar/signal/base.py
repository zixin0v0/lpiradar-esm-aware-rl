# -*- coding: utf-8 -*-
"""
LPI 信号基类：统一加噪、防混叠校验和参数随机化接口。

物理建模要点：
- 加性噪声为严格的复高斯白噪声 w(k) ~ CN(0, sigma^2)
- SNR 基于纯净信号平均功率 Ps 推导噪声方差
- 所有子类必须通过奈奎斯特防混叠校验
"""

import numpy as np
from abc import ABC, abstractmethod

from lpiradar.config import FS


class LPISignal(ABC):
    """
    LPI 信号生成基类。

    子类需实现：
        - _generate_clean(n_samples) -> np.ndarray  : 生成纯净复信号
        - randomize_params()                          : 随机化信号参数
        - _get_max_freq() -> float                    : 返回信号最高瞬时频率
    """

    def __init__(self, fs: float = FS, tau_pw: float = 10e-6):
        """
        参数：
            fs     : 采样频率 (Hz)
            tau_pw : 脉冲宽度 (s)
        """
        self.fs = fs
        self.ts = 1.0 / fs
        self.tau_pw = tau_pw
        # 单脉冲采样点数
        self.n_samples = int(self.tau_pw * self.fs)

    # ----------------------------------------------------------
    # 对外接口
    # ----------------------------------------------------------
    def generate(self, snr_db: float) -> np.ndarray:
        """
        生成带噪 LPI 信号。

        参数：
            snr_db : 信噪比 (dB)
        返回：
            y(k) = s(k) + w(k)，复数序列 np.ndarray
        """
        # 1. 防混叠校验
        self.validate_bandwidth()

        # 2. 生成纯净复信号
        s = self._generate_clean(self.n_samples)

        # 3. 添加复高斯白噪声
        y = self._add_complex_awgn(s, snr_db)
        return y

    def validate_bandwidth(self):
        """
        奈奎斯特防混叠校验：确保信号最高瞬时频率 f_max <= fs/2。
        违规时抛出 ValueError。
        """
        f_max = self._get_max_freq()
        nyquist = self.fs / 2.0
        if f_max > nyquist:
            raise ValueError(
                f"防混叠校验失败：f_max={f_max/1e6:.2f} MHz 超过 "
                f"奈奎斯特频率 {nyquist/1e6:.2f} MHz。"
                f"请调整信号参数使 f_max <= fs/2。"
            )

    # ----------------------------------------------------------
    # 复高斯白噪声建模
    # ----------------------------------------------------------
    @staticmethod
    def _add_complex_awgn(s: np.ndarray, snr_db: float) -> np.ndarray:
        """
        添加复高斯白噪声 w(k) ~ CN(0, sigma^2)。

        计算流程：
            1. 纯净信号平均功率  Ps = (1/N) * sum(|s(k)|^2)
            2. 噪声方差          sigma^2 = Ps / 10^(SNR/10)
            3. 实部虚部独立采样   re,im ~ N(0, sigma^2/2)

        参数：
            s      : 纯净复信号
            snr_db : 期望信噪比 (dB)
        返回：
            y = s + w
        """
        # 信号平均功率
        ps = np.mean(np.abs(s) ** 2)
        # 由 SNR 推导噪声方差
        snr_linear = 10.0 ** (snr_db / 10.0)
        sigma_sq = ps / snr_linear
        # 复高斯白噪声：实部虚部各 N(0, sigma^2/2)
        noise_re = np.random.normal(0, np.sqrt(sigma_sq / 2.0), len(s))
        noise_im = np.random.normal(0, np.sqrt(sigma_sq / 2.0), len(s))
        w = noise_re + 1j * noise_im
        return s + w

    # ----------------------------------------------------------
    # 子类必须实现的抽象方法
    # ----------------------------------------------------------
    @abstractmethod
    def _generate_clean(self, n_samples: int) -> np.ndarray:
        """生成纯净复信号（无噪声），子类实现具体调制逻辑。"""
        ...

    @abstractmethod
    def randomize_params(self):
        """随机化信号参数（频率、带宽、码长等），子类按各自分布采样。"""
        ...

    @abstractmethod
    def _get_max_freq(self) -> float:
        """返回当前参数下信号的最高瞬时频率 (Hz)。"""
        ...
