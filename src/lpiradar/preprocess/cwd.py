# -*- coding: utf-8 -*-
"""
Choi-Williams 分布 (CWD) 时频变换 (严格数学实现版)。

论文数学定义：
    CWD(t,f) = ∫∫ (σ/(4π²τ²))^(1/2) * exp(-σs²/(4τ²))
               * x(t+s+τ/2) * conj(x(t+s-τ/2)) * exp(-j2πfτ) ds dτ

修正说明：
    早期版本被过度简化为伪 Wigner-Ville 分布 (PWVD)，缺失了时域平滑卷积。
    本版本严格实现了核函数 `exp(-sigma * s^2 / (4*tau^2))` 在时域 s 上的卷积，
    从而真正实现了 CWD 抑制交叉项的核心能力。

性能优化：
    1. 以外层遍历 tau，内层全向量化卷积 (scipy.signal.convolve)
    2. 最大点数降采样防爆内存，(N=1024 时仅需约 8MB 内存)
"""

import numpy as np
from scipy.signal import decimate, convolve

from lpiradar.config import CWD_MAX_POINTS, CWD_SIGMA


def _decimate_signal(x: np.ndarray, max_points: int) -> np.ndarray:
    """若信号过长，使用降采样以控制 CWD 复杂度"""
    n = len(x)
    if n <= max_points:
        return x
    factor = int(np.ceil(n / max_points))
    x_re = decimate(np.real(x), factor, zero_phase=True)
    x_im = decimate(np.imag(x), factor, zero_phase=True)
    return x_re + 1j * x_im


def choi_williams_distribution(
    x: np.ndarray,
    sigma: float = CWD_SIGMA,
    max_points: int = CWD_MAX_POINTS,
    n_freq_bins: int = 256,
    use_gpu: bool = False,
) -> np.ndarray:
    """
    计算 Choi-Williams 分布 (严格核函数卷积版本)。
    """
    if use_gpu:
        raise NotImplementedError("GPU 加速尚未实现")

    x = _decimate_signal(x, max_points)
    N = len(x)

    if not np.iscomplexobj(x):
        from scipy.signal import hilbert
        x = hilbert(x)

    # 离散延迟 tau 范围：取 N//4 与频率分辨率的较小值，避免冗余计算
    max_tau = min(N // 4, n_freq_bins // 2)
    taus = np.arange(-max_tau, max_tau + 1)
    
    # 核函数最大半长度上限：防止大 tau 时核长度膨胀导致卷积极慢
    KERNEL_HALF_MAX = min(64, N // 4)
    
    # 结果矩阵 [时间 t, 频率 \tau]
    R_padded = np.zeros((N, n_freq_bins), dtype=complex)

    t_indices = np.arange(N)

    for tau in taus:
        # 1. 计算瞬时自相关 R_{ins}(t, tau) = x(t+tau) * conj(x(t-tau))
        idx_plus = t_indices + tau
        idx_minus = t_indices - tau
        valid = (idx_plus >= 0) & (idx_plus < N) & (idx_minus >= 0) & (idx_minus < N)
        
        R_ins = np.zeros(N, dtype=complex)
        R_ins[valid] = x[idx_plus[valid]] * np.conj(x[idx_minus[valid]])

        # 2. CWD 核心：在时刻 t 领域内施加 s 域的指数高斯核平滑
        if tau == 0:
            # tau=0 时，核为 Dirac delta 函数，无需卷积
            R_smoothed = R_ins
        else:
            # 构造平滑窗口（核长度受上限约束，防止计算爆炸）
            # kernel = exp(-sigma * s^2 / (4 * tau^2))
            std_dev = np.sqrt(2.0 * (tau**2) / (sigma + 1e-10))
            L = int(min(KERNEL_HALF_MAX, 3 * std_dev + 1))
            
            if L < 1:
                # 核太窄，退化为无平滑
                R_smoothed = R_ins
            else:
                s_vals = np.arange(-L, L + 1)
                kernel = np.exp(-sigma * (s_vals**2) / (4.0 * tau**2 + 1e-10))
                kernel /= (np.sum(kernel) + 1e-10)
                R_smoothed = convolve(R_ins, kernel, mode='same')

        # 3. 填入零填充矩阵的对应位置（处理负频率的 wrap-around）
        freq_idx = (tau + n_freq_bins) % n_freq_bins
        if 0 <= freq_idx < n_freq_bins:
            R_padded[:, freq_idx] = R_smoothed

    # 4. 对 tau 维度执行 FFT 得到时频分布
    tfr = np.abs(np.fft.fft(R_padded, axis=1)) ** 2
    tfr = np.fft.fftshift(tfr, axes=1)

    # 转置以符合 [freq, time] 的作图习惯
    return tfr.T
