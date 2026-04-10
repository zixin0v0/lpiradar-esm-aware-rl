# -*- coding: utf-8 -*-
"""
预处理管线：CWD 时频变换 → 图像处理 → 二值化。

按 lpi 7.pdf 的 5 步流程处理：
    1. [可选] 短时自相关 (STAFI) 前置增强
    2. Choi-Williams 分布时频变换
    3. 图像裁剪 + 灰度化
    4. 维纳滤波
    5. 双三次插值缩放至 224×224
    6. 二值化（OTSU + fallback）
"""

import numpy as np
from scipy.signal import wiener
import cv2

from lpiradar.config import TF_IMAGE_SIZE, OTSU_FALLBACK_QUANTILE
from lpiradar.preprocess.cwd import choi_williams_distribution


def short_time_autocorrelation(x: np.ndarray, frame_len: int = 64,
                                hop_len: int = 32) -> np.ndarray:
    """
    短时自相关 (STAFI) 预处理：增强低 SNR 下的信号特征。

    对信号进行分帧，每帧计算自相关函数，拼接为 2D 矩阵。

    参数：
        x         : 输入复信号 (1D)
        frame_len : 帧长
        hop_len   : 帧移
    返回：
        stafi : 自相关矩阵 shape=(frame_len, n_frames)
    """
    n = len(x)
    n_frames = max(1, (n - frame_len) // hop_len + 1)
    stafi = np.zeros((frame_len, n_frames))

    for i in range(n_frames):
        start = i * hop_len
        frame = x[start:start + frame_len]
        # 自相关（归一化）
        autocorr = np.correlate(frame, frame, mode='full')
        # 取正延迟部分
        autocorr = np.abs(autocorr[frame_len - 1:])
        max_val = np.max(np.abs(autocorr))
        if max_val > 0:
            autocorr = autocorr / max_val
        stafi[:, i] = autocorr

    return stafi


def _normalize_to_uint8(matrix: np.ndarray) -> np.ndarray:
    """将浮点矩阵归一化到 [0, 255] 并转为 uint8"""
    mat = matrix.astype(float)
    min_val = mat.min()
    max_val = mat.max()
    if max_val - min_val < 1e-10:
        return np.zeros_like(mat, dtype=np.uint8)
    mat = (mat - min_val) / (max_val - min_val) * 255.0
    return mat.astype(np.uint8)


def _robust_binarize(image: np.ndarray, fallback_quantile: float = OTSU_FALLBACK_QUANTILE) -> np.ndarray:
    """
    鲁棒二值化：OTSU + fallback 机制。

    在极低 SNR（如 -14dB）下，OTSU 可能将噪声识别为前景。
    若 OTSU 阈值异常（接近 0 或 255），回退到基于像素分布百分位的经验阈值。

    参数：
        image             : 灰度图像 (uint8)
        fallback_quantile : 回退阈值百分位
    返回：
        binary : 二值化图像 (uint8, 0 或 255)
    """
    # 尝试 OTSU
    otsu_thresh, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 检查 OTSU 是否失效：阈值过低或过高表示噪声主导
    if otsu_thresh < 10 or otsu_thresh > 245:
        # 回退：使用能量先验的百分位阈值
        fallback_thresh = np.percentile(image, fallback_quantile * 100)
        fallback_thresh = max(10, min(245, fallback_thresh))  # 安全钳位
        _, binary = cv2.threshold(image, int(fallback_thresh), 255, cv2.THRESH_BINARY)

    return binary


def preprocess_pipeline(
    signal: np.ndarray,
    output_size: int = TF_IMAGE_SIZE,
    use_autocorr: bool = False,
    cwd_sigma: float = 1.0,
    cwd_max_points: int = 1024,
    n_freq_bins: int = 256,
    wiener_size: int = 5,
    crop_margin: float = 0.1,
) -> np.ndarray:
    """
    完整预处理管线：1D 复信号 → 224×224 二值化时频图像。

    参数：
        signal        : 输入复信号 (1D)
        output_size   : 输出图像尺寸（正方形）
        use_autocorr  : 是否启用短时自相关 (STAFI) 前置处理
        cwd_sigma     : CWD 核函数衰减因子
        cwd_max_points: CWD 最大处理采样点数
        n_freq_bins   : CWD 频率轴分辨率
        wiener_size   : 维纳滤波核大小
        crop_margin   : 边缘裁剪比例
    返回：
        binary_image : shape=(output_size, output_size)，uint8 二值化图像
    """
    # Step 0 [可选]: 短时自相关前置增强（lpi 5.pdf 多特征融合预留）
    if use_autocorr:
        tf_matrix = short_time_autocorrelation(signal)
    else:
        # Step 1: CWD 时频变换
        tf_matrix = choi_williams_distribution(
            signal,
            sigma=cwd_sigma,
            max_points=cwd_max_points,
            n_freq_bins=n_freq_bins,
        )

    # Step 2: 灰度化（归一化到 uint8）
    gray = _normalize_to_uint8(tf_matrix)

    # Step 3: 图像裁剪 — 去除边缘无用区域
    h, w = gray.shape
    margin_h = int(h * crop_margin)
    margin_w = int(w * crop_margin)
    # 确保裁剪后仍有有效区域
    if margin_h * 2 < h and margin_w * 2 < w:
        gray = gray[margin_h:h - margin_h, margin_w:w - margin_w]

    # Step 4: 维纳滤波降噪（屏蔽局部方差为 0 导致的除零警告）
    gray_float = gray.astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        gray_filtered = wiener(gray_float, mysize=wiener_size)
    # 将 NaN 替换为 0，再钳位回 [0, 255]
    gray_filtered = np.nan_to_num(gray_filtered, nan=0.0)
    gray_filtered = np.clip(gray_filtered, 0, 255).astype(np.uint8)

    # Step 5: 双三次插值缩放至 output_size × output_size
    resized = cv2.resize(
        gray_filtered,
        (output_size, output_size),
        interpolation=cv2.INTER_CUBIC,
    )

    # Step 6: 鲁棒二值化（OTSU + fallback）
    binary_image = _robust_binarize(resized)

    return binary_image
