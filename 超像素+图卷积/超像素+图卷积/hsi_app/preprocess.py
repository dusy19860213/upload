"""图像/立方体预处理：列向去条纹、RGB 椒盐滤波、合成伪彩后逐通道 Richardson–Lucy（空域）去卷积。"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from hsi_app import deconvolution


def destripe_columns_median(cube: np.ndarray) -> np.ndarray:
    """各波段：(H,W) 每列减该列在行方向的中位数，再整体加回图层均值以保持亮度量级。"""
    x = np.asarray(cube, dtype=np.float32, order="C")
    if x.ndim != 3:
        raise ValueError(f"立方体应为 (H,W,B)，got {x.shape}")
    out = np.empty_like(x)
    for k in range(x.shape[2]):
        plane = x[:, :, k]
        col_med = np.median(plane, axis=0, keepdims=True)
        mu = float(np.mean(plane))
        out[:, :, k] = plane - col_med + mu
    return out


def median_salt_pepper(rgb: np.ndarray, size: int = 3) -> np.ndarray:
    """RGB 各通道进行中值滤波，抑制孤立椒盐点。"""
    img = np.asarray(rgb, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] < 3:
        return img.astype(np.float64)
    filt = tuple(max(3, size | 1) if i < 2 else 1 for i in range(img.ndim))
    return ndimage.median_filter(img, size=filt)


def rl_deblur_rgb(
    rgb: np.ndarray,
    psf_size: int = 15,
    psf_sigma: float = 2.0,
    num_iter: int = 12,
    **_kwargs,
) -> np.ndarray:
    """对合成伪彩 RGB 浮点阵列（stretch 前的连续域幅值，通常约 0–255）逐通道 Richardson–Lucy。

    uint8 先被量化为离散台阶，再在频域上做病态反演易产生对称块伪影；故应在浮点上做空域 RL。
    """
    img = np.asarray(rgb, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"RGB 应为 (H,W,≥3)，got {img.shape}")
    out = np.empty_like(img)
    for c in range(3):
        out[:, :, c] = deconvolution.richardson_lucy_2d(
            img[:, :, c],
            psf_sigma=float(psf_sigma),
            psf_size=int(psf_size),
            num_iter=int(num_iter),
        )
    return out


def normalize_hs_node_spectra(
    X: np.ndarray,
    mode: str | None,
    *,
    eps: float = 1e-8,
) -> np.ndarray:
    """对 GCN 节点均值谱矩阵 ``(N, B)`` 做谱形相关预处理，减弱整条谱**整体强度缩放**对分类的影响。

    应在「按波段 z-score（训练集 μ/σ）」**之前**对原始节点特征调用；训练与鉴别必须使用相同 ``mode``。

    Parameters
    ----------
    mode
        - ``none`` / 空：不处理
        - ``snv``：每条谱沿波段 SNV，抑制照明/散射引起的水平差
        - ``l2``：每条谱 L2 归一，幅值无关
        - ``area``：每条谱除以非负和（近似相对谱形）

    若类间判别主要依赖**绝对反射强度**而非形状，SNV/L2/area 会削弱该线索，可与二值门控等强度策略分工使用。
    """
    m = (mode or "none").strip().lower()
    if m in ("none", "", "off", "raw"):
        return np.asarray(X, dtype=np.float32)
    Z = np.asarray(X, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError(f"节点谱应为 (N,B)，got {Z.shape}")
    e = float(max(eps, 1e-12))
    if m == "snv":
        mu = Z.mean(axis=1, keepdims=True)
        sd = Z.std(axis=1, keepdims=True)
        out = (Z - mu) / np.maximum(sd, e)
    elif m in ("l2", "l2norm"):
        nrm = np.sqrt(np.sum(Z * Z, axis=1, keepdims=True))
        out = Z / np.maximum(nrm, e)
    elif m in ("area", "sum", "sum1"):
        pos = np.maximum(Z, 0.0)
        denom = np.sum(pos, axis=1, keepdims=True)
        use_abs = denom < e
        denom = np.where(use_abs, np.maximum(np.sum(np.abs(Z), axis=1, keepdims=True), e), denom)
        out = Z / np.maximum(denom, e)
    else:
        raise ValueError(f"未知 spectrum_shape_norm: {mode!r}（支持 none/snv/l2/area）")
    return np.clip(out, -1e6, 1e6).astype(np.float32)
