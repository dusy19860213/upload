"""Connected-component majority refinement on superpixel predictions."""

from __future__ import annotations

import cv2
import numpy as np

__all__ = (
    "gray2d_from_u8",
    "threshold_and_binary",
    "connected_component_majority",
    "otsu_cc_majority",
)


def gray2d_from_u8(img: np.ndarray) -> np.ndarray:
    """将 uint8 的 HxW 或 HxWx3 转为单通道灰度。"""
    x = np.asarray(img)
    if x.ndim == 2:
        return x.astype(np.uint8, copy=False)
    if x.ndim == 3 and x.shape[2] >= 3:
        return cv2.cvtColor(x[:, :, :3], cv2.COLOR_RGB2GRAY)
    raise ValueError(f"不支持的形状：{x.shape}")


def threshold_and_binary(gray_u8: np.ndarray, threshold: float | None) -> tuple[float, np.ndarray]:
    """返回 (所用阈值, 二值图 0/255)。*threshold* 为 ``None`` 时用 Otsu。"""
    g = gray2d_from_u8(gray_u8)
    g8 = np.clip(np.round(g), 0, 255).astype(np.uint8)
    if threshold is None:
        t_used, bw = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return float(t_used), bw
    t = float(np.clip(threshold, 0.0, 255.0))
    _, bw = cv2.threshold(g8, t, 255, cv2.THRESH_BINARY)
    return t, bw


def connected_component_majority(
    seg: np.ndarray,
    pred_pixels: np.ndarray,
    gray_u8: np.ndarray,
    *,
    threshold: float | None = None,
    exclude_label_from_majority: int | None = None,
) -> np.ndarray:
    """
    pred_pixels : (H,W) int class per pixel from superpixels
    在单通道或 RGB 灰度图上二值化后按连通域做类别众数融合。
    *threshold* 为 ``None`` 时用 Otsu，否则为 [0,255] 的固定阈值（亮为前景）。

    *exclude_label_from_majority*
        若给定（通常为「背景」类 id），连通域内有**任意像素**预测为非该标签时，
        众数只在该域内的非排除标签票数中选取，避免微弱的背景票数压灭稀少前景；
        若域内**全部**为该标签则仍保留为众数。
    """
    _, bw = threshold_and_binary(gray_u8, threshold)
    num, labels = cv2.connectedComponents((bw > 0).astype(np.uint8))
    out = pred_pixels.copy()
    excl = exclude_label_from_majority
    for comp in range(1, num):
        mask = labels == comp
        vals = pred_pixels[mask]
        if vals.size == 0:
            continue
        ids_u, counts = np.unique(vals, return_counts=True)
        if excl is None:
            maj = int(ids_u[np.argmax(counts)])
            out[mask] = maj
            continue
        xc = int(excl)
        keep = ids_u != xc
        if np.any(keep):
            ids_u = ids_u[keep]
            counts = counts[keep]
            maj = int(ids_u[np.argmax(counts)])
        else:
            maj = xc
        out[mask] = maj
    return out


def otsu_cc_majority(seg: np.ndarray, pred_pixels: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """兼容旧接口：对 *rgb* 用 Otsu 灰度二值化。"""
    return connected_component_majority(seg, pred_pixels, rgb, threshold=None)


def full_image_majority(seg: np.ndarray, pred_pixels: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Fallback: single component = global majority (not useful)."""
    return pred_pixels


def superpixel_only(pred_pixels: np.ndarray) -> np.ndarray:
    return pred_pixels
