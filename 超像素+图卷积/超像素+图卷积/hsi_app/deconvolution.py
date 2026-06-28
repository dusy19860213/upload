"""去卷积：Richardson–Lucy；以及文档《去卷积》中与 MATLAB 一致的 Justén–Ramlau（2D-DCT）频域法。"""

from __future__ import annotations

import numpy as np
import cv2
from scipy.fft import dctn, idctn
from skimage import restoration


def make_gaussian_psf(shape: tuple[int, int], sigma: float) -> np.ndarray:
    h, w = shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * float(sigma) ** 2))
    g /= g.sum()
    return g


def richardson_lucy_2d(
    image: np.ndarray,
    psf_sigma: float = 1.5,
    psf_size: int | None = None,
    num_iter: int = 20,
) -> np.ndarray:
    """2D RL deblur for a single grayscale image (float in [0,1] or arbitrary positive)."""
    img = np.asarray(image, dtype=np.float64)
    img = img - img.min()
    denom = img.max() + 1e-12
    img = img / denom
    if psf_size is None:
        psf_size = max(5, int(2 * round(4 * psf_sigma) + 1))
    k = psf_size | 1
    psf = make_gaussian_psf((k, k), psf_sigma)
    out = restoration.richardson_lucy(img, psf, num_iter=int(max(1, num_iter)), clip=False)
    return np.clip(out, 0, None) * denom


def deconv_bandwise(
    cube: np.ndarray,
    psf_sigma: float = 1.2,
    num_iter: int = 15,
    progress=None,
) -> np.ndarray:
    """
    对立方体每一波段二维 RL 去卷积。

    progress : callable[[int, int], None] | None
        每完成一个波段调用 ``progress(当前索引, 总波段数)``，便于界面更新（须在主线程自行 ``after`` 调度）。
    """
    h, w, b = cube.shape
    out = np.empty_like(cube, dtype=np.float32)
    step = 1 if b <= 48 else max(1, b // 40)
    for i in range(b):
        out[:, :, i] = richardson_lucy_2d(cube[:, :, i], psf_sigma=psf_sigma, num_iter=num_iter).astype(np.float32)
        if progress is not None:
            done = i + 1
            if done == 1 or done == b or done % step == 0:
                progress(done, b)
    return out


def gaussian_psf_fspecial(psf_size: int, sigma: float) -> np.ndarray:
    """与 MATLAB ``fspecial('gaussian', psf_size, sigma)`` 同构：OpenCV 可分离高斯核。"""
    k1 = cv2.getGaussianKernel(int(psf_size), float(sigma), cv2.CV_64F)
    K = (k1 @ k1.T).astype(np.float64)
    K /= K.sum() + 1e-18
    return K


def embed_psf_center(G_shape: tuple[int, int], K: np.ndarray) -> np.ndarray:
    """将 PSF 置于与观测同尺寸的零矩阵几何中心（``y0,x0 = (m-ph)//2``, ``(n-pw)//2``）。

    早前误减 1 行/列对齐 MATLAB，导致 PSF 位移；频域 ``K_hat`` 与真实模糊核不一致，易产生对称状伪纹、整体形态畸变。
    """
    m, n = int(G_shape[0]), int(G_shape[1])
    K = np.asarray(K, dtype=np.float64)
    ph, pw = K.shape
    out = np.zeros((m, n), dtype=np.float64)
    ph = min(ph, m)
    pw = min(pw, n)
    if ph <= 0 or pw <= 0:
        return out
    K = K[:ph, :pw]
    y0 = (m - ph) // 2
    x0 = (n - pw) // 2
    out[y0 : y0 + ph, x0 : x0 + pw] = K
    return out


def solve_r_quartic(c: float, b: float) -> float:
    """solve_r：`r^4 - c*r^3 + b*c*r - c^2 = 0`，取正实根中距离 `c` 最近者。"""
    c = float(c)
    b = float(b)
    coeffs = np.array([1.0, -c, 0.0, b * c, -c * c], dtype=np.float64)
    roots_all = np.roots(coeffs)
    mask = np.isreal(roots_all) & (np.real(roots_all) > 0.0)
    rp = np.real(roots_all[mask])
    if rp.size == 0:
        return 0.0
    idx = int(np.argmin(np.abs(rp - c)))
    return float(rp[idx])


def justen_ramlau_channel(G: np.ndarray, K_psf: np.ndarray) -> np.ndarray:
    """MATLAB ``justen_ramlau_channel``：2D-DCT-II、频域求解、逆 DCT-II（对应 ``norm='ortho'``）。"""
    G = np.asarray(G, dtype=np.float64)
    if G.ndim != 2:
        raise ValueError(f"G 应为 2D，got {G.shape}")
    m, n = G.shape

    Kp = embed_psf_center((m, n), K_psf)
    G_hat = dctn(G, type=2, norm="ortho")
    K_hat = dctn(Kp, type=2, norm="ortho")

    Mg = np.abs(G_hat)
    Mk = np.abs(K_hat)
    F_hat = np.zeros_like(G_hat, dtype=np.float64)
    for i in range(m):
        for j in range(n):
            c = float(Mg[i, j])
            b = float(Mk[i, j])
            if b > 0.0 and c > 0.0:
                r = solve_r_quartic(c, b)
                F_hat[i, j] = (
                    r * np.sign(np.real(G_hat[i, j])) * np.sign(np.real(K_hat[i, j]))
                )

    recon = np.real(idctn(F_hat, type=2, norm="ortho"))
    # IDCT 后小幅负值为数值振铃；截断可避免伪彩链路中被拉伸放大成整块「对称花斑」观感
    return np.maximum(recon, 0.0).astype(np.float64)


def justen_ramlau_deconv_rgb(
    rgb: np.ndarray,
    psf_size: int = 15,
    psf_sigma: float = 2.0,
) -> np.ndarray:
    """MATLAB JR_RGB：高斯 PSF，逐通道 ``justen_ramlau_channel``。"""
    img = np.asarray(rgb, dtype=np.float64)
    if img.ndim != 3:
        raise ValueError(f"RGB 应为 (H,W,C)，got {img.shape}")
    K = gaussian_psf_fspecial(psf_size, psf_sigma)
    out = np.empty_like(img, dtype=np.float64)
    for ch in range(img.shape[2]):
        out[:, :, ch] = justen_ramlau_channel(img[:, :, ch], K)
    return out