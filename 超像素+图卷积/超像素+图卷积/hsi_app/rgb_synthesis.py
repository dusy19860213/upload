"""全谱伪彩色 (sRGB)：高光谱立方体 → CIE 1931 2°。

在单位立方体内用 float64 完成去条纹/弱荧光→CIE→线性 sRGB，再可选「色度×残差」与三档位 HDR（Mertens）融合；
可选用不归一以保持各波长辐射量比直至颜色合成末端。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from colour import MSDS_CMFS
from colour import XYZ_to_sRGB

from scipy import interpolate

from hsi_app.preprocess import destripe_columns_median

_CMFS = MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]

SPECTRAL_NORM_BAND_MAX = "band_max"
SPECTRAL_NORM_BAND_P99 = "band_p99"
SPECTRAL_NORM_PIXEL_L1 = "pixel_l1"
SPECTRAL_NORM_PIXEL_MAX = "pixel_max"
SPECTRAL_NORM_NONE = "none"

# 「色度 × 物理残差」三档位：仅缩放 L_raw（残差亮度），各波长比值在色度支路不变；用于 HDR 合并。
DEFAULT_HDR_LUM_SCALES: tuple[float, float, float] = (0.52, 1.0, 1.55)


def _interp_cmf_values(wavelengths_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ws = _CMFS.wavelengths
    xb = _CMFS.values[..., 0]
    yb = _CMFS.values[..., 1]
    zb = _CMFS.values[..., 2]
    fx = interpolate.interp1d(ws, xb, bounds_error=False, fill_value=0.0)
    fy = interpolate.interp1d(ws, yb, bounds_error=False, fill_value=0.0)
    fz = interpolate.interp1d(ws, zb, bounds_error=False, fill_value=0.0)
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    return fx(lam), fy(lam), fz(lam)


def _subtract_band_floor(spec: np.ndarray, floor_pct: float) -> np.ndarray:
    pct = float(np.clip(floor_pct, 0.0, 50.0))
    _, _, b = spec.shape
    dark = np.percentile(spec.reshape(-1, b), pct, axis=0)
    return np.maximum(spec - dark.reshape(1, 1, b), 0.0)


def _subtract_spatial_percentile_background(spec: np.ndarray, percentile: float) -> np.ndarray:
    p = float(np.clip(percentile, 0.0, 100.0))
    ref = np.percentile(spec, p, axis=(0, 1), keepdims=True)
    return np.maximum(spec - ref, 0.0)


def _asinh_stretch_residual(spec: np.ndarray, percentile: float = 92.0) -> np.ndarray:
    flat = spec.ravel()
    pos = flat[flat > np.finfo(flat.dtype).tiny * 1e6]
    if pos.size < 16:
        sigma = float(np.maximum(np.max(spec), 1e-12))
    else:
        sigma = float(np.percentile(pos, float(np.clip(percentile, 50.0, 99.95))))
        sigma = max(sigma, 1e-12)
    return np.arcsinh(spec / sigma)


def _apply_spectral_norm(spec: np.ndarray, mode: str) -> np.ndarray:
    _, _, b = spec.shape
    mode = (mode or SPECTRAL_NORM_BAND_P99).strip().lower()
    if mode == SPECTRAL_NORM_NONE:
        return spec
    if mode == SPECTRAL_NORM_BAND_MAX:
        m = np.maximum(spec.max(axis=(0, 1)), 1e-12)
        return spec / m
    if mode == SPECTRAL_NORM_BAND_P99:
        m = np.percentile(spec.reshape(-1, b), 99.0, axis=0)
        return spec / np.maximum(m, 1e-12)
    if mode == SPECTRAL_NORM_PIXEL_L1:
        s = np.sum(np.abs(spec), axis=-1, keepdims=True) + 1e-12
        return spec / s
    if mode == SPECTRAL_NORM_PIXEL_MAX:
        s = np.maximum(spec.max(axis=-1, keepdims=True), 1e-12)
        return spec / s
    raise ValueError(f"未知 spectral_normalize 模式: {mode}")


def _tone_xyz_for_weak_fluorescence(
    XYZ: np.ndarray,
    y_p_high: float = 96.0,
    med_factor: float = 8.0,
    p_high_factor: float = 0.85,
    xyz_gain: float = 0.35,
) -> np.ndarray:
    y = XYZ[..., 1].ravel()
    yfin = y[np.isfinite(y) & (y > 0)]
    if yfin.size >= 64:
        med_y = float(np.median(yfin))
        ph = float(np.percentile(yfin, float(np.clip(y_p_high, 50.0, 99.9))))
        ref_y = max(med_y * float(med_factor), ph * float(np.clip(p_high_factor, 0.1, 1.5)), 1e-18)
    else:
        ref_y = float(np.max(yfin)) + 1e-12 if yfin.size else 1e-12
    g = float(np.clip(xyz_gain, 1e-3, 2.0))
    return XYZ * (g / max(ref_y, 1e-18))


def _robust_tone_rgb_channels(rgb_lin: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    lo_pct = float(np.clip(lo_pct, 0.0, 49.0))
    hi_pct = float(np.clip(hi_pct, 51.0, 100.0))
    out = np.empty_like(rgb_lin, dtype=np.float64)
    for c in range(3):
        ch = rgb_lin[..., c].ravel()
        cq = ch[np.isfinite(ch)]
        if cq.size >= 64:
            lo = float(np.percentile(cq, lo_pct))
            hi = float(np.percentile(cq, hi_pct))
            out[..., c] = np.clip((rgb_lin[..., c] - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        else:
            vmax = float(np.nanmax(rgb_lin[..., c]))
            out[..., c] = np.clip(rgb_lin[..., c] / max(vmax, 1e-12), 0.0, 1.0)
    return out


def _cap_brightness_uniform(rgb_lin: np.ndarray, cap_percentile: float = 99.5) -> np.ndarray:
    cap_percentile = float(np.clip(cap_percentile, 80.0, 100.0))
    pix_max = np.max(rgb_lin, axis=-1).ravel()
    pm = pix_max[np.isfinite(pix_max) & (pix_max > 0)]
    if pm.size >= 16:
        cap = float(np.percentile(pm, cap_percentile))
    elif pm.size > 0:
        cap = float(np.max(pm))
    else:
        cap = 1e-6
    cap = max(cap, 1e-6)
    return np.clip(rgb_lin / (cap * 1.05), 0.0, 1.0)


def _luminance_map_from_residual(
    L_raw: np.ndarray,
    lo_pct: float,
    hi_pct: float,
    gamma: float,
    lum_reinhard_k: float = 3.5,
    lum_white_anchor_pct: float = 99.2,
    lum_tail_compress_k: float = 0.0,
) -> np.ndarray:
    """
    将物理残差亮度压到 [0,1]，背景趋近 0，目标保留明暗。

    重要：``lum_reinhard_k`` **在分位数拉伸到 [0,1] 之后**再施加 ``out'=out/(1+k·out)``。
    若先 Reinhard、再按比例 ``(L-lo)/(hi-lo)``，会把长尾重新线性顶到接近 1，出现
    「k 开得越大越容易发白」等与直觉相反的观感；放在映射后则 **k↑、尾压↑ 均单调压高光**。
    （``lum_white_anchor_pct`` 保留供将来扩展锚定曲线；当前不参与计算。）
    """
    _ = lum_white_anchor_pct  # 与旧 cube_to_srgb 参数表兼容；当前不使用
    L = np.asarray(L_raw, dtype=np.float64)
    L = np.maximum(L, 0.0)

    flat = L.ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size < 16:
        return np.zeros_like(L_raw, dtype=np.float64)
    lo = float(np.percentile(flat, float(np.clip(lo_pct, 0.0, 40.0))))
    hi = float(np.percentile(flat, float(np.clip(hi_pct, 60.0, 100.0))))
    if hi <= lo + 1e-18:
        hi = float(np.max(flat)) + 1e-18
        lo = float(np.percentile(flat, max(0.0, float(lo_pct) - 2.0)))
    out = np.clip((L - lo) / max(hi - lo, 1e-12), 0.0, 1.0)

    kk = float(lum_reinhard_k)
    if kk > 1e-6:
        out = np.clip(out / (1.0 + kk * out), 0.0, 1.0)

    g = float(np.clip(gamma, 0.2, 3.0))
    out = np.clip(out**g, 0.0, 1.0)

    tk = float(np.clip(lum_tail_compress_k, 0.0, 40.0))
    if tk > 1e-6:
        out = np.clip(out / (1.0 + tk * out), 0.0, 1.0)
    return out


def _rgb_soft_cap_peak(rgb_lin: np.ndarray, cap_pct: float = 98.5, hi_boost: float = 1.10) -> np.ndarray:
    """按像素 max(R,G,B) 的高分位做统一缩放，压回整体过曝且不偏色。

    hi_boost
        相对分位阈值再乘因子略抬高除数，等价于全局略降压、减轻贴白。
        原为 1.02，过小易与黑底大图 stretch 叠加后仍显过曝。
    """
    cap_pct = float(np.clip(cap_pct, 85.0, 99.99))
    hb = float(np.clip(hi_boost, 1.0, 1.35))
    r = rgb_lin.astype(np.float64).copy()
    peak = np.max(r, axis=-1)
    flat = peak.ravel()[np.isfinite(peak.ravel())]
    if flat.size < 16:
        return np.clip(r, 0.0, 1.0)
    hi = float(np.percentile(flat, cap_pct))
    hi = max(hi * hb, 1e-9)
    return np.clip(rgb_lin.astype(np.float64) / hi, 0.0, 1.0)


def _rgb_chroma_unit_max(rgb_lin: np.ndarray) -> np.ndarray:
    """每像素除以 max(R,G,B)，保留色相、把「饱和壳」留给独立亮度通道决定。"""
    mx = np.max(rgb_lin, axis=-1, keepdims=True)
    denom = np.maximum(mx, 1e-12)
    return rgb_lin / denom


def merge_exposure_linear_three(rgb_triple: Sequence[np.ndarray]) -> np.ndarray:
    """
    多曝光线性域融合：优先 ``cv2.createMergeMertens``；若输出几乎全黑（与伪 HDR 增益不兼容时），
    回退为按亮度良好度 + 饱和度加权的加权融合。
    """
    if len(rgb_triple) < 2:
        return np.clip(rgb_triple[0].astype(np.float64), 0.0, 1.0)
    rgbs = [np.clip(r.astype(np.float64), 0.0, 1.0) for r in rgb_triple]

    def _weighted_fuse(xx: Sequence[np.ndarray]) -> np.ndarray:
        wstack: list[np.ndarray] = []
        for r64 in xx:
            p = np.max(r64, axis=-1)
            g = np.mean(r64, axis=-1)
            sat = np.std(r64, axis=-1)
            w_exp = np.exp(-10.0 * (p - 0.42) ** 2)
            w_gry = np.exp(-8.0 * (g - 0.38) ** 2)
            w = (w_exp * w_gry * (0.18 + sat) + 1e-9).astype(np.float64)
            wstack.append(w)
        W = np.stack(wstack, axis=-1)
        W /= np.sum(W, axis=-1, keepdims=True) + 1e-12
        acc = np.zeros_like(rgbs[0], dtype=np.float64)
        for i in range(len(rgbs)):
            acc += rgbs[i] * W[..., i, np.newaxis]
        return np.clip(acc, 0.0, 1.0)

    imgs_bgr: list[np.ndarray] = []
    for r in rgbs:
        imgs_bgr.append(np.ascontiguousarray(r[..., ::-1].astype(np.float32)))
    try:
        import cv2

        merge = cv2.createMergeMertens()
        cand = merge.process(imgs_bgr)
        cand = np.clip(np.flip(np.asarray(cand, dtype=np.float64), axis=-1), 0.0, 1.0)
        if np.isfinite(cand.max()) and float(cand.max()) > 0.04:
            return cand
    except Exception:
        pass

    return _weighted_fuse(rgbs)


def _resolve_spectral_normalize(
    wf: bool,
    spectral_normalize: str | None,
    normalize_per_band: bool | None,
) -> str:
    if normalize_per_band is not None and spectral_normalize is None:
        spectral_normalize = SPECTRAL_NORM_BAND_MAX if normalize_per_band else SPECTRAL_NORM_NONE
    if spectral_normalize is None:
        spectral_normalize = SPECTRAL_NORM_BAND_P99 if not wf else SPECTRAL_NORM_PIXEL_L1
    if wf and spectral_normalize in (SPECTRAL_NORM_BAND_P99, None):
        spectral_normalize = SPECTRAL_NORM_PIXEL_L1
    return str(spectral_normalize)


def cube_to_toned_srgb_linear_and_Lraw(
    cube: np.ndarray,
    wavelengths_nm: np.ndarray,
    *,
    subtract_band_floor_pct: float | None,
    weak_fluorescence: bool,
    destripe_columns: bool,
    fuse_luminance_residual: bool,
    spectral_normalize: str | None,
    normalize_per_band: bool | None,
    wf_spatial_bg_pct: float,
    wf_asinh_pct: float,
    wf_xyz_y_p_high: float,
    wf_xyz_med_factor: float,
    wf_xyz_p_high_factor: float,
    wf_xyz_gain: float,
    standard_y_ref_pct: float,
    standard_xyz_gain: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """高动态域：立方体 float64 → XYZ 平衡后线性 sRGB（非负）× 可选提取 L_raw。

    在 CIE 映射与色度拆分之前全程使用 float64，便于保留来自 16bit 源数的相对关系。
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64).ravel()
    b = lam.size
    h, w, bc = cube.shape
    if bc != b:
        raise ValueError("波长数量与立方体波段数不一致。")
    wf = bool(weak_fluorescence)
    fuse = bool(fuse_luminance_residual)
    spec_mode = _resolve_spectral_normalize(wf, spectral_normalize, normalize_per_band)

    spec = np.asarray(cube, dtype=np.float64, order="C")
    if destripe_columns:
        spec = np.asarray(destripe_columns_median(spec.astype(np.float32)), dtype=np.float64)

    L_raw: np.ndarray | None = None

    if subtract_band_floor_pct is not None:
        spec = _subtract_band_floor(spec, float(subtract_band_floor_pct))

    if wf:
        if fuse:
            lum_cube = np.maximum(
                _subtract_spatial_percentile_background(spec.copy(), wf_spatial_bg_pct), 0.0
            )
            L_raw = np.mean(lum_cube, axis=-1, dtype=np.float64)
        spec = _subtract_spatial_percentile_background(spec, wf_spatial_bg_pct)
        spec = _asinh_stretch_residual(spec, percentile=wf_asinh_pct)
    else:
        if fuse:
            L_raw = np.mean(np.maximum(spec, 0.0), axis=-1, dtype=np.float64)

    spec = _apply_spectral_norm(spec, spec_mode)

    if b >= 2:
        d = np.diff(lam)
        wgt = np.concatenate([[d[0]], (d[:-1] + d[1:]) / 2.0, [d[-1]]])
    else:
        wgt = np.ones(b)
    xb, yb, zb = _interp_cmf_values(lam)
    kx, ky, kz = xb * wgt, yb * wgt, zb * wgt
    XYZ = np.stack(
        [
            np.tensordot(spec, kx, axes=([-1], [0])),
            np.tensordot(spec, ky, axes=([-1], [0])),
            np.tensordot(spec, kz, axes=([-1], [0])),
        ],
        axis=-1,
    )

    if wf:
        XYZ = _tone_xyz_for_weak_fluorescence(
            XYZ,
            y_p_high=wf_xyz_y_p_high,
            med_factor=wf_xyz_med_factor,
            p_high_factor=wf_xyz_p_high_factor,
            xyz_gain=wf_xyz_gain,
        )
    else:
        y = XYZ[..., 1]
        yrp = float(np.clip(standard_y_ref_pct, 50.0, 100.0))
        ref_y = float(np.percentile(y, yrp))
        if not np.isfinite(ref_y) or ref_y <= 1e-15:
            ref_y = float(np.max(y)) + 1e-12
        sg = float(np.clip(standard_xyz_gain, 1e-3, 2.0))
        XYZ = XYZ * (sg / ref_y)

    rgb_lin = XYZ_to_sRGB(XYZ.reshape(-1, 3)).reshape(h, w, 3).astype(np.float64)
    rgb_lin = np.nan_to_num(rgb_lin, nan=0.0, posinf=0.0, neginf=0.0)
    rgb_lin = np.clip(rgb_lin, 0.0, None)
    return rgb_lin, L_raw


def fused_linear_rgb_from_chroma_Lraw(
    chroma: np.ndarray,
    L_raw: np.ndarray,
    lum_branch_scale: float,
    lum_stretch_lo_pct: float,
    lum_stretch_hi_pct: float,
    lum_gamma: float,
    lum_reinhard_k: float,
    lum_white_anchor_pct: float,
    lum_tail_compress_k: float,
    fuse_soft_cap_pct: float,
) -> np.ndarray:
    """色度已定：由 ``L_raw`` 做物理残差映射得 ``L_map``，再乘 ``lum_branch_scale``（保黑）。

    HDR 模式下三档宜用 **缩放 L_map（映射后）**，否则仅用缩放的 ``L_raw`` 再做过强分位归一，
    三图几乎相同会导致曝光融合失效。
    """
    L_eff = np.maximum(np.asarray(L_raw, dtype=np.float64), 0.0)
    L_map = _luminance_map_from_residual(
        L_eff,
        lo_pct=lum_stretch_lo_pct,
        hi_pct=lum_stretch_hi_pct,
        gamma=lum_gamma,
        lum_reinhard_k=float(lum_reinhard_k),
        lum_white_anchor_pct=float(lum_white_anchor_pct),
        lum_tail_compress_k=float(lum_tail_compress_k),
    )
    bscale = float(np.clip(lum_branch_scale, 0.02, 4.5))
    if abs(bscale - 1.0) > 1e-12:
        L_map = np.clip(L_map * bscale, 0.0, 1.0)
    rgb_lin = np.clip(chroma.astype(np.float64) * L_map[..., np.newaxis], 0.0, 1.0)
    fsc = float(fuse_soft_cap_pct)
    if fsc + 1e-3 < 100.0:
        rgb_lin = _rgb_soft_cap_peak(rgb_lin, cap_pct=fsc)
    return rgb_lin


def cube_to_srgb(
    cube: np.ndarray,
    wavelengths_nm: np.ndarray,
    normalize_per_band: bool | None = None,
    spectral_normalize: str | None = None,
    subtract_band_floor_pct: float | None = 3.0,
    weak_fluorescence: bool = False,
    destripe_columns: bool = True,
    fuse_luminance_residual: bool = True,
    lum_stretch_lo_pct: float = 2.0,
    lum_stretch_hi_pct: float = 96.0,
    lum_gamma: float = 1.08,
    lum_reinhard_k: float = 3.8,
    lum_white_anchor_pct: float = 99.2,
    lum_tail_compress_k: float = 1.35,
    fuse_soft_cap_pct: float = 99.35,
    wf_spatial_bg_pct: float = 50.0,
    wf_asinh_pct: float = 92.0,
    wf_xyz_gain: float = 0.35,
    wf_xyz_y_p_high: float = 96.0,
    wf_xyz_med_factor: float = 8.0,
    wf_xyz_p_high_factor: float = 0.85,
    wf_srgb_lo_pct: float = 1.5,
    wf_srgb_hi_pct: float = 99.0,
    standard_y_ref_pct: float = 99.0,
    standard_xyz_gain: float = 0.25,
    standard_cap_pct: float = 99.5,
    final_linear_gain: float = 0.82,
    final_peak_compress_k: float = 4.0,
    hdr_triple_merge: bool = True,
    hdr_lum_scales: tuple[float, float, float] | Sequence[float] | None = None,
) -> np.ndarray:
    """
    立方体先在 **float64** 完成去条纹/弱荧光/归一 → CIE→线性 sRGB，再「色度×残差」融合。
    ``hdr_triple_merge``：**色度×残差** 模式下，先共用 ``L_raw→L_map``，再在 **L_map 上**
    乘三档系数生成低/中/高线性图，经 HDR（Mertens）融合后做 ``final_linear_gain``。

    destripe_columns
        各波段减列中位数，削弱竖条带（与弱荧光/强光均适用）。
    fuse_luminance_residual
        微弱荧光推荐开启：色度仍由归一化光谱→CIE→sRGB，**明度**由各像素「背景剥离后」
        的波段平均残差映射，避免整块目标被压到同一饱和度、背景被错误抬亮。
    hdr_triple_merge / hdr_lum_scales
        仅在 **残差亮度融合**（有 ``L_raw``）时生效；三档为 **映射后亮度** ``L_map`` 的乘法系数，
        不改变色度与各波段光谱形状（同一 ``L_raw``→``chroma`` 支路）。
    lum_reinhard_k
        在亮度 **已按比例拉伸到 ``[0,1]`` 之后**，再做 ``out/(1+k·out)`` 压缩高光；
        ``k`` 增大则高光更暗；``0`` 关闭。
    lum_white_anchor_pct
        保留与旧版兼容；当前实现中不改变曲线（避免与分位拉伸「打架」）。
    lum_tail_compress_k
        在 Reinhard、γ **之后**对 ``out`` 再做 ``out/(1+k·out)`` ；``0`` 关闭。
    fuse_soft_cap_pct
        融合后按像素 max(R,G,B) 的高分位整体缩放（``100`` 关闭）；默认略压高光尾。
    final_linear_gain
        转 8 位前对线性 rgb 乘以该系数（**保持黑色**：0×gain 仍为 0）。小于 1 整体压暗、减轻过曝；
        大于 1 提亮（慎用，易再回到饱和）。约 ``0.5~1.0``。
    final_peak_compress_k
        在增益之后对每个像素按其 max(R,G,B) 再做 ``rgb/(1+k*peak)``（等比缩放、近似保色相）。
        ``k=0`` 关闭；过曝顽固时可试 ``1~12``。
    """
    wf = bool(weak_fluorescence)
    fuse = bool(fuse_luminance_residual)

    rgb_lin, L_raw = cube_to_toned_srgb_linear_and_Lraw(
        cube,
        wavelengths_nm,
        subtract_band_floor_pct=subtract_band_floor_pct,
        weak_fluorescence=wf,
        destripe_columns=destripe_columns,
        fuse_luminance_residual=fuse,
        spectral_normalize=spectral_normalize,
        normalize_per_band=normalize_per_band,
        wf_spatial_bg_pct=wf_spatial_bg_pct,
        wf_asinh_pct=wf_asinh_pct,
        wf_xyz_y_p_high=wf_xyz_y_p_high,
        wf_xyz_med_factor=wf_xyz_med_factor,
        wf_xyz_p_high_factor=wf_xyz_p_high_factor,
        wf_xyz_gain=wf_xyz_gain,
        standard_y_ref_pct=standard_y_ref_pct,
        standard_xyz_gain=standard_xyz_gain,
    )

    lum_kw = dict(
        lum_stretch_lo_pct=lum_stretch_lo_pct,
        lum_stretch_hi_pct=lum_stretch_hi_pct,
        lum_gamma=lum_gamma,
        lum_reinhard_k=lum_reinhard_k,
        lum_white_anchor_pct=lum_white_anchor_pct,
        lum_tail_compress_k=lum_tail_compress_k,
        fuse_soft_cap_pct=fuse_soft_cap_pct,
    )

    if fuse and L_raw is not None:
        chroma = _rgb_chroma_unit_max(rgb_lin)
        do_hdr = bool(hdr_triple_merge)
        scales_src = hdr_lum_scales if hdr_lum_scales is not None else DEFAULT_HDR_LUM_SCALES
        sc_list = tuple(float(np.clip(float(x), 0.05, 3.5)) for x in scales_src)
        if do_hdr and len(sc_list) == 3:
            lum_kw_br = dict(lum_kw)
            lum_kw_br["fuse_soft_cap_pct"] = 100.0
            trio = [
                fused_linear_rgb_from_chroma_Lraw(chroma, L_raw, sc_list[0], **lum_kw_br),
                fused_linear_rgb_from_chroma_Lraw(chroma, L_raw, sc_list[1], **lum_kw_br),
                fused_linear_rgb_from_chroma_Lraw(chroma, L_raw, sc_list[2], **lum_kw_br),
            ]
            rgb_lin = merge_exposure_linear_three(trio)
            fsc = float(fuse_soft_cap_pct)
            if fsc + 1e-3 < 100.0:
                rgb_lin = _rgb_soft_cap_peak(rgb_lin, cap_pct=fsc)
        else:
            rgb_lin = fused_linear_rgb_from_chroma_Lraw(chroma, L_raw, 1.0, **lum_kw)
    elif wf:
        rgb_lin = _robust_tone_rgb_channels(rgb_lin, lo_pct=wf_srgb_lo_pct, hi_pct=wf_srgb_hi_pct)
    else:
        rgb_lin = _cap_brightness_uniform(rgb_lin, cap_percentile=standard_cap_pct)

    g_out = float(np.clip(final_linear_gain, 1e-2, 2.8))
    rgb_lin = np.clip(rgb_lin * g_out, 0.0, 1.0)
    kk = float(np.clip(final_peak_compress_k, 0.0, 50.0))
    if kk > 1e-6:
        peak = np.maximum(np.max(rgb_lin, axis=-1, keepdims=True), 1e-12)
        rgb_lin = np.clip(rgb_lin / (1.0 + kk * peak), 0.0, 1.0)

    return (rgb_lin * 255.0).astype(np.uint8)
