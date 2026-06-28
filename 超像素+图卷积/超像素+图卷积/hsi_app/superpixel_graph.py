"""Superpixels, region spectra, adjacency graph for GCN."""

from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu
from skimage.segmentation import slic
from skimage.util import img_as_float
from skimage.segmentation import find_boundaries


def run_slic(rgb: np.ndarray, n_segments: int = 200, compactness: float = 10.0) -> np.ndarray:
    """基于 SLIC：每个像素唯一标签，区域在集合意义上不会「几何重叠」。"""
    lab = slic(
        img_as_float(rgb),
        n_segments=int(n_segments),
        compactness=float(compactness),
        sigma=1,
        start_label=0,
    )
    return lab.astype(np.int32)


def cube_spatial_mean_gray_rgb(cube: np.ndarray) -> np.ndarray:
    """将光谱立方体各像素的全波段算术平均归一化到 [0,1]，复制为三通道 RGB。

    训练与鉴别阶段用于 ``build_adjacency`` 的颜色相似度，与伪彩色显示解耦，
    仅依赖光谱立方体空间网格上的「平均谱强度」分布。
    """
    g = np.asarray(cube, dtype=np.float64).mean(axis=-1)
    g_min, g_max = float(np.min(g)), float(np.max(g))
    g_norm = np.clip((g - g_min) / max(g_max - g_min, 1e-9), 0.0, 1.0)
    return np.stack([g_norm, g_norm, g_norm], axis=-1)


def cube_spatial_mean_gray_rgb_u8(cube: np.ndarray) -> np.ndarray:
    """与 :func:`cube_spatial_mean_gray_rgb` 相同含义，输出 ``uint8`` 的 HWx3，供 OpenCV 等使用。"""
    x = cube_spatial_mean_gray_rgb(cube)
    return np.clip(np.round(x * 255.0), 0.0, 255.0).astype(np.uint8)


def region_mean_spectra(cube: np.ndarray, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    features : (N, B) mean spectrum per segment
    seg_ids : (N,) segment ids in ascending order
    """
    flat_s = seg.ravel()
    flat_c = cube.reshape(-1, cube.shape[-1])
    n_seg = int(seg.max()) + 1
    sums = np.zeros((n_seg, cube.shape[-1]), dtype=np.float64)
    counts = np.zeros(n_seg, dtype=np.int64)
    np.add.at(sums, flat_s, flat_c)
    np.add.at(counts, flat_s, np.ones(flat_s.shape[0], dtype=np.int64))
    mask = counts > 0
    ids = np.nonzero(mask)[0]
    feats = sums[mask] / counts[mask][:, None]
    return feats.astype(np.float32), ids.astype(np.int32)


def rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    """sRGB 近似亮度，返回与 rgb 同尺寸的 float64 灰度 [0,255]。"""
    x = np.asarray(rgb, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] < 3:
        raise ValueError(f"RGB 应为 HxWx3，got {x.shape}")
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def otsu_gray_threshold_from_gray(gray: np.ndarray) -> float:
    """给定亮度图，返回与 `binary_mask_bright` 在 Otsu 模式下相同的阈值。"""
    g = np.asarray(gray, dtype=np.float64)
    if float(g.max()) <= float(g.min()):
        return float(np.mean(g))
    try:
        return float(threshold_otsu(g))
    except ValueError:
        return float(np.median(g))


def otsu_gray_threshold(rgb: np.ndarray) -> float:
    """伪彩 → 亮度后的 Otsu 阈值（约 0–255），与手动「二值灰度阈值」量纲一致。"""
    return otsu_gray_threshold_from_gray(rgb_to_gray_u8(rgb))


def binary_mask_bright(
    rgb: np.ndarray,
    gray_threshold: float | None = None,
) -> np.ndarray:
    """伪彩亮度二值化，返回 uint8 的 0/1。

    Parameters
    ----------
    gray_threshold
        若为 ``None``，使用 Otsu 自动阈值（亮为前景）；否则 ``灰度 >= gray_threshold`` 为 1。
    """
    gray = rgb_to_gray_u8(rgb)
    if gray_threshold is None:
        t = otsu_gray_threshold_from_gray(gray)
    else:
        t = float(gray_threshold)
    return (gray >= float(t)).astype(np.uint8)


def binary_mask_otsu_bright(rgb: np.ndarray) -> np.ndarray:
    """对伪彩图做 Otsu 二值化；默认「亮」为前景，返回 uint8 的 0/1。"""
    return binary_mask_bright(rgb, None)


def foreground_fraction_per_segment(seg: np.ndarray, binary01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每个超像素标签内，值为 1 的像素占比；以及各标签像素总数、前景计数。"""
    s = np.asarray(seg, dtype=np.int64).ravel()
    b = np.asarray(binary01, dtype=np.uint8).ravel() > 0
    n_lab = int(seg.max()) + 1
    tot = np.bincount(s, minlength=n_lab).astype(np.int64)
    fg = np.bincount(s, weights=b.astype(np.int64), minlength=n_lab).astype(np.int64)
    frac = fg.astype(np.float64) / np.maximum(tot.astype(np.float64), 1.0)
    return frac, tot, fg


def segment_ids_high_foreground(
    seg: np.ndarray,
    binary01: np.ndarray,
    min_fraction: float,
    *,
    strict_greater: bool = True,
) -> list[int]:
    """前景（二值 1）像素占该分割区域比例高于 min_fraction 的标签列表。"""
    frac, tot, _ = foreground_fraction_per_segment(seg, binary01)
    out: list[int] = []
    thr = float(min_fraction)
    for sid in range(len(frac)):
        if tot[sid] <= 0:
            continue
        f = float(frac[sid])
        ok = f > thr if strict_greater else f >= thr
        if ok:
            out.append(int(sid))
    return sorted(out)


def region_mean_spectra_masked_by_binary(
    cube: np.ndarray,
    seg: np.ndarray,
    include_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    仅用 include_mask 为真的像素（如二值前景）对立方体做区域均值谱。
    仅返回在该 mask 下计数 > 0 的标签。
    """
    m = np.asarray(include_mask, dtype=bool).ravel()
    flat_s = np.asarray(seg, dtype=np.int64).ravel()
    flat_c = np.asarray(cube, dtype=np.float64).reshape(-1, cube.shape[-1])
    n_seg = int(seg.max()) + 1
    n_b = cube.shape[-1]
    sums = np.zeros((n_seg, n_b), dtype=np.float64)
    counts = np.zeros(n_seg, dtype=np.int64)
    sel = m
    if np.any(sel):
        np.add.at(sums, flat_s[sel], flat_c[sel])
        np.add.at(counts, flat_s[sel], 1)
    nz = counts > 0
    ids = np.nonzero(nz)[0].astype(np.int32)
    feats = (sums[nz] / counts[nz][:, None]).astype(np.float32)
    return feats, ids


def region_mean_spectra_majority_source_tile(
    cube: np.ndarray,
    seg: np.ndarray,
    source_tile_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    对每个超像素标签统计各「图源」(``source_tile_labels`` 整型图) 出现次数，
    取众数图源，并**仅在该图源子集内**对该超像素求均值谱。

    用于拼接图：跨接缝的超像素若在两侧都有像素，全区域均值会因光谱混合失真；
    按像素所属图源取舍一侧可恢复接近原始样品谱的形态。
    ``source_tile_labels`` 必须与 ``cube`` ``seg`` 同尺寸 *H×W*。
    """
    h, w = seg.shape[:2]
    slab = np.asarray(source_tile_labels, dtype=np.int32).reshape(h, w)
    flat_s = np.asarray(seg, dtype=np.int32).ravel()
    flat_t = slab.ravel()
    flat_c = np.asarray(cube, dtype=np.float64).reshape(-1, cube.shape[-1])
    n_seg = int(seg.max()) + 1

    feats_parts: list[np.ndarray] = []
    ids_parts: list[int] = []
    for sid in range(n_seg):
        mk = flat_s == sid
        if not np.any(mk):
            continue
        tiles_here = flat_t[mk]
        uniq, cnt = np.unique(tiles_here, return_counts=True)
        L = int(uniq[np.argmax(cnt)])
        sel = mk & (flat_t == L)
        if not np.any(sel):
            sel = mk
        feats_parts.append(np.mean(flat_c[sel], axis=0).astype(np.float32))
        ids_parts.append(int(sid))
    if not feats_parts:
        return np.zeros((0, cube.shape[-1]), dtype=np.float32), np.zeros(0, dtype=np.int32)
    return np.stack(feats_parts, axis=0), np.asarray(ids_parts, dtype=np.int32)


def build_adjacency(seg: np.ndarray, rgb: np.ndarray | None = None) -> np.ndarray:
    """Undirected edges as Nx2 int array of segment ids (sorted pairs, unique)."""
    if rgb is not None:
        try:
            from skimage.graph import rag_mean_color
        except ImportError:
            from skimage.future.graph import rag_mean_color

        rg = rgb.astype(np.float64)
        if rg.max() > 1.0:
            rg = np.clip(rg / 255.0, 0.0, 1.0)
        try:
            rag = rag_mean_color(rg, seg, mode="similarity", sigma_color=10.0)
        except TypeError:
            rag = rag_mean_color(rg, seg, mode="similarity", sigma=10.0)
        edges = []
        for n1, n2 in rag.edges():
            edges.append((int(min(n1, n2)), int(max(n1, n2))))
        if not edges:
            return np.zeros((0, 2), dtype=np.int64)
        return np.array(sorted(set(edges)), dtype=np.int64)

    bd = find_boundaries(seg, mode="inner")
    ys, xs = np.nonzero(bd)
    edges = set()
    h, w = seg.shape
    neigh = ((0, 1), (1, 0), (0, -1), (-1, 0))
    for y, x in zip(ys, xs):
        a = int(seg[y, x])
        for dy, dx in neigh:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                b = int(seg[ny, nx])
                if a != b:
                    e = (min(a, b), max(a, b))
                    edges.add(e)
    if not edges:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array(sorted(edges), dtype=np.int64)


def remap_superpixel_edges_to_feat_rows(
    seg_ids_ordered: np.ndarray,
    edges_seg_labels: np.ndarray,
) -> np.ndarray:
    """将 ``build_adjacency`` 结果（端点为超像素标签 id）映射到 ``region_mean_spectra`` 特征矩阵的行下标。

    ``region_mean_spectra`` 返回的 ``feats[i]`` 对应标签 ``seg_ids_ordered[i]``，
    **不是**标签值等于 ``i`` 的区域。仅靠 ``adjacency_to_symmetric(adj, feats.shape[0])``
    会把边上的标签误判为行号，在标签不连续或未覆盖全范围时图结构错乱，易导致鉴别结果异常。
    """
    sid_arr = np.asarray(seg_ids_ordered, dtype=np.int64).ravel()
    sid_to_row = {int(s): r for r, s in enumerate(sid_arr.tolist())}
    edges = np.asarray(edges_seg_labels, dtype=np.int64)
    if edges.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    uniq: set[tuple[int, int]] = set()
    for ei in edges:
        if ei.size < 2:
            continue
        a_s, b_s = int(ei[0]), int(ei[1])
        ra = sid_to_row.get(a_s)
        rb = sid_to_row.get(b_s)
        if ra is None or rb is None or ra == rb:
            continue
        if ra > rb:
            ra, rb = rb, ra
        uniq.add((ra, rb))
    if not uniq:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array(sorted(uniq), dtype=np.int64)


def adjacency_to_symmetric(adj: np.ndarray, n_nodes: int) -> np.ndarray:
    """Symmetric adjacency with self-loops."""
    mat = np.eye(n_nodes, dtype=np.float32)
    for i, j in adj:
        if i < n_nodes and j < n_nodes:
            mat[i, j] = 1.0
            mat[j, i] = 1.0
    d = mat.sum(axis=1, keepdims=True) ** -0.5
    mat = d * mat * d.T
    return mat.astype(np.float32)


def paint_segment_prediction(seg: np.ndarray, preds: np.ndarray, id_list: np.ndarray) -> np.ndarray:
    """preds aligned with id_list."""
    lut = -np.ones(int(seg.max()) + 1, dtype=np.int32)
    for sid, pr in zip(id_list, preds):
        lut[int(sid)] = int(pr)
    return lut[seg]
