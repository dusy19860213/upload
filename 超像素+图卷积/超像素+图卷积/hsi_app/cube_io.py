"""Load / save hyperspectral cubes from wavelength-named images."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

_WL_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:nm|NM)?")


def parse_wavelength_from_stem(stem: str) -> float | None:
    """Extract first numeric token that looks like wavelength (nm) from filename stem."""
    m = _WL_RE.search(stem.replace("_", " "))
    if m is None:
        return None
    return float(m.group(1))


def list_band_images(folder: Path) -> List[Tuple[float, Path]]:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    pairs: List[Tuple[float, Path]] = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        wl = parse_wavelength_from_stem(p.stem)
        if wl is None:
            continue
        pairs.append((wl, p))
    pairs.sort(key=lambda x: x[0])
    return pairs


def _squash_rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64, copy=False)
    out = (
        rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    ).astype(np.float32)
    return out


def _tiff_array_to_mono2d(arr: np.ndarray, fname: str) -> np.ndarray:
    """将 tifffile 读出的数组压成 (H,W) 单通道。"""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"TIFF 维度不支持: {fname} shape={arr.shape}")
    d0, d1, d2 = arr.shape
    # (H, W, 3/4)：末维为彩色
    if d2 in (3, 4) and d2 <= d0 and d2 <= d1:
        return _squash_rgb_to_gray(arr[..., :3])
    # (3/4, H, W)：平面彩色
    if d0 in (3, 4) and d0 < d1 and d0 < d2:
        return _squash_rgb_to_gray(np.moveaxis(arr[:3], 0, -1))
    # (Z, H, W) 多页 / 堆叠：薄片数通常远小于边长
    if d0 <= 64 and d0 < min(d1, d2):
        return np.asarray(arr[0], dtype=np.float32)
    raise ValueError(
        f"无法自动解析 3 维 TIFF「{fname}」layout={arr.shape}；"
        f"请采用「每波长一个 2D 单通道灰度文件」，或联系维护者扩展该布局。"
    )


def load_band_mono(path: Path) -> np.ndarray:
    """
    灰度光谱图读入为 float32，保留完整动态范围。

    原先统一 ``convert('L')`` 会把 16 位压成 8 位，光谱相对形状被截断，易出现伪彩色发白/发平。
    对 ``I;16`` / ``I`` / ``F`` 等模式保持原标尺；TIFF 优先用 ``tifffile`` 读入 uint16/float。
    """
    path = Path(path)
    suf = path.suffix.lower()

    if suf in (".tif", ".tiff"):
        try:
            import tifffile

            raw = tifffile.imread(path)
            return _tiff_array_to_mono2d(np.asarray(raw), path.name)
        except Exception:
            pass

    img = Image.open(path)
    try:
        mode = img.mode
        if mode in ("I;16", "I;16L", "I;16B", "I;16N"):
            return np.asarray(img, dtype=np.float32)
        if mode == "I":
            return np.asarray(img, dtype=np.float32)
        if mode == "F":
            return np.asarray(img, dtype=np.float32)
        if mode == "1":
            return np.asarray(img, dtype=np.float32)
        if mode in ("RGB", "RGBA", "CMYK"):
            rgb = img.convert("RGB")
            hwc = np.asarray(rgb, dtype=np.float32)
            return _squash_rgb_to_gray(hwc)
        if mode == "L":
            return np.asarray(img, dtype=np.float32)
        return np.asarray(img.convert("L"), dtype=np.float32)
    finally:
        img.close()


def cube_value_stats(cube: np.ndarray) -> str:
    c = np.asarray(cube)
    if c.size == 0:
        return "空立方体"
    mn, mx = float(np.min(c)), float(np.max(c))
    finite = np.isfinite(c)
    if not finite.any():
        return "取值：无有限数"
    kind = str(c.dtype)
    p1 = float(np.percentile(c[finite], 1))
    p99 = float(np.percentile(c[finite], 99))
    return f"dtype={kind}｜全图 min/max=[{mn:.6g},{mx:.6g}]｜1%–99%≈[{p1:.6g},{p99:.6g}]"


def load_cube_from_folder(folder: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    cube : (H, W, B) float32
    wavelengths : (B,) float64 sorted ascending
    """
    folder = Path(folder)
    pairs = list_band_images(folder)
    if len(pairs) < 2:
        raise ValueError("文件夹中未找到足够多以波长命名的图像（至少 2 张）。")
    wls = np.array([w for w, _ in pairs], dtype=np.float64)
    bands: List[np.ndarray] = []
    ref_shape = None
    for _, path in pairs:
        arr = load_band_mono(path)
        if ref_shape is None:
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            raise ValueError(f"尺寸不一致: {path.name} {arr.shape} vs {ref_shape}")
        bands.append(arr)
    cube = np.stack(bands, axis=-1)
    return cube, wls


def default_cube_filename(folder: Path) -> str:
    return f"{folder.name}_hyperspectral_cube.npz"


def save_cube_npz(folder: Path, cube: np.ndarray, wavelengths: np.ndarray, path: Path | None = None) -> Path:
    if path is None:
        path = folder / default_cube_filename(folder)
    np.savez_compressed(str(path), cube=cube.astype(np.float32), wavelengths=wavelengths.astype(np.float64))
    return path


def load_cube_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    d = np.load(str(path), allow_pickle=False)
    return d["cube"], d["wavelengths"]


def find_cube_in_folder(folder: Path | str, *, rgb_stem: str | None = None) -> Path | None:
    """在同一文件夹内查找光谱立方体 ``*_hyperspectral_cube.npz``。

    优先顺序
    --------
    1. 若提供 *rgb_stem*（与伪彩 PNG 主文件名同源、无扩展名），则优先
       ``{stem}_hyperspectral_cube.npz``
    2. 传统：``文件夹名_hyperspectral_cube.npz``（与文件夹名同源的旧约定）。
    3. ``sorted(glob('*_hyperspectral_cube.npz'))`` 的首项（多文件时仍可能歧义，建议用 stem）。
    """
    folder = Path(folder)
    if rgb_stem:
        stem_key = str(rgb_stem).strip()
        if stem_key:
            by_stem = folder / f"{stem_key}_hyperspectral_cube.npz"
            if by_stem.is_file():
                return by_stem
    cand = folder / default_cube_filename(folder)
    if cand.is_file():
        return cand
    matches = sorted(folder.glob("*_hyperspectral_cube.npz"))
    if matches:
        return matches[0]
    return None
