"""主界面：高光谱预处理、标记、GCN 训练与鉴别."""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, StringVar
from tkinter import ttk, scrolledtext

import tkinter as tk

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from hsi_app import cube_io, preprocess, rgb_synthesis, superpixel_graph, voting
from hsi_app.gcn_model import GCN2Layer


def stretch_u8(
    rgb: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.65,
    hi_sample_floor_pct: float | None = 98.95,
) -> np.ndarray:
    """线性拉伸到 8 bit。

    大块黑底、少量亮目标时，对全体像素估计的 ``hi`` 往往极小，会把目标整块推到饱和。
    **hi_sample_floor_pct**（建议 **98～99.5**，默认≈99）在全图峰值亮度上做分位阈值：
    仅对峰值 **不低于**该分位的像素再取 ``high`` 分位作为 ``hi``，使 stretching 对齐实质亮目标。

    设为 ``None`` 或在界面填入 ``100``/留空时，退回对整个数组的传统分位数估计。
    """
    x = np.asarray(rgb, dtype=np.float64)
    lo = float(np.percentile(x, low_pct))
    pk_f = np.max(x, axis=-1).astype(np.float64).ravel()
    pk_f = pk_f[np.isfinite(pk_f)]
    if pk_f.size < 32:
        hi = float(np.percentile(x, high_pct))
    else:
        use_mask = (
            hi_sample_floor_pct is not None
            and np.isfinite(hi_sample_floor_pct)
            and float(hi_sample_floor_pct) + 1e-3 < 100.0
        )
        if use_mask:
            fq = float(np.clip(hi_sample_floor_pct, 80.0, 99.995))
            floor_pk = float(np.percentile(pk_f, fq))
            sub = pk_f[pk_f >= floor_pk]
            if sub.size >= 48:
                hi = float(np.percentile(sub, float(np.clip(high_pct, 50.5, 100.0))))
                hi *= 1.055
            else:
                hi = float(np.percentile(x, high_pct))
        else:
            hi = float(np.percentile(x, high_pct))

    denom = max(hi - lo, 1e-12)
    y = np.clip((x - lo) / denom, 0.0, 1.0)
    return (y * 255.0).astype(np.uint8)


def _parse_entry_float(var: tk.Variable, default: float, lo: float | None = None, hi: float | None = None) -> float:
    try:
        x = float(str(var.get()).strip().replace(",", "."))
    except (ValueError, TypeError, tk.TclError):
        x = default
    if lo is not None:
        x = max(float(lo), x)
    if hi is not None:
        x = min(float(hi), x)
    return float(x)


def _parse_hdr_three_scales(var: tk.Variable) -> tuple[float, float, float] | None:
    """解析 HDR 三个系数。支持空格/英文 `,`、`;`、`:` 分隔；会将常见全角标点归一后再拆。

    若写成 ``1.2，1.5，2``（中文逗号）旧版会静默失败并退回默认值，看起来像「改了没反应」。
    """
    try:
        raw = str(var.get()).strip()
    except (tk.TclError, TypeError, ValueError):
        return None
    if not raw:
        return None
    t = raw
    for a, b in (
        ("\u3000", " "),
        ("，", ","),
        ("、", ","),
        ("。", ","),
        ("；", ";"),
        ("：", ":"),
    ):
        t = t.replace(a, b)
    parts = [p for p in re.split(r"[,;\s:]+", t) if p]
    if len(parts) == 3:
        out: list[float] = []
        for p in parts:
            try:
                out.append(float(p.replace(",", ".")))
            except ValueError:
                return None
        return (out[0], out[1], out[2])
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", t.replace(",", "."))
    if len(nums) >= 3:
        try:
            return (float(nums[0]), float(nums[1]), float(nums[2]))
        except ValueError:
            return None
    return None


def _parse_optional_gray_threshold(var: tk.StringVar) -> float | None:
    """留空或 auto/otsu → None（Otsu）；否则解析为 [0,255] 的手动灰度阈值。解析失败抛 ValueError。"""
    try:
        raw = str(var.get()).strip().lower()
    except (tk.TclError, TypeError, ValueError):
        raw = ""
    if not raw or raw in ("auto", "otsu", "自动"):
        return None
    try:
        t = float(raw.replace(",", "."))
    except ValueError as e:
        raise ValueError("「二值灰度阈值」须为 0–255 的数字，或留空以使用 Otsu。") from e
    return float(np.clip(t, 0.0, 255.0))


def load_spectral_export_csv(path: Path) -> pd.DataFrame:
    """读取本程序导出的光谱 CSV（utf-8-sig），列名归一化并合并重复行。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    need = {"source_folder", "segment_id", "wavelength_nm", "intensity"}
    if not need <= set(df.columns):
        raise ValueError(
            f"CSV 须包含列 {sorted(need)}，当前为：{list(df.columns)}"
        )
    for col in ("segment_id", "wavelength_nm", "intensity"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["wavelength_nm", "intensity"])
    df = df.groupby(["source_folder", "segment_id", "wavelength_nm"], as_index=False)["intensity"].mean()
    if df.empty:
        raise ValueError("CSV 无有效数值行")
    return df


def spectral_csv_mean_std_curves(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """每条 (source_folder, segment_id) 视为一条曲线；返回排序后的波长、逐波长均值、逐波长标准差、曲线条数。"""
    pivot = df.pivot_table(
        index=["source_folder", "segment_id"],
        columns="wavelength_nm",
        values="intensity",
        aggfunc="first",
    )
    if pivot.shape[0] == 0:
        raise ValueError("无法构成光谱曲线（检查 segment_id 等列）")
    n_curves = int(pivot.shape[0])
    means = pivot.mean(axis=0, skipna=True).to_numpy(dtype=np.float64)
    stds = pivot.std(axis=0, skipna=True, ddof=1).to_numpy(dtype=np.float64)
    if n_curves <= 1:
        stds = np.zeros_like(means)
    else:
        stds = np.nan_to_num(stds, nan=0.0)
    lam = pivot.columns.to_numpy(dtype=np.float64)
    order = np.argsort(lam)
    lam = lam[order]
    means = means[order]
    stds = stds[order]
    return lam, means, stds, n_curves


_PREFS_FILENAME = ".hsi_workbench_prefs.json"
_PREFS_VERSION = 1

# Tab2：未点击标注但在分割图中出现的超像素，保存为标签文件时归为该类（与用户手输「背景」相同名则合并）。
TAB2_BACKGROUND_CLASS_NAME = "背景"

# Tab3 / 训练：全局训练节点计数 < 此阈值的类别从训练中剔除（不修改磁盘上的 NPZ）。
T3_MIN_SAMPLES_PER_CLASS = 6
# 每张图单独：背景节点上限 ≈ max(floor_cap, ceil(ratio * n_foreground))；仅当图中存在前景类节点时启用。
T3_BG_SUBSAMPLE_TO_FG_RATIO = 2.2
T3_BG_SUBSAMPLE_MIN_CAP = 52
# 某张图剔除稀有类后若只剩背景节点，整块跳过不参与训练。
T3_TRAIN_GRAPH_RNG_SEED = 42
# 合并全部标记子图后，再按类别做全局随机欠采样，使各大类可用节点大致齐平（通常削减「背景」等多数类）。
T3_GLOBAL_NODE_BALANCE_BEFORE_TRAIN = True
# min_class：每类至多保留全局最少的类的那一数量（除不足的类保留原样）；median_class：以各类计数中位数为上限（较柔和，仍可能有差距）。
T3_GLOBAL_NODE_BALANCE_MODE = "min_class"

# 训练损失：默认「每类等权」（见 *_t3_equal_class_mean_ce）；背景样本再多也无法用数量压垮稀有类梯度。
# 备选 ``weighted_ce`` 为加权整体 CE（``r^p`` + 封顶），易出现全场背景或与稀有类拉锯。
T3_TRAIN_LOSS_MODE = "equal_class_mean_ce"  # equal_class_mean_ce | weighted_ce
T3_USE_CLASS_WEIGHTED_CE = True
T3_CE_WEIGHT_POWER = 0.78
T3_CE_WEIGHT_CAP_OVER_MEDIAN = 12.0
T3_CE_LABEL_SMOOTHING = 0.03
T3_TRAIN_EPOCHS = 240
T3_TRAIN_LR = 5e-3
# 训练节点特征按波段 z-score（鉴别用保存的 μ/σ 对齐），减弱幅值主导、避免整图塌缩到同一 logit 模式。
T3_STANDARDIZE_NODE_FEATURES = True
# 在 z-score **之前**对每个节点的均值谱 (N,B) 做谱形归一；Tab3「训练」提供 none / SNV 单选。
# 常量 ``T3_NODE_SPECTRUM_SHAPE_NORM`` 仅用于界面单选初始默认值；另支持 ``l2`` / ``area`` 见 ``preprocess.normalize_hs_node_spectra``。
T3_NODE_SPECTRUM_SHAPE_NORM = "snv"
# GCN 第一层前 ``h = σ(m)(A@x)+(1-σ(m))x`` 的初值；更小（更负）→ 更信局部谱、减轻过平滑导致的「全图一类」。
T3_GCN_MSG_MIX_INIT_LOGIT = -3.0

# 鉴别：若存在 ``labeled_data/<伪彩文件名 stem>_labels.npz``，且其中 ``seg`` 与当前图同尺寸，
# 则沿用该分割（与 Tab2 标记同源）。否则仅用 Tab3 即时 SLIC，易与标注时区域不一致，均值谱失真。
T3_INFER_SEG_FROM_LABELED_NPZ = True
# 鉴别后处理：若存在「背景」类，将伪彩二值图中「亮」像素占比过低的超像素强制改判为背景，减轻远景误识别。
T3_INFER_BG_BINARY_GATE = True
T3_INFER_BG_GATE_MIN_BRIGHT_FRAC = 0.10

# Tab1 持久化：`getattr(self, key)` 需为 Tk 变量且在 `_build_tab1` 末尾已创建
TAB1_PREFS_BOOL = (
    "var_band_floor_enabled",
    "var_weak_fluo",
    "var_pf_destripe",
    "var_pf_fuse_lum",
    "var_pf_hdr_merge",
    "var_median",
    "var_deconv",
    "var_export_nor_csv",
)
TAB1_PREFS_STR = (
    "var_spectral_ui",
    "var_band_floor_pct",
    "var_pf_hdr_scales",
    "var_pf_wf_bg_pct",
    "var_pf_wf_asinh",
    "var_pf_wf_xyz_gain",
    "var_pf_wf_y_ph",
    "var_pf_wf_med_mul",
    "var_pf_wf_ph_mul",
    "var_pf_wf_sr_lo",
    "var_pf_wf_sr_hi",
    "var_pf_std_y_ref",
    "var_pf_std_xyz_gain",
    "var_pf_std_cap",
    "var_pf_stretch_lo",
    "var_pf_stretch_hi",
    "var_pf_stretch_hi_floor",
    "var_pf_lum_lo",
    "var_pf_lum_hi",
    "var_pf_lum_gamma",
    "var_pf_lum_tail",
    "var_pf_lum_rk",
    "var_pf_lum_wa",
    "var_pf_fuse_cap",
    "var_pf_final_gain",
    "var_pf_final_peak_k",
    "sp_n_seg",
    "sp_compact",
    "csv_name_var",
    "var_tab1_extract_mode",
    "var_tab1_pick_mode",
    "var_bin_gray_thresh",
)


@dataclass
class SessionPaths:
    export_spectra_dir: Path | None = None
    cube_export_dir: Path | None = None
    rgb_export_dir: Path | None = None


class HsiWorkbench(tk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.pack(fill=tk.BOTH, expand=True)
        self.session = SessionPaths()
        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True)
        self.tab1 = ttk.Frame(nb)
        self.tab_scsv = ttk.Frame(nb)
        self.tab2 = ttk.Frame(nb)
        self.tab3 = ttk.Frame(nb)
        self.tab_mosaic = ttk.Frame(nb)
        nb.add(self.tab1, text="光谱立方体与光谱提取")
        nb.add(self.tab_scsv, text="光谱CSV统计")
        nb.add(self.tab2, text="模型标记")
        nb.add(self.tab3, text="训练与鉴别")
        nb.add(self.tab_mosaic, text="伪彩/立方体拼接")
        self._build_tab1()
        self._build_tab_spectrum_csv_stats()
        self._build_tab2()
        self._build_tab3()
        self._build_tab_mosaic()

        self.folder: Path | None = None
        self.cube: np.ndarray | None = None
        self.wavelengths: np.ndarray | None = None
        self.rgb_raw: np.ndarray | None = None
        self.rgb_show: np.ndarray | None = None
        self.seg_tab1: np.ndarray | None = None
        self._selected_segments: list[int] = []
        self._seg_spectra_cache: dict[int, np.ndarray] = {}
        self._selected_pixels: list[tuple[int, int]] = []
        self._pixel_spectra_cache: dict[tuple[int, int], np.ndarray] = {}

        # Tab2 state
        self.tab2_rgb_path: Path | None = None
        self.tab2_cube_folder: Path | None = None
        self.tab2_seg: np.ndarray | None = None
        self.tab2_label_map: dict[int, str] = {}
        self._tab2_pick_cid = None

        # Tab3
        self._model_bundle: dict | None = None
        self.t3_infer_path: Path | None = None
        self.t3_last_infer_vis: np.ndarray | None = None
        self._t3_train_busy = False

        self.mosaic_paths: list[Path | None] = [None, None, None, None]
        self.mosaic_preview_rgb: np.ndarray | None = None
        self.mosaic_preview_cube: np.ndarray | None = None
        self.mosaic_preview_wavelengths: np.ndarray | None = None
        self.mosaic_last_meta: dict | None = None
        self.mosaic_cc_tile_map: np.ndarray | None = None

        self._cc_pick_r0: np.ndarray | None = None
        self._cc_pick_r1: np.ndarray | None = None
        self._cc_pick_c0: np.ndarray | None = None
        self._cc_pick_c1: np.ndarray | None = None
        self._cc_pick_h: int = 0
        self._cc_pick_w: int = 0
        self._cc_labels0: np.ndarray | None = None
        self._cc_labels1: np.ndarray | None = None
        self._cc_t_used_sel: tuple[float, float] = (0.0, 0.0)
        self._cc_sel_thr_otsu: bool = True
        self._cc_sel_mask_src0: np.ndarray | None = None
        self._cc_sel_mask_src1: np.ndarray | None = None
        self._cc_lasso_poly0: np.ndarray | None = None
        self._cc_lasso_poly1: np.ndarray | None = None
        self._cc_dragging: bool = False
        self._cc_drag_axis: int = -1
        self._cc_drag_pts: list[tuple[float, float]] = []
        self._cc_preview_line: list = [None, None]
        self.tab2_img: np.ndarray | None = None

        self._tab1_rgb_busy = False
        self._scsv_csv_path: Path | None = None
        self._scsv_agg_wavelength_nm: np.ndarray | None = None
        self._scsv_agg_mean: np.ndarray | None = None
        self._scsv_agg_std: np.ndarray | None = None
        self._scsv_agg_n_curves: int = 0
        # 勿使用 _root：与 tkinter.Widget._root() 冲突，会导致 winfo_toplevel 等报错
        self._main_window = master
        try:
            self.winfo_toplevel().protocol("WM_DELETE_WINDOW", self._on_close)
        except tk.TclError:
            pass

    # --- Tab 1 ---
    def _build_tab1(self):
        self.tab1.columnconfigure(0, weight=1)
        self.tab1.rowconfigure(4, weight=1)

        top = ttk.Frame(self.tab1)
        top.grid(row=0, column=0, sticky="ew", padx=6, pady=4)
        ttk.Button(top, text="选择图像文件夹（波长命名）", command=self.tab1_open_folder).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="加载已保存 NPZ 立方体", command=self.tab1_open_npz).pack(side=tk.LEFT, padx=2)
        self.lab_folder = ttk.Label(top, text="未加载")
        self.lab_folder.pack(side=tk.LEFT, padx=8)

        ctl = ttk.LabelFrame(self.tab1, text="立方体保存")
        ctl.grid(row=1, column=0, sticky="ew", padx=6, pady=2)
        ttk.Button(ctl, text="保存光谱立方体 NPZ…（自选文件夹）", command=self.tab1_save_cube).pack(side=tk.LEFT, padx=4)

        act = ttk.Frame(self.tab1)
        act.grid(row=2, column=0, sticky="ew", padx=6, pady=(4, 2))
        self.btn_tab1_rgb = ttk.Button(act, text="生成伪彩色预览", command=self.tab1_compute_rgb)
        self.btn_tab1_rgb.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(act, text="保存伪彩色 PNG…（纯图，无分割线/选区标记）", command=self.tab1_save_rgb).pack(side=tk.LEFT, padx=(0, 6))
        self.lab_tab1_rgb_status = ttk.Label(act, text="", foreground="gray")
        self.lab_tab1_rgb_status.pack(side=tk.LEFT, padx=4)

        sc_wrap = ttk.Frame(self.tab1)
        sc_wrap.grid(row=3, column=0, sticky="ew", padx=6, pady=(2, 4))
        sc_wrap.columnconfigure(0, weight=1)
        tab1_cv = tk.Canvas(sc_wrap, height=220, highlightthickness=0, borderwidth=0)
        tab1_sb = ttk.Scrollbar(sc_wrap, orient="vertical", command=tab1_cv.yview)
        fx_host = ttk.Frame(tab1_cv)
        fx_cv_id = tab1_cv.create_window((0, 0), window=fx_host, anchor="nw")

        def _sync_tab1_scrollregion(_evt=None) -> None:
            tab1_cv.configure(scrollregion=tab1_cv.bbox("all"))

        def _sync_tab1_inner_width(ev) -> None:
            tab1_cv.itemconfigure(fx_cv_id, width=ev.width)

        fx_host.bind("<Configure>", _sync_tab1_scrollregion)
        tab1_cv.bind("<Configure>", _sync_tab1_inner_width)

        def _tab1_mousewheel(ev) -> None:
            tab1_cv.yview_scroll(int(-1 * (ev.delta / 120)), "units")

        tab1_cv.bind("<MouseWheel>", _tab1_mousewheel)
        fx_host.bind("<MouseWheel>", _tab1_mousewheel)
        tab1_cv.configure(yscrollcommand=tab1_sb.set)
        tab1_cv.grid(row=0, column=0, sticky="ew")
        tab1_sb.grid(row=0, column=1, sticky="ns")

        fx = ttk.LabelFrame(fx_host, text="伪彩色合成与增强（全流程光谱→CIE·sRGB）")
        fx.pack(fill=tk.X)

        fx_norm = ttk.Frame(fx)
        fx_norm.pack(fill=tk.X, padx=0, pady=(4, 0))
        ttk.Label(fx_norm, text="光谱强度归一化").pack(side=tk.LEFT)
        self._spectral_norm_map = {
            "按波段99%分位（推荐）": rgb_synthesis.SPECTRAL_NORM_BAND_P99,
            "按像素光谱 L1（强调颜色形状·弱光）": rgb_synthesis.SPECTRAL_NORM_PIXEL_L1,
            "按波段最大值（易受热斑影响）": rgb_synthesis.SPECTRAL_NORM_BAND_MAX,
            "按像素光谱最大值": rgb_synthesis.SPECTRAL_NORM_PIXEL_MAX,
            "不归一（保持辐射量纲）": rgb_synthesis.SPECTRAL_NORM_NONE,
        }
        self.var_spectral_ui = StringVar(value="按波段99%分位（推荐）")
        ttk.Combobox(
            fx_norm,
            textvariable=self.var_spectral_ui,
            width=32,
            values=list(self._spectral_norm_map.keys()),
            state="readonly",
        ).pack(side=tk.LEFT, padx=(4, 12))
        self.var_band_floor_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(fx_norm, text="扣除各波段暗基底", variable=self.var_band_floor_enabled).pack(side=tk.LEFT)
        ttk.Label(fx_norm, text="分位%").pack(side=tk.LEFT, padx=(2, 0))
        self.var_band_floor_pct = StringVar(value="3")
        ttk.Entry(fx_norm, textvariable=self.var_band_floor_pct, width=5).pack(side=tk.LEFT, padx=2)

        fx_wf = ttk.Frame(fx)
        fx_wf.pack(fill=tk.X, padx=0, pady=(2, 0))
        self.var_weak_fluo = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            fx_wf,
            text="微弱荧光（推荐开：列去条纹 + 色度/残差亮度融合，背景趋黑、目标保留明暗）",
            variable=self.var_weak_fluo,
        ).pack(side=tk.LEFT)

        fx_ds = ttk.Frame(fx)
        fx_ds.pack(fill=tk.X, padx=0, pady=(4, 0))
        self.var_pf_destripe = tk.BooleanVar(value=True)
        self.var_pf_fuse_lum = tk.BooleanVar(value=True)
        ttk.Checkbutton(fx_ds, text="列向去条纹（减列中位数，消竖条）", variable=self.var_pf_destripe).pack(
            side=tk.LEFT
        )
        ttk.Checkbutton(
            fx_ds,
            text="色度+残差亮度融合（CIE 色相 × 背景剥离后波段均值）",
            variable=self.var_pf_fuse_lum,
        ).pack(side=tk.LEFT, padx=(12, 0))

        fx_hdr = ttk.Frame(fx)
        fx_hdr.pack(fill=tk.X, padx=0, pady=(2, 0))
        self.var_pf_hdr_merge = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            fx_hdr,
            text="三档残差增益 HDR（OpenCV Mertens 线性融合，抑过曝）",
            variable=self.var_pf_hdr_merge,
        ).pack(side=tk.LEFT)
        ttk.Label(fx_hdr, text="低/中/高系数").pack(side=tk.LEFT, padx=(12, 2))
        self.var_pf_hdr_scales = StringVar(value="0.52 1 1.55")
        ttk.Entry(fx_hdr, textvariable=self.var_pf_hdr_scales, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Label(fx_hdr, text="空格/`,`/`;` 分隔（兼容全角标点）").pack(side=tk.LEFT, padx=4)

        adv = ttk.LabelFrame(fx, text="伪彩色可调参数（调整后点「生成伪彩色预览」）")
        adv.pack(fill=tk.X, padx=2, pady=(6, 2))
        self.var_median = tk.BooleanVar(value=False)
        self.var_deconv = tk.BooleanVar(value=False)

        g = adv
        for c in range(8):
            g.grid_columnconfigure(c, weight=0)

        row = 0
        ttk.Label(g, text="【合成后处理】").grid(row=row, column=0, sticky=tk.W, padx=2, pady=2)
        ttk.Checkbutton(g, text="椒盐噪声去除（RGB 中值）", variable=self.var_median).grid(
            row=row, column=1, columnspan=2, sticky=tk.W, padx=2
        )
        ttk.Checkbutton(
            g,
            text="Richardson–Lucy 去卷积（空域高斯 PSF 15×σ2，在合成伪彩浮点 RGB 上）",
            variable=self.var_deconv,
        ).grid(row=row, column=3, columnspan=5, sticky=tk.W, padx=2)

        row += 1
        ttk.Label(g, text="【微弱荧光】空间背景分位%").grid(row=row, column=0, sticky=tk.W, padx=2, pady=1)
        self.var_pf_wf_bg_pct = StringVar(value="50")
        ttk.Entry(g, textvariable=self.var_pf_wf_bg_pct, width=6).grid(row=row, column=1, padx=2, pady=1)
        ttk.Label(g, text="asinh 分位").grid(row=row, column=2, sticky=tk.W, padx=6)
        self.var_pf_wf_asinh = StringVar(value="92")
        ttk.Entry(g, textvariable=self.var_pf_wf_asinh, width=6).grid(row=row, column=3, padx=2)
        ttk.Label(g, text="XYZ 增益").grid(row=row, column=4, sticky=tk.W, padx=6)
        self.var_pf_wf_xyz_gain = StringVar(value="0.35")
        ttk.Entry(g, textvariable=self.var_pf_wf_xyz_gain, width=6).grid(row=row, column=5, padx=2)

        row += 1
        ttk.Label(g, text="Y 高分位(ref)").grid(row=row, column=0, sticky=tk.W, padx=2, pady=1)
        self.var_pf_wf_y_ph = StringVar(value="96")
        ttk.Entry(g, textvariable=self.var_pf_wf_y_ph, width=6).grid(row=row, column=1, padx=2)
        ttk.Label(g, text="中位放大×").grid(row=row, column=2, sticky=tk.W, padx=6)
        self.var_pf_wf_med_mul = StringVar(value="8")
        ttk.Entry(g, textvariable=self.var_pf_wf_med_mul, width=6).grid(row=row, column=3, padx=2)
        ttk.Label(g, text="高分×").grid(row=row, column=4, sticky=tk.W, padx=6)
        self.var_pf_wf_ph_mul = StringVar(value="0.85")
        ttk.Entry(g, textvariable=self.var_pf_wf_ph_mul, width=6).grid(row=row, column=5, padx=2)

        row += 1
        ttk.Label(g, text="sRGB分通道拉伸 低%/高%").grid(row=row, column=0, sticky=tk.W, padx=2, pady=1)
        self.var_pf_wf_sr_lo = StringVar(value="1.5")
        ttk.Entry(g, textvariable=self.var_pf_wf_sr_lo, width=6).grid(row=row, column=1, padx=2)
        self.var_pf_wf_sr_hi = StringVar(value="99")
        ttk.Entry(g, textvariable=self.var_pf_wf_sr_hi, width=6).grid(row=row, column=3, padx=2)

        row += 1
        ttk.Label(g, text="【常规】Y参考分位%").grid(row=row, column=0, sticky=tk.W, padx=2, pady=1)
        self.var_pf_std_y_ref = StringVar(value="99")
        ttk.Entry(g, textvariable=self.var_pf_std_y_ref, width=6).grid(row=row, column=1, padx=2)
        ttk.Label(g, text="XYZ 增益").grid(row=row, column=2, sticky=tk.W, padx=6)
        self.var_pf_std_xyz_gain = StringVar(value="0.25")
        ttk.Entry(g, textvariable=self.var_pf_std_xyz_gain, width=6).grid(row=row, column=3, padx=2)
        ttk.Label(g, text="压高光分位%").grid(row=row, column=4, sticky=tk.W, padx=6)
        self.var_pf_std_cap = StringVar(value="99.5")
        ttk.Entry(g, textvariable=self.var_pf_std_cap, width=6).grid(row=row, column=5, padx=2)

        row += 1
        ttk.Label(g, text="【最终】8位拉伸 低%/高%/亮区掩膜分位(≈98~99,空或100=全图)").grid(
            row=row, column=0, sticky=tk.W, padx=2, pady=2
        )
        self.var_pf_stretch_lo = StringVar(value="1")
        ttk.Entry(g, textvariable=self.var_pf_stretch_lo, width=6).grid(row=row, column=1, padx=2)
        self.var_pf_stretch_hi = StringVar(value="99.65")
        ttk.Entry(g, textvariable=self.var_pf_stretch_hi, width=6).grid(row=row, column=3, padx=2)
        self.var_pf_stretch_hi_floor = StringVar(value="98.95")
        ttk.Entry(g, textvariable=self.var_pf_stretch_hi_floor, width=5).grid(row=row, column=5, padx=2)
        ttk.Label(g, text="黑底多时建议≈98.5~99.5").grid(
            row=row, column=6, columnspan=2, sticky=tk.W, padx=4
        )

        row += 1
        ttk.Label(g, text="【融合亮度】拉低%/高%/γ γ>1抑高光 /尾压K(0关)").grid(
            row=row, column=0, sticky=tk.W, padx=2, pady=1
        )
        self.var_pf_lum_lo = StringVar(value="2")
        ttk.Entry(g, textvariable=self.var_pf_lum_lo, width=6).grid(row=row, column=1, padx=2)
        self.var_pf_lum_hi = StringVar(value="96")
        ttk.Entry(g, textvariable=self.var_pf_lum_hi, width=6).grid(row=row, column=3, padx=2)
        self.var_pf_lum_gamma = StringVar(value="1.08")
        ttk.Entry(g, textvariable=self.var_pf_lum_gamma, width=6).grid(row=row, column=5, padx=2)
        ttk.Label(g, text="尾压").grid(row=row, column=6, sticky=tk.W, padx=2)
        self.var_pf_lum_tail = StringVar(value="1.35")
        ttk.Entry(g, textvariable=self.var_pf_lum_tail, width=5).grid(row=row, column=7, padx=2)

        row += 1
        ttk.Label(g, text="【过曝】Reinhard K(0关·映射后)/白锚占位/融合顶 「100≈不关」").grid(
            row=row, column=0, sticky=tk.W, padx=2, pady=1
        )
        self.var_pf_lum_rk = StringVar(value="3.8")
        ttk.Entry(g, textvariable=self.var_pf_lum_rk, width=6).grid(row=row, column=1, padx=2)
        self.var_pf_lum_wa = StringVar(value="99.2")
        ttk.Entry(g, textvariable=self.var_pf_lum_wa, width=6).grid(row=row, column=3, padx=2)
        self.var_pf_fuse_cap = StringVar(value="99.35")
        ttk.Entry(g, textvariable=self.var_pf_fuse_cap, width=6).grid(row=row, column=5, padx=2)

        row += 1
        ttk.Label(
            g,
            text="【总体】线性增益(保黑≈×)/峰顶压缩K(0关) 增益<1 压过曝 γ 与 Reinhard 可微调层次",
        ).grid(row=row, column=0, sticky=tk.W, padx=2, pady=1)
        self.var_pf_final_gain = StringVar(value="0.82")
        ttk.Entry(g, textvariable=self.var_pf_final_gain, width=6).grid(row=row, column=1, padx=2)
        self.var_pf_final_peak_k = StringVar(value="4")
        ttk.Entry(g, textvariable=self.var_pf_final_peak_k, width=6).grid(row=row, column=3, padx=2)

        mid = ttk.Frame(self.tab1)
        mid.grid(row=4, column=0, sticky="nsew", padx=6, pady=4)
        # 横向：伪彩/光谱平分扩展区；SLIC 仅占必要宽度靠在右侧
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)
        mid.columnconfigure(2, weight=0)
        mid.rowconfigure(0, weight=1)

        lf = ttk.Frame(mid)
        lf.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        lf.rowconfigure(0, weight=1)
        lf.columnconfigure(0, weight=1)

        self.fig_rgb = Figure(figsize=(4.2, 5.5), dpi=100)
        self.ax_rgb = self.fig_rgb.add_subplot(111)
        self.ax_rgb.axis("off")
        self.ax_rgb.set_aspect("equal")
        self.rgb_im = None
        self.canvas_rgb = FigureCanvasTkAgg(self.fig_rgb, master=lf)
        self.canvas_rgb.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        spec_col = ttk.Frame(mid)
        spec_col.grid(row=0, column=1, sticky="nsew", padx=4)
        spec_col.rowconfigure(0, weight=1)
        spec_col.columnconfigure(0, weight=1)
        self.fig_sp = Figure(figsize=(4.2, 5.5), dpi=100)
        self.ax_sp = self.fig_sp.add_subplot(111)
        self.canvas_sp = FigureCanvasTkAgg(self.fig_sp, master=spec_col)
        self.canvas_sp.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        rf = ttk.Frame(mid)
        rf.grid(row=0, column=2, sticky="ne", padx=(8, 0))
        sp = ttk.LabelFrame(rf, text="SLIC 超像素（用于光谱选区）")
        sp.pack(fill=tk.X)
        ttk.Label(sp, text="区域数").grid(row=0, column=0, sticky=tk.W)
        self.sp_n_seg = tk.StringVar(value="180")
        ttk.Entry(sp, textvariable=self.sp_n_seg, width=8).grid(row=0, column=1)
        ttk.Label(sp, text="紧凑度").grid(row=1, column=0, sticky=tk.W)
        self.sp_compact = tk.StringVar(value="10")
        ttk.Entry(sp, textvariable=self.sp_compact, width=8).grid(row=1, column=1)
        ttk.Label(sp, text="交互选谱方式").grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(6, 0))
        self._tab1_pick_mode_labels = (
            "超像素区块（单击）",
            "像素点（双击）",
        )
        self.var_tab1_pick_mode = tk.StringVar(value=self._tab1_pick_mode_labels[0])
        ttk.Combobox(
            sp,
            textvariable=self.var_tab1_pick_mode,
            values=list(self._tab1_pick_mode_labels),
            state="readonly",
            width=26,
        ).grid(row=3, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(
            sp,
            text="区块：须先分割；像素：双击伪彩取单点谱，黄圈标记",
            wraplength=240,
            justify=tk.LEFT,
            foreground="gray",
        ).grid(row=4, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(sp, text="批量提取模式").grid(row=5, column=0, columnspan=2, sticky=tk.W, pady=(6, 0))
        self._tab1_extract_mode_labels = (
            "点击交互选取",
            "二值+超像素自动（前景占比>2/3）",
        )
        self.var_tab1_extract_mode = tk.StringVar(value=self._tab1_extract_mode_labels[0])
        ttk.Combobox(
            sp,
            textvariable=self.var_tab1_extract_mode,
            values=list(self._tab1_extract_mode_labels),
            state="readonly",
            width=26,
        ).grid(row=6, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(sp, text="二值灰度阈值").grid(row=7, column=0, sticky=tk.W, pady=(4, 0))
        self.var_bin_gray_thresh = tk.StringVar(value="")
        ttk.Entry(sp, textvariable=self.var_bin_gray_thresh, width=8).grid(row=7, column=1, sticky=tk.W, pady=(4, 0))
        ttk.Label(sp, text="0–255，留空=Otsu").grid(row=8, column=0, columnspan=2, sticky=tk.W)
        self.var_bin_otsu_ref = tk.StringVar(value="Otsu 参考值：运行「二值+自动提取」后显示")
        ttk.Label(sp, textvariable=self.var_bin_otsu_ref, wraplength=240, justify=tk.LEFT).grid(
            row=9, column=0, columnspan=2, sticky=tk.W, pady=(0, 2)
        )
        ttk.Button(sp, text="分割并叠加显示", command=self.tab1_superpixel).grid(row=10, column=0, columnspan=2, pady=4)
        ttk.Button(sp, text="二值+超像素自动提取", command=self.tab1_auto_binary_superpixel_extract).grid(
            row=11, column=0, columnspan=2, pady=(0, 2)
        )

        ttk.Button(rf, text="清空已选分割（取消伪彩色叠加）", command=self.tab1_clear_selected_segments).pack(
            fill=tk.X, pady=4
        )
        ttk.Button(rf, text="清除像素标记点", command=self.tab1_clear_pixel_markers).pack(fill=tk.X)
        ttk.Button(rf, text="移除分割线（恢复原伪彩色）", command=self.tab1_clear_segmentation_overlay).pack(fill=tk.X)
        ttk.Button(rf, text="预览选中光谱曲线", command=self.tab1_preview_spectra).pack(fill=tk.X)
        ttk.Button(rf, text="清除光谱曲线", command=self.tab1_clear_spectrum_plot).pack(fill=tk.X)

        csvf = ttk.LabelFrame(
            rf,
            text="导出 CSV（同一文件名在默认目录中会追加，多立方体可共用；另存为选到已存在文件也会追加）",
        )
        csvf.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(csvf, text="设定光谱导出文件夹（默认保存用）", command=self.tab1_pick_export_dir).pack(fill=tk.X)
        ttk.Label(csvf, text="默认文件名（保存到上方目录）").pack(anchor=tk.W)
        self.csv_name_var = StringVar(value="selected_spectra.csv")
        ttk.Entry(csvf, textvariable=self.csv_name_var, width=18).pack(fill=tk.X)
        self.var_export_nor_csv = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            csvf,
            text="同时保存归一化光谱（另存为同名加「_nor」的 CSV，各谱极差缩放到 [0，1]）",
            variable=self.var_export_nor_csv,
        ).pack(anchor=tk.W, pady=(2, 0))
        ttk.Button(csvf, text="保存 CSV（默认目录）", command=self.tab1_export_csv).pack(fill=tk.X, pady=(2, 0))
        ttk.Button(csvf, text="光谱 CSV 另存为…", command=self.tab1_export_csv_saveas).pack(fill=tk.X, pady=(0, 2))

        self.canvas_rgb.mpl_connect("button_press_event", self.tab1_on_canvas_press)
        self._load_tab1_prefs()

    def _prefs_path(self) -> Path:
        return Path.home() / _PREFS_FILENAME

    def _save_tab1_prefs(self) -> None:
        p = self._prefs_path()
        data: dict = {}
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                data = {}
        data["version"] = _PREFS_VERSION
        t1: dict = {}
        for k in TAB1_PREFS_BOOL:
            if hasattr(self, k):
                try:
                    t1[k] = bool(getattr(self, k).get())
                except (tk.TclError, ValueError, TypeError):
                    t1[k] = False
        for k in TAB1_PREFS_STR:
            if hasattr(self, k):
                try:
                    t1[k] = str(getattr(self, k).get())
                except (tk.TclError, ValueError, TypeError):
                    t1[k] = ""
        t1["session_paths"] = {
            "export_spectra_dir": str(self.session.export_spectra_dir)
            if self.session.export_spectra_dir
            else "",
            "cube_export_dir": str(self.session.cube_export_dir) if self.session.cube_export_dir else "",
            "rgb_export_dir": str(self.session.rgb_export_dir) if self.session.rgb_export_dir else "",
        }
        data["tab1"] = t1
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_tab1_prefs(self) -> None:
        p = self._prefs_path()
        if not p.is_file():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return
        t1 = data.get("tab1")
        if not isinstance(t1, dict):
            return
        for k in TAB1_PREFS_BOOL:
            if k in t1 and hasattr(self, k):
                try:
                    getattr(self, k).set(bool(t1[k]))
                except (tk.TclError, ValueError, TypeError):
                    pass
        for k in TAB1_PREFS_STR:
            if k in t1 and hasattr(self, k):
                raw = t1[k]
                val = raw if isinstance(raw, str) else str(raw)
                if k == "var_spectral_ui" and val not in self._spectral_norm_map:
                    continue
                if k == "var_tab1_extract_mode" and val not in getattr(
                    self, "_tab1_extract_mode_labels", ()
                ):
                    continue
                if k == "var_tab1_pick_mode" and val not in getattr(self, "_tab1_pick_mode_labels", ()):
                    continue
                try:
                    getattr(self, k).set(val)
                except (tk.TclError, ValueError, TypeError):
                    pass
        sp = t1.get("session_paths")
        if isinstance(sp, dict):
            for fld, sess_key in (
                ("export_spectra_dir", "export_spectra_dir"),
                ("cube_export_dir", "cube_export_dir"),
                ("rgb_export_dir", "rgb_export_dir"),
            ):
                v = sp.get(fld)
                if isinstance(v, str) and v.strip():
                    setattr(self.session, sess_key, Path(v))

    def _on_close(self) -> None:
        try:
            self._save_tab1_prefs()
        except Exception:
            pass
        try:
            self.winfo_toplevel().destroy()
        except tk.TclError:
            pass

    def tab1_pick_export_dir(self):
        d = filedialog.askdirectory(title="光谱 CSV 默认保存目录（「保存 CSV（默认目录）」用）")
        if d:
            self.session.export_spectra_dir = Path(d)
            messagebox.showinfo("导出目录", str(self.session.export_spectra_dir))

    def tab1_open_folder(self):
        d = filedialog.askdirectory()
        if not d:
            return
        try:
            self.folder = Path(d)
            self.cube, self.wavelengths = cube_io.load_cube_from_folder(self.folder)
            self.lab_folder.config(text=str(self.folder))
            self._bootstrap_tab1_arrays()
            st = cube_io.cube_value_stats(self.cube)
            messagebox.showinfo(
                "加载",
                f"波段数={self.cube.shape[-1]}, 波长 {self.wavelengths.min():.1f}–{self.wavelengths.max():.1f} nm\n{st}",
            )
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def tab1_open_npz(self):
        fn = filedialog.askopenfilename(filetypes=[("NPZ", "*.npz"), ("Any", "*.*")])
        if not fn:
            return
        try:
            c, wl = cube_io.load_cube_npz(fn)
            self.cube = c
            self.wavelengths = wl
            self.folder = Path(fn).parent
            self.lab_folder.config(text=f"{self.folder} (NPZ)")
            self._bootstrap_tab1_arrays()
            st = cube_io.cube_value_stats(self.cube)
            messagebox.showinfo("NPZ 已加载", f"{st}\n若数值仍像 8 位，请从原始 16 位图重新「选择文件夹」构建立方体。")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def _bootstrap_tab1_arrays(self):
        self.rgb_raw = None
        self.rgb_show = None
        self.seg_tab1 = None
        self._clear_tab1_pick_state()
        if hasattr(self, "var_bin_otsu_ref"):
            self.var_bin_otsu_ref.set("Otsu 参考值：重新生成伪彩或运行自动提取后显示")
        self.ax_rgb.clear()
        self.ax_rgb.axis("off")
        self.canvas_rgb.draw()

    def _clear_tab1_segment_picks(self) -> None:
        self._selected_segments.clear()
        self._seg_spectra_cache.clear()

    def _clear_tab1_pixel_picks(self) -> None:
        self._selected_pixels.clear()
        self._pixel_spectra_cache.clear()

    def _clear_tab1_pick_state(self) -> None:
        self._clear_tab1_segment_picks()
        self._clear_tab1_pixel_picks()

    def tab1_clear_selected_segments(self) -> None:
        """清空已选超像素与缓存，并按当前分割状态刷新主图。"""
        self._clear_tab1_segment_picks()
        self.tab1_redraw_rgb_display()

    def tab1_clear_pixel_markers(self) -> None:
        """清除像素双击选点及伪彩上的标记。"""
        self._clear_tab1_pixel_picks()
        self.tab1_redraw_rgb_display()

    def tab1_clear_spectrum_plot(self) -> None:
        """清空右侧光谱曲线图，不影响已选区块/像素标记。"""
        self.ax_sp.clear()
        self.ax_sp.set_xlabel("Wavelength")
        self.ax_sp.set_ylabel("Intensity")
        self.fig_sp.tight_layout()
        self.canvas_sp.draw()

    def tab1_clear_segmentation_overlay(self) -> None:
        """去掉 SLIC 分割线与选区着色，回到纯伪彩色底图。"""
        if self.rgb_raw is None:
            return
        self.seg_tab1 = None
        self._clear_tab1_pick_state()
        self.tab1_redraw_rgb_display()

    def _overlay_tab1_selected_segments(self, rgb_u8: np.ndarray, seg: np.ndarray, sids: list[int]) -> np.ndarray:
        if not sids:
            return rgb_u8
        union = np.zeros(seg.shape[:2], dtype=bool)
        for sid in sids:
            union |= seg == sid
        if not np.any(union):
            return rgb_u8
        out = rgb_u8.astype(np.float32)
        tint = np.array([255.0, 0.0, 0.0], dtype=np.float32)
        alpha = 0.42
        out[union] = out[union] * (1.0 - alpha) + tint * alpha
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def _tab1_make_display_rgb(self) -> np.ndarray | None:
        if self.rgb_raw is None:
            return None
        if self.seg_tab1 is None:
            return np.asarray(self.rgb_raw).copy()
        from skimage.segmentation import mark_boundaries

        base = np.asarray(self.rgb_raw, dtype=np.float32) / 255.0
        marked = mark_boundaries(base, self.seg_tab1, mode="outer").astype(np.float32)
        rgb_u8 = np.clip(marked * 255.0, 0.0, 255.0).astype(np.uint8)
        return self._overlay_tab1_selected_segments(rgb_u8, self.seg_tab1, self._selected_segments)

    def _tab1_draw_pixel_markers(self) -> None:
        if not self._selected_pixels:
            return
        xs = [x for _y, x in self._selected_pixels]
        ys = [y for y, _x in self._selected_pixels]
        self.ax_rgb.scatter(
            xs,
            ys,
            s=72,
            facecolors="none",
            edgecolors="yellow",
            linewidths=2.0,
            marker="o",
            zorder=5,
        )
        self.ax_rgb.scatter(
            xs,
            ys,
            s=28,
            c="cyan",
            marker="+",
            linewidths=1.8,
            zorder=6,
        )

    def tab1_redraw_rgb_display(self) -> None:
        img = self._tab1_make_display_rgb()
        if img is None:
            return
        self.rgb_show = img
        self.ax_rgb.clear()
        self.ax_rgb.imshow(img)
        self.ax_rgb.axis("off")
        self.ax_rgb.set_aspect("equal")
        self._tab1_draw_pixel_markers()
        self.canvas_rgb.draw()

    def tab1_save_cube(self):
        if self.folder is None or self.cube is None:
            messagebox.showwarning("提示", "请先加载文件夹或 NPZ")
            return
        init = self.session.cube_export_dir or self.folder
        d = filedialog.askdirectory(title="选择光谱立方体 NPZ 保存文件夹", initialdir=str(init))
        if not d:
            return
        out_dir = Path(d)
        self.session.cube_export_dir = out_dir
        try:
            fn = cube_io.default_cube_filename(self.folder)
            path = out_dir / fn
            cube_io.save_cube_npz(self.folder, self.cube, self.wavelengths, path=path)
            messagebox.showinfo("已保存", str(path))
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def tab1_compute_rgb(self):
        if self.cube is None or self.wavelengths is None:
            messagebox.showwarning("提示", "请先加载光谱立方体")
            return
        if self._tab1_rgb_busy:
            messagebox.showinfo("提示", "伪彩色正在后台计算中，请稍候。")
            return

        root = self._main_window
        var_median = bool(self.var_median.get())
        var_deconv = bool(self.var_deconv.get())
        wl = np.asarray(self.wavelengths, dtype=np.float64).copy()
        cube = np.asarray(self.cube, dtype=np.float32).copy()

        spec_mode = self._spectral_norm_map.get(self.var_spectral_ui.get(), rgb_synthesis.SPECTRAL_NORM_BAND_P99)
        if self.var_band_floor_enabled.get():
            try:
                floor_pct = float(self.var_band_floor_pct.get().strip())
            except ValueError:
                floor_pct = 3.0
        else:
            floor_pct = None

        wf = bool(self.var_weak_fluo.get())

        pf_wf_bg = _parse_entry_float(self.var_pf_wf_bg_pct, 50.0, 0.0, 100.0)
        pf_asinh = _parse_entry_float(self.var_pf_wf_asinh, 92.0, 50.0, 99.95)
        pf_w_xyz = _parse_entry_float(self.var_pf_wf_xyz_gain, 0.35, 0.01, 2.0)
        pf_y_ph = _parse_entry_float(self.var_pf_wf_y_ph, 96.0, 50.0, 99.9)
        pf_med_m = _parse_entry_float(self.var_pf_wf_med_mul, 8.0, 0.1, 80.0)
        pf_ph_m = _parse_entry_float(self.var_pf_wf_ph_mul, 0.85, 0.05, 3.0)
        pf_sr_lo = _parse_entry_float(self.var_pf_wf_sr_lo, 1.5, 0.0, 40.0)
        pf_sr_hi = _parse_entry_float(self.var_pf_wf_sr_hi, 99.0, 60.0, 100.0)
        pf_std_y = _parse_entry_float(self.var_pf_std_y_ref, 99.0, 50.0, 100.0)
        pf_std_g = _parse_entry_float(self.var_pf_std_xyz_gain, 0.25, 0.01, 2.0)
        pf_std_cap = _parse_entry_float(self.var_pf_std_cap, 99.5, 80.0, 100.0)
        pf_st_lo = _parse_entry_float(self.var_pf_stretch_lo, 1.0, 0.0, 49.5)
        pf_st_hi = _parse_entry_float(self.var_pf_stretch_hi, 99.65, 50.5, 100.0)
        if pf_st_lo >= pf_st_hi:
            pf_st_lo, pf_st_hi = 1.0, 99.65
        sf_raw = str(self.var_pf_stretch_hi_floor.get()).strip().lower().replace(",", ".")
        if not sf_raw or sf_raw in ("100", "全图", "full"):
            pf_st_hi_floor = None
        else:
            try:
                fv = float(sf_raw)
                pf_st_hi_floor = None if fv >= 99.995 else float(np.clip(fv, 50.0, 99.98))
            except ValueError:
                pf_st_hi_floor = 98.95
        if pf_sr_lo >= pf_sr_hi:
            pf_sr_lo, pf_sr_hi = 1.5, 99.0

        pf_destripe = bool(self.var_pf_destripe.get())
        pf_fuse = bool(self.var_pf_fuse_lum.get())
        pf_lum_lo = _parse_entry_float(self.var_pf_lum_lo, 2.0, 0.0, 40.0)
        pf_lum_hi = _parse_entry_float(self.var_pf_lum_hi, 96.0, 55.0, 100.0)
        pf_lum_g = _parse_entry_float(self.var_pf_lum_gamma, 1.08, 0.2, 3.0)
        pf_lum_rk = _parse_entry_float(self.var_pf_lum_rk, 3.8, 0.0, 80.0)
        pf_lum_wa = _parse_entry_float(self.var_pf_lum_wa, 99.2, 85.0, 99.99)
        pf_fuse_cap = _parse_entry_float(self.var_pf_fuse_cap, 99.35, 92.0, 100.0)
        pf_lum_tail = _parse_entry_float(self.var_pf_lum_tail, 1.35, 0.0, 30.0)
        pf_final_gain = _parse_entry_float(self.var_pf_final_gain, 0.82, 0.03, 2.8)
        pf_peak_ck = _parse_entry_float(self.var_pf_final_peak_k, 4.0, 0.0, 50.0)
        pf_hdr_merge = bool(self.var_pf_hdr_merge.get())
        pf_hdr_merge_on = pf_hdr_merge and pf_fuse
        self._pending_rgb_status_msg = ""
        if pf_hdr_merge and not pf_fuse:
            self._pending_rgb_status_msg = (
                "已勾选「HDR」但未勾选「色度+残差亮度融合」，三档不参与计算。"
            )
        pf_hdr_scales_resolved: tuple[float, float, float] | None = None
        if pf_hdr_merge_on:
            parsed_hdr = _parse_hdr_three_scales(self.var_pf_hdr_scales)
            if parsed_hdr is None:
                pf_hdr_scales_resolved = rgb_synthesis.DEFAULT_HDR_LUM_SCALES
                self._pending_rgb_status_msg = (
                    "HDR三档无法解析为三数字，已改用默认系数；请用空格或英文逗号分隔。"
                )
            else:
                pf_hdr_scales_resolved = parsed_hdr

        self._tab1_rgb_busy = True
        self.btn_tab1_rgb.config(state=tk.DISABLED)
        self.lab_tab1_rgb_status.config(text="计算中：伪彩色合成…", foreground="darkorange")
        try:
            root.config(cursor="watch")
            root.update_idletasks()
        except tk.TclError:
            pass

        def worker():
            err: Exception | None = None
            rgb_u8 = None
            try:
                work = cube
                rgb = rgb_synthesis.cube_to_srgb(
                    work,
                    wl,
                    spectral_normalize=spec_mode,
                    subtract_band_floor_pct=floor_pct,
                    weak_fluorescence=wf,
                    destripe_columns=pf_destripe,
                    fuse_luminance_residual=pf_fuse,
                    lum_stretch_lo_pct=pf_lum_lo,
                    lum_stretch_hi_pct=pf_lum_hi,
                    lum_gamma=pf_lum_g,
                    lum_reinhard_k=pf_lum_rk,
                    lum_white_anchor_pct=pf_lum_wa,
                    lum_tail_compress_k=pf_lum_tail,
                    fuse_soft_cap_pct=pf_fuse_cap,
                    final_linear_gain=pf_final_gain,
                    final_peak_compress_k=pf_peak_ck,
                    hdr_triple_merge=pf_hdr_merge_on,
                    hdr_lum_scales=pf_hdr_scales_resolved,
                    wf_spatial_bg_pct=pf_wf_bg,
                    wf_asinh_pct=pf_asinh,
                    wf_xyz_gain=pf_w_xyz,
                    wf_xyz_y_p_high=pf_y_ph,
                    wf_xyz_med_factor=pf_med_m,
                    wf_xyz_p_high_factor=pf_ph_m,
                    wf_srgb_lo_pct=pf_sr_lo,
                    wf_srgb_hi_pct=pf_sr_hi,
                    standard_y_ref_pct=pf_std_y,
                    standard_xyz_gain=pf_std_g,
                    standard_cap_pct=pf_std_cap,
                )
                # 转换为连续域浮点再后处理（与 stretch_u8 前量级一致）；并校验尺寸与立方体 (H,W) 一致。
                rgb = np.asarray(rgb, dtype=np.float64)
                hw_c = (int(work.shape[0]), int(work.shape[1]))
                hw_r = (int(rgb.shape[0]), int(rgb.shape[1]))
                if hw_r != hw_c:
                    raise ValueError(
                        f"伪彩与立方体空间尺寸不一致：伪彩 (H,W)={hw_r}，立方体={hw_c}"
                    )
                if var_median:
                    rgb = preprocess.median_salt_pepper(rgb)
                if var_deconv:
                    rgb = preprocess.rl_deblur_rgb(rgb)

                rgb_u8 = stretch_u8(
                    rgb, low_pct=pf_st_lo, high_pct=pf_st_hi, hi_sample_floor_pct=pf_st_hi_floor
                )
            except Exception as e:
                err = e

            def finish():
                self._tab1_rgb_busy = False
                try:
                    self.btn_tab1_rgb.config(state=tk.NORMAL)
                    root.config(cursor="")
                    pending = getattr(self, "_pending_rgb_status_msg", "").strip()
                    self._pending_rgb_status_msg = ""
                    if pending and err is None:
                        self.lab_tab1_rgb_status.config(text=pending, foreground="darkorange")
                    else:
                        self.lab_tab1_rgb_status.config(text="", foreground="gray")
                except tk.TclError:
                    pass
                if err is not None:
                    messagebox.showerror("错误", str(err))
                    return
                if rgb_u8 is None:
                    return
                try:
                    self.rgb_raw = rgb_u8
                    self.seg_tab1 = None
                    self._clear_tab1_pick_state()
                    self.tab1_redraw_rgb_display()
                except tk.TclError:
                    pass

            try:
                root.after(0, finish)
            except tk.TclError:
                self._tab1_rgb_busy = False

        threading.Thread(target=worker, daemon=True).start()

    def tab1_save_rgb(self):
        # 仅存合成伪彩底图 rgb_raw，不包含 SLIC 分割线、光谱选区的红色半透明叠加。
        if self.rgb_raw is None:
            messagebox.showwarning("提示", "请先生成伪彩色")
            return
        init = self.session.rgb_export_dir or self.folder or Path.home()
        d = filedialog.askdirectory(title="选择伪彩色 PNG 保存文件夹", initialdir=str(init))
        if not d:
            return
        out_dir = Path(d)
        self.session.rgb_export_dir = out_dir
        stem = self.folder.name if self.folder is not None else "pseudo_rgb"
        outp = out_dir / f"{stem}_composite_rgb.png"
        try:
            from PIL import Image

            arr = np.asarray(self.rgb_raw, dtype=np.uint8)
            Image.fromarray(arr).save(outp)
            messagebox.showinfo("已保存", str(outp))
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def tab1_superpixel(self):
        if self.rgb_raw is None:
            messagebox.showwarning("提示", "请先生成伪彩色")
            return
        try:
            n_seg = max(50, int(self.sp_n_seg.get()))
            cmpv = float(self.sp_compact.get())
            self.seg_tab1 = superpixel_graph.run_slic(self.rgb_raw, n_segments=n_seg, compactness=cmpv)
            self.tab1_redraw_rgb_display()
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def tab1_auto_binary_superpixel_extract(self):
        """伪彩 SLIC + 二值（Otsu 或可调灰度阈值）；前景占超像素比例 >2/3 的区域取平均谱并红色标记。"""
        if self.rgb_raw is None or self.cube is None:
            messagebox.showwarning("提示", "请先生成伪彩色并确保已加载光谱立方体")
            return
        if self.rgb_raw.shape[:2] != self.cube.shape[:2]:
            messagebox.showerror("错误", "伪彩色与立方体空间尺寸不一致，无法提取")
            return
        try:
            n_seg = max(50, int(self.sp_n_seg.get()))
            cmpv = float(self.sp_compact.get())
        except (ValueError, tk.TclError):
            n_seg, cmpv = 180, 10.0
        try:
            thr = _parse_optional_gray_threshold(self.var_bin_gray_thresh)
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return
        try:
            t_otsu = float(superpixel_graph.otsu_gray_threshold(self.rgb_raw))
            seg = superpixel_graph.run_slic(self.rgb_raw, n_segments=n_seg, compactness=cmpv)
            bin01 = superpixel_graph.binary_mask_bright(self.rgb_raw, thr)
            q_ids = superpixel_graph.segment_ids_high_foreground(
                seg, bin01, 2.0 / 3.0, strict_greater=True
            )
            include = bin01.astype(bool)
            feats, ids_present = superpixel_graph.region_mean_spectra_masked_by_binary(
                self.cube, seg, include
            )
            id_to_feat = {int(i): feats[j] for j, i in enumerate(ids_present)}
            self.seg_tab1 = seg
            self._clear_tab1_pick_state()
            for sid in sorted(q_ids):
                if sid in id_to_feat:
                    self._selected_segments.append(sid)
                    self._seg_spectra_cache[sid] = id_to_feat[sid]
            self.var_tab1_extract_mode.set(self._tab1_extract_mode_labels[1])
            self.tab1_redraw_rgb_display()
            nq = len(self._selected_segments)
            otsu_s = f"{t_otsu:.4f}"
            if thr is None:
                self.var_bin_otsu_ref.set(
                    f"当前伪彩 Otsu 灰度阈值={otsu_s}（已用于本次二值，量纲 0–255）。可复制到「二值灰度阈值」微调。"
                )
            else:
                self.var_bin_otsu_ref.set(
                    f"Otsu 参考={otsu_s}；本次二值用手动={float(thr):.4f}。可对照 Otsu 修改上方数值。"
                )
            if thr is None:
                thr_note = f"本次二值：Otsu 自动，阈值={otsu_s}（与上栏参考一致）。"
            else:
                thr_note = f"本次二值：手动阈值 {float(thr):.4f}（Otsu 参考={otsu_s}，可对照微调）。"
            messagebox.showinfo(
                "自动提取",
                f"亮度 Otsu 参考阈值：{otsu_s}（0–255，与「二值灰度阈值」同一量纲）。\n"
                f"{thr_note}\n"
                f"前景占比>2/3 的超像素共 {nq} 个；平均谱仅对前景像素；图中红色为已选区域。\n"
                f"可将 Otsu 数值填入阈值框后再微调并重试。",
            )
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def _tab1_is_pixel_pick_mode(self) -> bool:
        try:
            mode = str(self.var_tab1_pick_mode.get()).strip()
        except tk.TclError:
            mode = self._tab1_pick_mode_labels[0]
        return mode == self._tab1_pick_mode_labels[1]

    def tab1_on_canvas_press(self, event) -> None:
        if event.inaxes != self.ax_rgb or event.xdata is None or event.ydata is None:
            return
        dbl = bool(getattr(event, "dblclick", False))
        if self._tab1_is_pixel_pick_mode():
            if not dbl:
                return
            self._tab1_pick_pixel(event)
        else:
            if dbl:
                return
            self._tab1_pick_superpixel(event)

    def _tab1_pick_superpixel(self, event) -> None:
        if self.seg_tab1 is None or self.cube is None:
            messagebox.showwarning("提示", "请先加载立方体并执行「分割并叠加显示」")
            return
        x = int(np.clip(round(event.xdata), 0, self.seg_tab1.shape[1] - 1))
        y = int(np.clip(round(event.ydata), 0, self.seg_tab1.shape[0] - 1))
        sid = int(self.seg_tab1[y, x])
        if sid in self._selected_segments:
            self._selected_segments.remove(sid)
            self._seg_spectra_cache.pop(sid, None)
        else:
            self._selected_segments.append(sid)
            feats, ids = superpixel_graph.region_mean_spectra(self.cube, self.seg_tab1)
            idx = np.where(ids == sid)[0]
            if idx.size:
                self._seg_spectra_cache[sid] = feats[int(idx[0])]
        self.tab1_redraw_rgb_display()
        self.tab1_preview_spectra(show_warning=False)

    def _tab1_pick_pixel(self, event) -> None:
        if self.cube is None or self.wavelengths is None:
            messagebox.showwarning("提示", "请先加载光谱立方体")
            return
        if self.rgb_raw is None:
            messagebox.showwarning("提示", "请先生成伪彩色预览")
            return
        h, w = self.cube.shape[:2]
        if self.rgb_raw.shape[:2] != (h, w):
            messagebox.showerror("错误", "伪彩色与立方体空间尺寸不一致，无法提取像素光谱")
            return
        x = int(np.clip(round(event.xdata), 0, w - 1))
        y = int(np.clip(round(event.ydata), 0, h - 1))
        key = (y, x)
        if key in self._pixel_spectra_cache:
            self._selected_pixels.remove(key)
            self._pixel_spectra_cache.pop(key, None)
        else:
            self._selected_pixels.append(key)
            self._pixel_spectra_cache[key] = np.asarray(self.cube[y, x, :], dtype=np.float32)
        self.tab1_redraw_rgb_display()
        self.tab1_preview_spectra(show_warning=False)

    def tab1_preview_spectra(self, *, show_warning: bool = True) -> None:
        has_seg = bool(self._selected_segments) and self.wavelengths is not None
        has_px = bool(self._selected_pixels) and self.wavelengths is not None
        if not has_seg and not has_px:
            if show_warning:
                messagebox.showwarning(
                    "提示",
                    "请先选谱：超像素模式下分割后单击区块；像素模式下双击伪彩图。\n"
                    "或使用「二值+超像素自动提取」。",
                )
            return
        self.ax_sp.clear()
        for sid in self._selected_segments:
            if sid in self._seg_spectra_cache:
                self.ax_sp.plot(self.wavelengths, self._seg_spectra_cache[sid], label=f"seg {sid}")
        for y, x in self._selected_pixels:
            spec = self._pixel_spectra_cache.get((y, x))
            if spec is not None:
                self.ax_sp.plot(self.wavelengths, spec, label=f"px y={y} x={x}")
        self.ax_sp.set_xlabel("Wavelength")
        self.ax_sp.set_ylabel("Intensity")
        self.ax_sp.legend(fontsize=7, loc="best")
        self.fig_sp.tight_layout()
        self.canvas_sp.draw()

    @staticmethod
    def _normalize_spectrum_zero_one(spec: np.ndarray) -> np.ndarray:
        """单条平均谱极差归一到 [0, 1]，即 (x - min)/(max - min)；常量谱返回全零。"""
        v = np.asarray(spec, dtype=np.float64)
        vmin = float(np.min(v))
        vmax = float(np.max(v))
        denom = vmax - vmin
        if denom <= 0.0:
            return np.zeros_like(v, dtype=np.float64)
        return (v - vmin) / denom

    def _tab1_build_csv_rows(self, use_norm: bool) -> list[dict]:
        src = str(self.folder) if self.folder else ""
        rows_out: list[dict] = []
        if self.wavelengths is None:
            return rows_out
        for sid in self._selected_segments:
            if sid not in self._seg_spectra_cache:
                continue
            spec = np.asarray(self._seg_spectra_cache[sid], dtype=np.float64)
            if use_norm:
                spec = self._normalize_spectrum_zero_one(spec)
            for lam, v in zip(self.wavelengths, spec):
                rows_out.append(
                    {
                        "source_folder": src,
                        "segment_id": sid,
                        "wavelength_nm": float(lam),
                        "intensity": float(v),
                    }
                )
        for y, x in self._selected_pixels:
            spec = self._pixel_spectra_cache.get((y, x))
            if spec is None:
                continue
            spec = np.asarray(spec, dtype=np.float64)
            if use_norm:
                spec = self._normalize_spectrum_zero_one(spec)
            px_id = f"px_y{y}_x{x}"
            for lam, v in zip(self.wavelengths, spec):
                rows_out.append(
                    {
                        "source_folder": src,
                        "segment_id": px_id,
                        "wavelength_nm": float(lam),
                        "intensity": float(v),
                    }
                )
        return rows_out

    @staticmethod
    def _tab1_write_csv_to_path(rows_out: list[dict], target: Path, merge_if_exists: bool) -> None:
        df = pd.DataFrame(rows_out)
        target = Path(target)
        if merge_if_exists and target.is_file():
            df_old = pd.read_csv(target)
            df = pd.concat([df_old, df], ignore_index=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False, encoding="utf-8-sig")

    def _nor_csv_path_for(self, main_csv: Path) -> Path:
        main_csv = Path(main_csv)
        if main_csv.suffix.lower() == ".csv":
            return main_csv.with_name(f"{main_csv.stem}_nor{main_csv.suffix}")
        return main_csv.with_name(f"{main_csv.name}_nor.csv")

    @staticmethod
    def _tab1_append_notes_for_csv_writes(
        paths_existed: list[tuple[Path, bool]],
    ) -> str:
        """paths_existed: (路径, 写之前是否已存在)。对已存在的文件提示为追加而非覆盖。"""
        lines = []
        for p, ex in paths_existed:
            if ex:
                lines.append(f"• {p.name}：已有文件，本次光谱已追加在末尾（原数据保留）。")
        if not lines:
            return ""
        return "\n\n" + "\n".join(lines)

    def tab1_export_csv(self):
        """写入默认目录下的默认文件名；文件已存在则读入合并后重写（追加光谱）。"""
        if (not self._selected_segments and not self._selected_pixels) or self.wavelengths is None:
            messagebox.showwarning("提示", "无选中区域或像素点")
            return
        out_dir = self.session.export_spectra_dir or (self.folder or Path("."))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fn = self.csv_name_var.get().strip() or "spectra.csv"
        base = Path(fn)
        if not base.suffix:
            fn = fn + ".csv"
        path = Path(out_dir) / Path(fn).name
        path_nor = self._nor_csv_path_for(path)

        try:
            rows = self._tab1_build_csv_rows(use_norm=False)
            if not rows:
                messagebox.showwarning("提示", "选中区域/像素暂无缓存光谱，请先选谱后再导出")
                return
            want_nor = bool(self.var_export_nor_csv.get())
            main_existed = path.is_file()
            nor_existed = want_nor and path_nor.is_file()

            self._tab1_write_csv_to_path(rows, path, merge_if_exists=True)
            msg = str(path)
            track: list[tuple[Path, bool]] = [(path, main_existed)]
            if want_nor:
                rows_n = self._tab1_build_csv_rows(use_norm=True)
                if rows_n:
                    self._tab1_write_csv_to_path(rows_n, path_nor, merge_if_exists=True)
                    msg += f"\n归一化：{path_nor}"
                    track.append((path_nor, nor_existed))
            msg += self._tab1_append_notes_for_csv_writes(track)
            messagebox.showinfo("已保存", msg)
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def tab1_export_csv_saveas(self):
        """自选路径与文件名；若目标 CSV 已存在则与默认保存一致：在末尾追加，不删原数据。"""
        if (not self._selected_segments and not self._selected_pixels) or self.wavelengths is None:
            messagebox.showwarning("提示", "无选中区域或像素点")
            return
        rows = self._tab1_build_csv_rows(use_norm=False)
        if not rows:
            messagebox.showwarning("提示", "选中区域/像素暂无缓存光谱，请先选谱后再导出")
            return
        init_dir = self.session.export_spectra_dir or self.folder or Path.home()
        raw_name = self.csv_name_var.get().strip() or "selected_spectra.csv"
        p0 = Path(raw_name)
        init_fn = p0.name if p0.suffix.lower() == ".csv" else f"{p0.name}.csv"
        fp = filedialog.asksaveasfilename(
            title="光谱 CSV 另存为（同名已存在则在末尾追加）",
            initialdir=str(init_dir),
            initialfile=str(Path(init_fn).name),
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")],
        )
        if not fp:
            return
        path = Path(fp)
        if path.suffix.lower() != ".csv":
            path = path.with_suffix(".csv")
        path_nor = self._nor_csv_path_for(path)
        try:
            want_nor = bool(self.var_export_nor_csv.get())
            main_existed = path.is_file()
            nor_existed = want_nor and path_nor.is_file()

            self._tab1_write_csv_to_path(rows, path, merge_if_exists=True)
            msg = str(path)
            track: list[tuple[Path, bool]] = [(path, main_existed)]
            if want_nor:
                rows_n = self._tab1_build_csv_rows(use_norm=True)
                if rows_n:
                    self._tab1_write_csv_to_path(rows_n, path_nor, merge_if_exists=True)
                    msg += f"\n归一化：{path_nor}"
                    track.append((path_nor, nor_existed))
            msg += self._tab1_append_notes_for_csv_writes(track)
            self.session.export_spectra_dir = path.parent
            self.csv_name_var.set(path.name)
            try:
                self._save_tab1_prefs()
            except Exception:
                pass
            messagebox.showinfo("已保存", msg)
        except Exception as e:
            messagebox.showerror("错误", str(e))

    # --- Tab 光谱 CSV 统计（介于 Tab1 / Tab2） ---
    def _build_tab_spectrum_csv_stats(self):
        self.tab_scsv.columnconfigure(0, weight=1)
        self.tab_scsv.rowconfigure(1, weight=1)
        top = ttk.Frame(self.tab_scsv)
        top.grid(row=0, column=0, sticky="ew", padx=6, pady=4)
        ttk.Button(top, text="导入光谱 CSV…", command=self.tab_scsv_import_csv).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="重新绘制", command=self.tab_scsv_redraw).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="保存平均光谱与标准差…", command=self.tab_scsv_save_mean_std_csv).pack(side=tk.LEFT, padx=2)
        self.lab_scsv_file = ttk.Label(top, text="未加载 CSV", foreground="gray")
        self.lab_scsv_file.pack(side=tk.LEFT, padx=8)

        mid = ttk.Frame(self.tab_scsv)
        mid.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        mid.columnconfigure(0, weight=3)
        mid.columnconfigure(1, weight=1)
        mid.rowconfigure(0, weight=1)

        self.fig_scsv = Figure(figsize=(6.8, 5.2), dpi=100)
        self.ax_scsv = self.fig_scsv.add_subplot(111)
        self.ax_scsv.set_xlabel("Wavelength")
        self.ax_scsv.set_ylabel("Intensity")
        self.ax_scsv.grid(True, alpha=0.35)
        self.canvas_scsv = FigureCanvasTkAgg(self.fig_scsv, master=mid)
        self.canvas_scsv.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        info_fr = ttk.LabelFrame(mid, text="统计摘要")
        info_fr.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        info_fr.rowconfigure(0, weight=1)
        self.txt_scsv_info = scrolledtext.ScrolledText(info_fr, width=36, height=20, wrap=tk.WORD)
        self.txt_scsv_info.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def tab_scsv_import_csv(self):
        fn = filedialog.askopenfilename(
            title="选择光谱 CSV",
            filetypes=[("CSV", "*.csv"), ("所有文件", "*.*")],
        )
        if not fn:
            return
        self._scsv_csv_path = Path(fn)
        self.lab_scsv_file.config(text=self._scsv_csv_path.name, foreground="black")
        self._tab_scsv_compute_and_draw()

    def tab_scsv_redraw(self):
        if self._scsv_csv_path is None or not self._scsv_csv_path.is_file():
            messagebox.showwarning("提示", "请先「导入光谱 CSV」")
            return
        self._tab_scsv_compute_and_draw()

    def _tab_scsv_compute_and_draw(self) -> None:
        p = self._scsv_csv_path
        if p is None or not p.is_file():
            return
        try:
            df = load_spectral_export_csv(p)
            lam, means, stds, n_curves = spectral_csv_mean_std_curves(df)
        except Exception as e:
            messagebox.showerror("读取或统计失败", str(e))
            self._scsv_agg_wavelength_nm = None
            self._scsv_agg_mean = None
            self._scsv_agg_std = None
            self._scsv_agg_n_curves = 0
            return

        self._scsv_agg_wavelength_nm = np.asarray(lam, dtype=np.float64).copy()
        self._scsv_agg_mean = np.asarray(means, dtype=np.float64).copy()
        self._scsv_agg_std = np.asarray(stds, dtype=np.float64).copy()
        self._scsv_agg_n_curves = int(n_curves)

        self.ax_scsv.clear()
        self.ax_scsv.errorbar(
            lam,
            means,
            yerr=stds,
            fmt="-o",
            markersize=2,
            linewidth=1.1,
            capsize=2,
            capthick=0.9,
            elinewidth=0.85,
            color="C0",
            ecolor="C1",
            label="Mean ± SD",
        )
        self.ax_scsv.set_xlabel("Wavelength")
        self.ax_scsv.set_ylabel("Intensity")
        self.ax_scsv.grid(True, alpha=0.35)
        if n_curves > 1:
            self.ax_scsv.legend(loc="best", fontsize=8)
        self.fig_scsv.tight_layout()
        self.canvas_scsv.draw()

        self.txt_scsv_info.delete("1.0", tk.END)
        lam_min, lam_max = float(np.min(lam)), float(np.max(lam))
        n_lam = int(lam.size)
        info = (
            f"文件：{p}\n\n"
            f"光谱曲线条数（按 source_folder + segment_id）：{n_curves}\n"
            f"波长采样点数：{n_lam}\n"
            f"波长范围：{lam_min:.4f} – {lam_max:.4f}\n\n"
            f"纵轴为各条曲线在每一波长上的算术平均；\n"
            f"误差条为样本标准差（n>1 时 ddof=1，n=1 时为 0）。\n"
            f"不同立方体合并于同一 CSV 时，可按 source_folder 区分来源。\n\n"
            f"可使用「保存平均光谱与标准差…」自选文件夹与文件名导出汇总 CSV。\n"
        )
        self.txt_scsv_info.insert("1.0", info)

    def tab_scsv_save_mean_std_csv(self):
        """将当前图上统计得到的平均光谱与逐波长标准差导出为 CSV（自选路径与文件名）。"""
        lam = self._scsv_agg_wavelength_nm
        m = self._scsv_agg_mean
        s = self._scsv_agg_std
        if lam is None or m is None or s is None or lam.size == 0:
            messagebox.showwarning("提示", "请先导入光谱 CSV 并成功完成统计与绘图")
            return
        init_dir = Path.home()
        init_fn = "mean_std_spectrum.csv"
        src = self._scsv_csv_path
        if src is not None:
            init_dir = src.parent
            init_fn = f"{src.stem}_mean_std.csv"
        fp = filedialog.asksaveasfilename(
            title="保存平均光谱与标准差（CSV）",
            initialdir=str(init_dir),
            initialfile=init_fn,
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")],
        )
        if not fp:
            return
        out = Path(fp)
        if out.suffix.lower() != ".csv":
            out = out.with_suffix(".csv")
        try:
            df_out = pd.DataFrame(
                {
                    "wavelength_nm": np.asarray(lam, dtype=np.float64),
                    "mean_intensity": np.asarray(m, dtype=np.float64),
                    "std_intensity": np.asarray(s, dtype=np.float64),
                }
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            df_out.to_csv(out, index=False, encoding="utf-8-sig")
            messagebox.showinfo("已保存", str(out))
        except Exception as e:
            messagebox.showerror("错误", str(e))

    # --- Tab 2 ---
    def _build_tab2(self):
        top = ttk.Frame(self.tab2)
        top.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(top, text="导入伪彩色 PNG", command=self.tab2_open_rgb).pack(side=tk.LEFT)
        self.lab_tab2_cube = ttk.Label(top, text="立方体：未绑定")
        self.lab_tab2_cube.pack(side=tk.LEFT, padx=12)

        ctr = ttk.Frame(self.tab2)
        ctr.pack(fill=tk.BOTH, expand=True)
        self.fig_lb = Figure(figsize=(6.5, 5.5), dpi=100)
        self.ax_lb = self.fig_lb.add_subplot(111)
        self.ax_lb.axis("off")
        self.canvas_lb = FigureCanvasTkAgg(self.fig_lb, master=ctr)
        self.canvas_lb.get_tk_widget().pack(fill=tk.BOTH, expand=True, side=tk.LEFT)

        side = ttk.Frame(ctr)
        side.pack(fill=tk.Y, side=tk.LEFT, padx=6)
        slic_f = ttk.LabelFrame(side, text="SLIC（基于伪彩色图，与立方体空间对齐）")
        slic_f.pack(fill=tk.X)
        ttk.Button(slic_f, text="自动分割", command=self.tab2_run_slic).pack(fill=tk.X, pady=(0, 4))
        ttk.Label(slic_f, text="区域数").pack(anchor=tk.W)
        self.sp2_n = tk.StringVar(value="200")
        ttk.Entry(slic_f, textvariable=self.sp2_n, width=8).pack(fill=tk.X)
        ttk.Label(slic_f, text="紧凑度").pack(anchor=tk.W, pady=(4, 0))
        self.sp2_compact = tk.StringVar(value="10")
        ttk.Entry(slic_f, textvariable=self.sp2_compact, width=8).pack(fill=tk.X)
        ttk.Button(side, text="点击图像：为该超像素标注类别…", command=self.tab2_mode_hint).pack(fill=tk.X, pady=(8, 4))
        ttk.Button(side, text="保存当前图像标记", command=self.tab2_save_labels).pack(fill=tk.X)
        ttk.Button(side, text="重置当前图标注", command=self.tab2_clear_labels).pack(fill=tk.X, pady=4)
        self.log = scrolledtext.ScrolledText(side, width=34, height=18)
        self.log.pack(fill=tk.BOTH, expand=True)

        self.canvas_lb.mpl_connect("button_press_event", self.tab2_on_click)

    def tab2_mode_hint(self):
        messagebox.showinfo(
            "操作",
            "在左侧伪彩色图上单击超像素区块，输入类别名称；再次单击同一已标注块可取消该标注。\n"
            "未标注且在图中出现的分割块，在保存标记文件时将自动归为「"
            + TAB2_BACKGROUND_CLASS_NAME
            + "」。\n"
            "已标注的前景块会以红色半透明叠加显示；分割线基于当前伪彩图，与光谱立方体 (H,W) 一致时方可训练。",
        )

    def tab2_open_rgb(self):
        fn = filedialog.askopenfilename(filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("TIFF", "*.tif *.tiff"), ("任意", "*.*")])
        if not fn:
            return
        p = Path(fn)
        fold = p.parent
        ck = cube_io.find_cube_in_folder(fold, rgb_stem=p.stem)
        if ck is None:
            messagebox.showerror(
                "找不到立方体",
                f"未找到与本图匹配的「{p.stem}_hyperspectral_cube.npz」或其他约定命名的 NPZ。\n"
                f"文件夹：{fold}\n"
                "同目录下若有多个光谱立方体，请用「伪彩文件名 + _hyperspectral_cube.npz」配对。",
            )
            return
        try:
            self.tab2_rgb_path = p
            self.tab2_cube_folder = fold
            c, wl = cube_io.load_cube_npz(ck)
            self.cube = c
            self.wavelengths = wl
            from PIL import Image

            self.tab2_img = np.asarray(Image.open(p).convert("RGB"))
            self.lab_tab2_cube.config(text=f"立方体：{ck.name}")
            self.tab2_seg = None
            self.tab2_label_map = {}
            self.tab2_refresh_display()
            self.tab2_log(
                f"载入 {p.name}，cube {c.shape}，"
                f"与伪彩 H×W {'一致' if c.shape[:2] == self.tab2_img.shape[:2] else '不一致（请勿分割直至一致）'}",
            )
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def tab2_log(self, s: str):
        self.log.insert(tk.END, s + "\n")
        self.log.see(tk.END)

    def tab2_refresh_display(self) -> None:
        """在伪彩色底图上显示 SLIC 分割线（若有）及已标注块的红色半透明叠加。"""
        if self.tab2_img is None:
            return
        from skimage.segmentation import mark_boundaries

        base_u8 = np.asarray(self.tab2_img, dtype=np.uint8)
        if self.tab2_seg is None:
            self.ax_lb.clear()
            self.ax_lb.imshow(base_u8)
            self.ax_lb.axis("off")
            self.canvas_lb.draw()
            return
        base = base_u8.astype(np.float32) / 255.0
        marked = mark_boundaries(base, self.tab2_seg, mode="outer").astype(np.float32)
        rgb_u8 = np.clip(marked * 255.0, 0.0, 255.0).astype(np.uint8)
        if self.tab2_label_map:
            union = np.zeros(self.tab2_seg.shape[:2], dtype=bool)
            for sid in self.tab2_label_map:
                union |= self.tab2_seg == int(sid)
            if np.any(union):
                out = rgb_u8.astype(np.float32)
                tint = np.array([255.0, 0.0, 0.0], dtype=np.float32)
                alpha = 0.42
                out[union] = out[union] * (1.0 - alpha) + tint * alpha
                rgb_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
        self.ax_lb.clear()
        self.ax_lb.imshow(rgb_u8)
        self.ax_lb.axis("off")
        self.canvas_lb.draw()

    def tab2_run_slic(self):
        if self.tab2_img is None:
            messagebox.showwarning("提示", "请先导入伪彩色图像")
            return
        if self.cube is None:
            messagebox.showwarning("提示", "未加载光谱立方体，请从含 NPZ 的文件夹导入伪彩 PNG")
            return
        hi, wi = self.tab2_img.shape[:2]
        hc, wc = self.cube.shape[:2]
        if (hi, wi) != (hc, wc):
            messagebox.showerror(
                "空间尺寸不一致",
                f"伪彩色图尺寸为 (H,W)=({hi},{wi})，立方体为 ({hc},{wc})。\n"
                "请使用与光谱立方体同尺寸的伪彩色图，否则分割无法与光谱对齐。",
            )
            return
        try:
            n_seg = max(50, int(self.sp2_n.get()))
            cmpv = float(self.sp2_compact.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("参数错误", "「区域数」须为整数、「紧凑度」须为数字。")
            return
        try:
            seg = superpixel_graph.run_slic(self.tab2_img, n_segments=n_seg, compactness=cmpv)
            self.tab2_seg = seg
            self.tab2_refresh_display()
            self.tab2_log(
                f"SLIC（伪彩）：n_segments={n_seg}, compactness={cmpv}, 实际分割块数={int(seg.max()) + 1}，已与立方体 (H,W) 对齐"
            )
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def tab2_on_click(self, event):
        if getattr(self, "tab2_seg", None) is None:
            return
        if getattr(self, "tab2_img", None) is None:
            return
        if event.inaxes != self.ax_lb:
            return
        seg = self.tab2_seg
        x = int(np.clip(round(event.xdata), 0, seg.shape[1] - 1))
        y = int(np.clip(round(event.ydata), 0, seg.shape[0] - 1))
        sid = int(seg[y, x])
        if sid in self.tab2_label_map:
            old = self.tab2_label_map.pop(sid)
            self.tab2_refresh_display()
            self.tab2_log(f"已取消标注 seg {sid}（原类别：{old}）")
            return
        name = simpledialog.askstring("类别名称", f"分割块 {sid} 的类别（再次单击已标注块可取消）：")
        if name is None or name.strip() == "":
            return
        name = name.strip()
        self.tab2_label_map[sid] = name
        self.tab2_refresh_display()
        self.tab2_log(f"标注 seg {sid} -> {name}")

    def tab2_clear_labels(self):
        self.tab2_label_map.clear()
        self.tab2_refresh_display()
        self.tab2_log("已清空本图标注（未写入文件）；分割线仍保留")

    def tab2_save_labels(self):
        if self.tab2_rgb_path is None or self.tab2_seg is None or self.cube is None:
            messagebox.showwarning("提示", "请完成载入、分割与标注")
            return
        seg = np.asarray(self.tab2_seg)
        present = np.unique(seg.astype(np.int64, copy=False))
        if present.size == 0:
            messagebox.showwarning("提示", "分割图为空，无法保存")
            return
        unique_user_classes = sorted(
            {str(t).strip() for t in self.tab2_label_map.values() if str(t).strip()}
        )
        labeled_ids = {int(k) for k in self.tab2_label_map}
        bg = TAB2_BACKGROUND_CLASS_NAME
        has_unlabeled_tile = bool(np.any(~np.isin(present, list(labeled_ids))))
        if not unique_user_classes:
            class_names_list = [bg]
        elif has_unlabeled_tile and bg not in unique_user_classes:
            class_names_list = [bg] + sorted(unique_user_classes)
        else:
            class_names_list = sorted(unique_user_classes)
        name_to_idx = {n: i for i, n in enumerate(class_names_list)}
        max_id = int(seg.max())
        arr = np.full(max_id + 1, -1, dtype=np.int32)
        for pid in present:
            sid = int(pid)
            nm = self.tab2_label_map.get(sid)
            if nm is not None:
                nm = str(nm).strip()
                arr[sid] = int(name_to_idx[nm])
            else:
                arr[sid] = int(name_to_idx[bg])
        n_bg_tile = int(np.sum(~np.isin(present, list(labeled_ids))))
        out_dir = self.tab2_rgb_path.parent / "labeled_data"
        out_dir.mkdir(exist_ok=True)
        outp = out_dir / f"{self.tab2_rgb_path.stem}_labels.npz"
        payload = dict(
            seg=seg,
            labels_per_seg=arr,
            class_names=np.array(class_names_list, dtype=object),
            wavelengths=self.wavelengths,
            cube_path=str(
                cube_io.find_cube_in_folder(self.tab2_rgb_path.parent, rgb_stem=self.tab2_rgb_path.stem)
            ),
            rgb_source=str(self.tab2_rgb_path),
        )
        try:
            np.savez_compressed(str(outp), **payload)
            self.tab2_log(f"保存 {outp}，类别={class_names_list}，图中未手标超像素数（归为「{bg}」）={n_bg_tile}")
            messagebox.showinfo("保存", f"{outp}\n图中未标注块已归为「{bg}」：{n_bg_tile} 个超像素区域。")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    # --- Tab 3 ---
    def _build_tab3(self):
        top = ttk.Frame(self.tab3)
        top.pack(fill=tk.X, padx=6, pady=4)

        lf = ttk.LabelFrame(top, text="训练")
        lf.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        lf_row = ttk.Frame(lf)
        lf_row.pack(fill=tk.X, padx=2, pady=2)
        ttk.Button(lf_row, text="选择打标 NPZ 根目录", command=self.t3_pick_label_dir).pack(side=tk.LEFT, padx=2)
        self.btn_t3_train = ttk.Button(lf_row, text="启动训练…", command=self.t3_train)
        self.btn_t3_train.pack(side=tk.LEFT, padx=2)
        norm_row = ttk.Frame(lf)
        norm_row.pack(fill=tk.X, padx=8, pady=(2, 0))
        ttk.Label(norm_row, text="节点光谱预处理（逐波段 z-score 之前）：").pack(side=tk.LEFT)
        _sn0 = str(T3_NODE_SPECTRUM_SHAPE_NORM).strip().lower()
        if _sn0 not in ("none", "snv"):
            _sn0 = "snv"
        self.var_t3_spectrum_norm = tk.StringVar(value=_sn0)
        ttk.Radiobutton(norm_row, text="none（不做 SNV）", variable=self.var_t3_spectrum_norm, value="none").pack(
            side=tk.LEFT, padx=(8, 4)
        )
        ttk.Radiobutton(norm_row, text="SNV", variable=self.var_t3_spectrum_norm, value="snv").pack(side=tk.LEFT, padx=2)
        t3_pr = ttk.Frame(lf)
        t3_pr.pack(fill=tk.X, padx=10, pady=(0, 6))
        self.t3_train_prog = ttk.Progressbar(t3_pr, maximum=100, mode="determinate")
        self.t3_train_prog.pack(fill=tk.X)
        self.lab_t3_train_prog = ttk.Label(t3_pr, text="就绪", foreground="gray")
        self.lab_t3_train_prog.pack(anchor=tk.W)

        rf = ttk.LabelFrame(top, text="模型")
        rf.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(rf, text="保存模型到…", command=self.t3_save_model).pack(side=tk.LEFT, padx=2)
        ttk.Button(rf, text="加载模型…", command=self.t3_load_model_dialog).pack(side=tk.LEFT, padx=2)
        ttk.Label(
            rf,
            text="保存 .pt 时同目录附加：*_train_metrics.json、*_train_report.txt、*_train_loss.png、*_train_confusion.png（新训练模型）。",
            foreground="gray",
            wraplength=360,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, padx=4)

        bf = ttk.Frame(self.tab3)
        bf.pack(fill=tk.BOTH, expand=True, padx=6)

        lf2 = ttk.Frame(bf)
        lf2.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_inf = Figure(figsize=(7, 5), dpi=100)
        self.ax_inf = self.fig_inf.add_subplot(111)
        self.ax_inf.axis("off")
        self.canvas_inf = FigureCanvasTkAgg(self.fig_inf, master=lf2)
        self.canvas_inf.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        rt = ttk.Frame(bf)
        rt.pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(rt, text="选择待鉴别伪彩色 PNG", command=self.t3_pick_infer_image).pack(fill=tk.X)
        self.var_t3_use_saved_npz_seg = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            rt,
            text="沿用 labeled_data 同名 NPZ 的 seg",
            variable=self.var_t3_use_saved_npz_seg,
        ).pack(anchor=tk.W, pady=(4, 0))
        self.var_t3_binary_gate_bg = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            rt,
            text="二值门控：暗区超像素强制判为「背景」",
            variable=self.var_t3_binary_gate_bg,
        ).pack(anchor=tk.W, pady=(2, 0))
        ttk.Label(
            rt,
            text="按伪彩亮度二值；区域内亮像素占比过低则改判背景（阈值见常量 T3_INFER_BG_GATE_MIN_BRIGHT_FRAC）。",
            foreground="gray",
            wraplength=288,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 2))
        ttk.Label(
            rt,
            text=f"当前门控阈值：亮像素占比 < {T3_INFER_BG_GATE_MIN_BRIGHT_FRAC:g}。",
            foreground="gray",
            wraplength=288,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 2))

        sp3 = ttk.LabelFrame(rt, text="鉴别 SLIC（在伪彩色上分割，与立方体对齐）")
        sp3.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(sp3, text="区域数").pack(anchor=tk.W)
        self.t3_sp_n_seg = tk.StringVar(value="200")
        ttk.Entry(sp3, textvariable=self.t3_sp_n_seg, width=10).pack(fill=tk.X)
        ttk.Label(sp3, text="紧凑度").pack(anchor=tk.W, pady=(4, 0))
        self.t3_sp_compact = tk.StringVar(value="10")
        ttk.Entry(sp3, textvariable=self.t3_sp_compact, width=10).pack(fill=tk.X)
        self.var_vote = tk.StringVar(value="none")
        ttk.Label(rt, text="鉴别后精炼（默认先看模型裸输出）").pack(anchor=tk.W)
        ttk.Combobox(rt, textvariable=self.var_vote, values=["none", "otsu_cc"], width=14, state="readonly").pack(fill=tk.X)
        ttk.Label(
            rt,
            text="精炼选 none：叠色画布保留 SLIC 超像素分割线；otsu_cc 不画分割线且在二值前景内叠色。",
            foreground="gray",
            wraplength=260,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 2))

        cc3 = ttk.LabelFrame(rt, text="连通域二值（由伪彩色转灰度；亮为前景）")
        cc3.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(cc3, text="灰度阈值（留空/Otsu/自动=自动 Otsu）").pack(anchor=tk.W)
        self.var_t3_cc_thresh = tk.StringVar(value="")
        ttk.Entry(cc3, textvariable=self.var_t3_cc_thresh, width=10).pack(fill=tk.X)
        ttk.Label(cc3, text="0–255；与 Tab1 二值阈值同量纲", foreground="gray").pack(anchor=tk.W)
        self.var_t3_cc_otsu_ref = tk.StringVar(value="导入图像后点「预览」可显示 Otsu 参考值")
        ttk.Label(cc3, textvariable=self.var_t3_cc_otsu_ref, wraplength=260, justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 2))
        ttk.Button(cc3, text="预览：二值半透明叠加 SLIC 伪彩", command=self.t3_preview_binary_overlay).pack(fill=tk.X, pady=(2, 0))

        ttk.Button(rt, text="运行鉴别并可视化", command=self.t3_infer).pack(fill=tk.X, pady=(10, 0))
        ttk.Button(rt, text="保存鉴别效果图…（当前画布叠色）", command=self.t3_save_infer_result).pack(
            fill=tk.X, pady=(4, 0)
        )
        ttk.Label(rt, text="建议先预览叠加，满意后再鉴别", foreground="gray", wraplength=260).pack(anchor=tk.W, pady=(2, 0))
        self.t3_label_dir: Path | None = None

    def _build_tab_mosaic(self) -> None:
        """2 图各取 1/2 或 4 图各取 1/4 拼图，并联拼光谱立方体。"""
        fr = self.tab_mosaic
        hp = ttk.Frame(fr)
        hp.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(
            hp,
            text="为每张伪彩 PNG 自动在同目录查找光谱立方体 NPZ（与鉴别页规则相同）。",
            wraplength=820,
            justify=tk.LEFT,
        ).pack(anchor=tk.W)
        ttk.Label(
            hp,
            text="保存时写入 *_mosaic_layout.json；连通域分离模式另存 *_mosaic_tile_labels.npz（鉴别时优先用图源栅格）。",
            foreground="gray",
            wraplength=820,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(2, 0))

        mode_fr = ttk.LabelFrame(fr, text="拼接模式")
        mode_fr.pack(fill=tk.X, padx=8, pady=4)
        self.var_mosaic_n = tk.StringVar(value="2")
        r1 = ttk.Frame(mode_fr)
        r1.pack(anchor=tk.W)
        ttk.Radiobutton(r1, text="2 张：各取半幅/斜切等", variable=self.var_mosaic_n, value="2").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(r1, text="2 张：手绘圈选连通域·原位同尺寸", variable=self.var_mosaic_n, value="2cc").pack(
            side=tk.LEFT, padx=(0, 12)
        )
        ttk.Radiobutton(r1, text="4 张：各取 1/4 象限", variable=self.var_mosaic_n, value="4").pack(side=tk.LEFT)
        r2 = ttk.Frame(mode_fr)
        r2.pack(anchor=tk.W, pady=(4, 0))
        ttk.Label(r2, text="2 张时走向：").pack(side=tk.LEFT)
        self.var_mosaic_2_layout = tk.StringVar(value="lr")
        ttk.Radiobutton(r2, text="左右（图1 左半 + 图2 右半）", variable=self.var_mosaic_2_layout, value="lr").pack(
            side=tk.LEFT, padx=(4, 8)
        )
        ttk.Radiobutton(r2, text="上下（图1 上半 + 图2 下半）", variable=self.var_mosaic_2_layout, value="tb").pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Radiobutton(
            r2,
            text="45°斜切（左上—右下对角线，图1取含左上角一侧，图2另一侧）",
            variable=self.var_mosaic_2_layout,
            value="d45",
        ).pack(side=tk.LEFT)
        ttk.Label(
            mode_fr,
            text="4 张时布局：左上=图1，右上=图2，左下=图3，右下=图4（均从各自原图取对应象限）。",
            foreground="gray",
            wraplength=780,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(4, 0))

        cc_fr = ttk.LabelFrame(fr, text="二值参数（手绘圈连通域原位拼接时使用）")
        cc_fr.pack(fill=tk.X, padx=8, pady=(2, 4))
        ttk.Label(cc_fr, text="伪彩二值灰度阈值（留空=Otsu，与 Tab3 连通域阈值同量纲 0–255）").pack(anchor=tk.W)
        self.var_mosaic_cc_thresh = tk.StringVar(value="")
        ttk.Entry(cc_fr, textvariable=self.var_mosaic_cc_thresh, width=12).pack(anchor=tk.W)
        row_cc = ttk.Frame(cc_fr)
        row_cc.pack(fill=tk.X, pady=4)
        ttk.Label(row_cc, text="（并排间隙/外边距占位；原位同尺寸拼接不使用）", foreground="gray").pack(
            side=tk.LEFT, padx=(0, 10)
        )
        ttk.Label(row_cc, text="并排画布间隙(px)").pack(side=tk.LEFT)
        self.var_mosaic_cc_gap = tk.StringVar(value="14")
        ttk.Entry(row_cc, textvariable=self.var_mosaic_cc_gap, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Label(row_cc, text="并排外边距(px)").pack(side=tk.LEFT, padx=(12, 0))
        self.var_mosaic_cc_margin = tk.StringVar(value="12")
        ttk.Entry(row_cc, textvariable=self.var_mosaic_cc_margin, width=6).pack(side=tk.LEFT, padx=4)
        row_cc_ma = ttk.Frame(cc_fr)
        row_cc_ma.pack(fill=tk.X, pady=2)
        ttk.Label(
            row_cc_ma,
            text="连通域：前景面积与手绘交叠面积均须 ≥ (px)（噪声抑制）",
            wraplength=760,
            justify=tk.LEFT,
        ).pack(side=tk.LEFT)
        self.var_mosaic_cc_min_area = tk.StringVar(value="80")
        ttk.Entry(row_cc_ma, textvariable=self.var_mosaic_cc_min_area, width=8).pack(side=tk.LEFT, padx=6)
        row_cc2 = ttk.Frame(cc_fr)
        row_cc2.pack(fill=tk.X)
        ttk.Label(row_cc2, text="背景取自").pack(side=tk.LEFT)
        self.var_mosaic_cc_bg_src = tk.StringVar(value="1")
        ttk.Radiobutton(row_cc2, text="图1", variable=self.var_mosaic_cc_bg_src, value="1").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(row_cc2, text="图2", variable=self.var_mosaic_cc_bg_src, value="2").pack(side=tk.LEFT, padx=4)
        ttk.Label(row_cc2, text="背景小区域边长(px，在该图二值「暗区」内滑动取样）", foreground="gray").pack(
            side=tk.LEFT, padx=(12, 4)
        )
        self.var_mosaic_cc_patch = tk.StringVar(value="16")
        ttk.Entry(row_cc2, textvariable=self.var_mosaic_cc_patch, width=6).pack(side=tk.LEFT)
        ttk.Label(
            cc_fr,
            text="流程：选图1/图2 → 「加载到选区画布」→ 左右各自拖绘闭合曲线匹配连通域 → 「执行拼接并预览」。输出画布与左上角公共裁切同宽高；两区域保持原图中的像素坐标与连通域尺度，重叠处默认为图2。生成新光谱立方体与 *_mosaic_layout.json。",
            foreground="gray",
            wraplength=780,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(4, 0))

        # 操作栏置顶：避免多块 expand=True 的 Figure 画布把按钮挤出窗口底部而不可见。
        mosaic_act = ttk.Frame(fr)
        mosaic_act.pack(fill=tk.X, padx=8, pady=(6, 4))
        ttk.Button(mosaic_act, text="执行拼接并预览", command=self.mosaic_run_stitch).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(mosaic_act, text="保存拼接伪彩与立方体…", command=self.mosaic_save_outputs).pack(side=tk.LEFT)

        slots = ttk.LabelFrame(fr, text="伪彩图像与立方体")
        slots.pack(fill=tk.X, padx=8, pady=4)
        self.mosaic_path_labels: list[ttk.Label] = []
        for i in range(4):
            row = ttk.Frame(slots)
            row.pack(fill=tk.X, pady=2)
            ttk.Button(row, text=f"选择图{i + 1}", width=10, command=lambda k=i: self.mosaic_pick_image(k)).pack(
                side=tk.LEFT, padx=(0, 6)
            )
            lab = ttk.Label(row, text="（未选）", foreground="gray")
            lab.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.mosaic_path_labels.append(lab)

        pick_fr = ttk.LabelFrame(fr, text="图1 / 图2 手绘圈选与原位拼接预览（同一行）")
        pick_fr.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        rowp = ttk.Frame(pick_fr)
        rowp.pack(fill=tk.X)
        ttk.Button(rowp, text="加载图1/图2到选区画布", command=self.mosaic_cc_load_pick_canvas).pack(side=tk.LEFT, padx=2)
        ttk.Button(rowp, text="清空图1选区", command=lambda: self.mosaic_cc_clear_sel(0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(rowp, text="清空图2选区", command=lambda: self.mosaic_cc_clear_sel(1)).pack(side=tk.LEFT, padx=2)
        self.lab_cc_sel_status = ttk.Label(
            rowp, text="请先选两张图后加载画布；在各自图内拖绘手绘区域", foreground="gray"
        )
        self.lab_cc_sel_status.pack(side=tk.LEFT, padx=8)
        # 单行三列：图1、图2、拼接预览共用同一高度，避免下方再叠一块预览被压成细条。
        self.fig_cc_pick = Figure(figsize=(14.0, 4.05), dpi=100)
        self.ax_cc0 = self.fig_cc_pick.add_subplot(1, 3, 1)
        self.ax_cc1 = self.fig_cc_pick.add_subplot(1, 3, 2)
        self.ax_mosaic = self.fig_cc_pick.add_subplot(1, 3, 3)
        self.ax_cc0.axis("off")
        self.ax_cc1.axis("off")
        self.ax_mosaic.axis("off")
        self.canvas_cc_pick = FigureCanvasTkAgg(self.fig_cc_pick, master=pick_fr)
        self.canvas_cc_pick.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas_cc_pick.mpl_connect("button_press_event", self._mosaic_cc_mouse_press)
        self.canvas_cc_pick.mpl_connect("motion_notify_event", self._mosaic_cc_mouse_motion)
        self.canvas_cc_pick.mpl_connect("button_release_event", self._mosaic_cc_mouse_release)
        self._mosaic_cc_empty_pick_axes()

    def _t3_infer_canvas_margins(self, *, legend_side: bool) -> None:
        """鉴别图右侧图例：为图例腾出空间；预览时铺满画布。"""
        if legend_side:
            self.fig_inf.subplots_adjust(left=0.04, bottom=0.06, right=0.62, top=0.94)
        else:
            self.fig_inf.subplots_adjust(left=0.02, bottom=0.02, right=0.98, top=0.98)

    def t3_pick_label_dir(self):
        d = filedialog.askdirectory(
            title="选择打标数据根目录（将递归载入所有 *_labels.npz）",
        )
        if d:
            self.t3_label_dir = Path(d)
            messagebox.showinfo("标记目录", str(self.t3_label_dir))

    @staticmethod
    def _t3_class_weights_np(y_flat: np.ndarray, n_class: int) -> np.ndarray:
        """类别权重：``w ∝ (N/(C·n_c))^p``（``p=T3_CE_WEIGHT_POWER``），再按中位数可选封顶。

        ``y_flat`` 为整型 1D 标签 ∈ [0, C)。训练线程内 ``torch.from_numpy``。
        """
        nc = int(max(n_class, 1))
        yv = np.clip(np.asarray(y_flat, dtype=np.int64).ravel(), 0, max(0, nc - 1))
        bc = np.bincount(yv, minlength=nc).astype(np.float64)
        denom = float(max(nc, 1))
        n = float(bc.sum())
        if n <= 1e-12:
            return np.ones(nc, dtype=np.float32)
        ratio = n / (denom * np.maximum(bc, 1.0))
        pwr = float(T3_CE_WEIGHT_POWER)
        if pwr <= 1e-12:
            w = np.ones(nc, dtype=np.float64)
        else:
            w = np.power(ratio, float(np.clip(pwr, 1e-6, 3.0)))
        cap_m = float(T3_CE_WEIGHT_CAP_OVER_MEDIAN)
        if cap_m > 1e-6:
            med = float(np.median(w))
            if med > 1e-12:
                w = np.minimum(w, med * cap_m)
        w = w / max(float(np.mean(w)), 1e-12)
        return w.astype(np.float32)

    @staticmethod
    def _t3_equal_class_mean_ce(logits, y_t, *, label_smoothing: float):
        """对每类 *c* 先在 ``y=c`` 的子集上取 CE 均值，再对类别算术平均——与类内样本计数解耦。"""
        import torch
        import torch.nn.functional as F

        C = int(logits.size(-1))
        ys = y_t.long().reshape(-1)
        ls = float(label_smoothing)
        ls_kw: dict = {}
        if ls > 1e-12:
            try:
                torch.nn.CrossEntropyLoss(label_smoothing=ls)
            except TypeError:
                pass
            else:
                ls_kw["label_smoothing"] = ls
        parts: list = []
        for c in range(C):
            m = ys == c
            if not m.any():
                continue
            parts.append(F.cross_entropy(logits[m], ys[m], reduction="mean", **ls_kw))
        if not parts:
            return logits.sum() * 0.0
        return torch.stack(parts).mean()

    @staticmethod
    def _t3_confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, n_class: int) -> np.ndarray:
        """混淆矩阵 [标注类, 预测类] 计数。"""
        nc = int(max(n_class, 1))
        yt = np.clip(np.asarray(y_true, dtype=np.int64).ravel(), 0, nc - 1)
        yp = np.clip(np.asarray(y_pred, dtype=np.int64).ravel(), 0, nc - 1)
        cm = np.zeros((nc, nc), dtype=np.int64)
        np.add.at(cm, (yt, yp), 1)
        return cm

    @staticmethod
    def _t3_write_train_artifacts(ckpt_path: Path, bundle: dict) -> str:
        """在 .pt 同目录写入指标 JSON、文本报告、loss 曲线与混淆矩阵图。"""
        ckpt_path = Path(ckpt_path)
        base = ckpt_path.with_suffix("")
        written: list[str] = []
        loss_hist = bundle.get("train_loss_history")
        if loss_hist is None:
            return "未找到训练损失曲线（可能为旧模型），仅保存了 .pt。"
        lh = np.asarray(loss_hist, dtype=np.float64).ravel()
        ncls = int(bundle.get("n_classes", 1))
        cnames = [str(x) for x in np.asarray(bundle.get("class_names", [])).tolist()]
        acc = float(bundle.get("train_accuracy", float("nan")))
        cm = bundle.get("train_confusion_matrix")
        report_txt = str(bundle.get("train_report_text", "")).strip()

        metrics: dict = {
            "checkpoint": ckpt_path.name,
            "epochs": int(bundle.get("train_epochs", lh.size)),
            "train_lr": float(bundle.get("train_lr", 0.0)),
            "train_loss_last": float(lh[-1]) if lh.size else None,
            "train_loss_min": float(np.min(lh)) if lh.size else None,
            "train_accuracy": acc,
            "n_classes": ncls,
            "class_names": cnames,
            "loss_mode": str(bundle.get("train_loss_mode", "")),
        }
        if isinstance(cm, np.ndarray):
            metrics["confusion_matrix"] = cm.astype(int).tolist()
        elif cm is not None:
            metrics["confusion_matrix"] = np.asarray(cm, dtype=np.int64).astype(int).tolist()

        jpath = Path(str(base) + "_train_metrics.json")
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        written.append(str(jpath))

        txt_lines = [
            "GCN 模型训练摘要（与上述 JSON / 图表同前缀）",
            f"检查点: {ckpt_path.name}",
            f"训练轮数: {metrics['epochs']}  学习率: {metrics['train_lr']}",
            f"末轮 loss: {metrics['train_loss_last']}  最小 loss: {metrics['train_loss_min']}",
            f"训练集整体准确率: {acc:.6f}" if np.isfinite(acc) else "训练集整体准确率: n/a",
            "",
            "类别名: " + ", ".join(cnames),
            "",
            "混淆矩阵 [行=标注, 列=预测]:",
        ]
        if isinstance(cm, np.ndarray) and cm.ndim == 2:
            txt_lines.append(np.array2string(cm, max_line_width=120))
        txt_lines.append("")
        if report_txt:
            txt_lines.append("数据与损失说明:")
            txt_lines.append(report_txt)

        tpath = Path(str(base) + "_train_report.txt")
        tpath.write_text("\n".join(txt_lines), encoding="utf-8")
        written.append(str(tpath))

        fig1, ax1 = plt.subplots(figsize=(6.0, 3.6))
        ax1.plot(np.arange(len(lh)) + 1.0, lh, color="#1565c0", linewidth=1.2)
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("training loss")
        ax1.grid(True, alpha=0.25)
        ax1.set_title("训练损失曲线")
        fig1.tight_layout()
        p_loss = Path(str(base) + "_train_loss.png")
        fig1.savefig(str(p_loss), dpi=120)
        plt.close(fig1)
        written.append(str(p_loss))

        if isinstance(cm, np.ndarray) and cm.ndim == 2 and cm.size:
            fig2, ax2 = plt.subplots(figsize=(max(4.2, 0.42 * ncls + 3), max(3.8, 0.42 * ncls + 2)))
            im = ax2.imshow(cm.astype(float), cmap="Blues", aspect="auto")
            ax2.set_xticks(np.arange(ncls))
            ax2.set_yticks(np.arange(ncls))
            if cnames and len(cnames) == ncls:
                ax2.set_xticklabels(cnames, rotation=35, ha="right", fontsize=8)
                ax2.set_yticklabels(cnames, fontsize=8)
            ax2.set_xlabel("预测类")
            ax2.set_ylabel("标注类")
            plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
            fig2.tight_layout()
            p_cm = Path(str(base) + "_train_confusion.png")
            fig2.savefig(str(p_cm), dpi=120)
            plt.close(fig2)
            written.append(str(p_cm))

        return "一并写入：" + "\n".join(written)

    def _t3_schedule_train_prog(self, cur: int, total: int, msg: str) -> None:
        """从工作线程调用：在主线程刷新进度条（cur 为已完成步数，total 为总步数）。"""
        den = max(1, int(total))

        def ui() -> None:
            try:
                self.t3_train_prog["value"] = min(100.0, 100.0 * float(min(cur, den)) / float(den))
                self.lab_t3_train_prog.config(text=f"{msg}  [{min(cur, den)}/{den}]")
            except tk.TclError:
                pass

        try:
            self._main_window.after(0, ui)
        except tk.TclError:
            pass

    @staticmethod
    def _t3_apply_fg_bg_node_cap_on_subgraph(
        F: np.ndarray,
        y_rows: np.ndarray,
        pairs: np.ndarray,
        *,
        bg_gid: int | None,
        rng: np.random.Generator,
        ratio_cap: float,
        cap_floor: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """对单张子图的前景/背景节点做欠采样（仅剪掉部分「背景」行），并同步修剪边列表。

        若图中无前景标注节点（只剩背景或未启用背景 gid），返回 ``None`` 表示该子图不参加训练。"""
        ee = np.asarray(pairs, dtype=np.int64)
        if ee.size == 0:
            ee = np.zeros((0, 2), dtype=np.int64)
        if bg_gid is None:
            return F.copy(), y_rows.copy(), ee
        fg = np.flatnonzero(y_rows != int(bg_gid))
        bg_idx = np.flatnonzero(y_rows == int(bg_gid))
        if fg.size == 0:
            return None
        if bg_idx.size <= 0:
            return F.copy(), y_rows.copy(), ee
        cap_bg = max(int(cap_floor), int(np.ceil(float(max(1, int(fg.size))) * float(ratio_cap))))
        if bg_idx.size <= cap_bg:
            return F.copy(), y_rows.copy(), ee
        keep_bg = rng.choice(bg_idx, size=int(cap_bg), replace=False)
        sel = np.sort(np.concatenate([fg, keep_bg.astype(np.int64)]))
        dense = {int(s): i for i, s in enumerate(sel.tolist())}
        F2 = F[sel]
        y2 = y_rows[sel]
        uniq_pairs: set[tuple[int, int]] = set()
        for ei in ee:
            if ei.size < 2:
                continue
            a, b = int(ei[0]), int(ei[1])
            ra = dense.get(a)
            rb = dense.get(b)
            if ra is None or rb is None:
                continue
            if ra == rb:
                continue
            if ra > rb:
                ra, rb = rb, ra
            uniq_pairs.add((ra, rb))
        out_e = np.array(sorted(uniq_pairs), dtype=np.int64) if uniq_pairs else np.zeros((0, 2), dtype=np.int64)
        return F2, y2, out_e

    @staticmethod
    def _t3_induced_subgraph_keep(
        F: np.ndarray,
        y: np.ndarray,
        edges: np.ndarray,
        keep: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """对已构图子图按下标 ``keep`` 取诱导子图，并同步重写边表中节点编号。"""
        kk = np.flatnonzero(np.asarray(keep, dtype=bool).ravel())
        if kk.size == 0:
            return None
        dens = {int(o): ni for ni, o in enumerate(kk.tolist())}
        fn = np.asarray(F, dtype=np.float32)[kk]
        yn = np.asarray(y, dtype=np.int64)[kk]
        ee = np.asarray(edges, dtype=np.int64)
        if ee.size == 0:
            en = np.zeros((0, 2), dtype=np.int64)
        else:
            st: set[tuple[int, int]] = set()
            for ei in ee:
                if ei.size < 2:
                    continue
                ra = dens.get(int(ei[0]))
                rb = dens.get(int(ei[1]))
                if ra is None or rb is None or ra == rb:
                    continue
                if ra > rb:
                    ra, rb = rb, ra
                st.add((ra, rb))
            en = np.array(sorted(st), dtype=np.int64) if st else np.zeros((0, 2), dtype=np.int64)
        return fn, yn, en

    @staticmethod
    def _t3_balance_graph_chunks_by_class_targets(
        chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        n_class: int,
        *,
        balance_mode: str,
        rng: np.random.Generator,
        class_names: list[str],
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], str]:
        """对 ``(F,y,edges)`` 拼接后的全集按类别裁剪节点并重建每张小子图。"""
        if not chunks:
            return [], ""
        mode = str(balance_mode).strip().lower().replace("-", "_")
        fs = [c[0] for c in chunks]
        ys = [c[1] for c in chunks]
        es = [c[2] for c in chunks]
        y_cat = np.concatenate([np.asarray(v, dtype=np.int64).ravel() for v in ys])
        nc = max(1, int(n_class))
        y_clip = np.clip(y_cat, 0, nc - 1)
        bc = np.bincount(y_clip, minlength=nc)
        pos = bc[bc > 0]
        if pos.size == 0:
            return chunks, ""
        if mode in ("median", "median_class"):
            cap = max(1, int(np.floor(float(np.median(pos.astype(np.float64))))))
        elif mode in ("min", "min_class", "least_class"):
            cap = int(np.min(pos))
        else:
            cap = int(np.min(pos))
        keep = np.zeros_like(y_clip, dtype=np.bool_)
        for c_i in range(nc):
            gx = np.flatnonzero(y_clip == int(c_i))
            if gx.size == 0:
                continue
            take = min(int(gx.size), int(cap))
            if take >= int(gx.size):
                sel = gx
            else:
                sel = rng.choice(gx, size=int(take), replace=False)
            keep[sel] = True
        n_before = int(y_cat.shape[0])
        before_map = dict(zip(class_names, bc.astype(int).tolist()))
        offs = np.zeros(len(fs) + 1, dtype=np.int64)
        offs[1:] = np.cumsum(np.array([int(f.shape[0]) for f in fs], dtype=np.int64))
        rebuilt: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for ii in range(len(fs)):
            s_i, e_i = int(offs[ii]), int(offs[ii + 1])
            loc = keep[s_i:e_i]
            rr = HsiWorkbench._t3_induced_subgraph_keep(fs[ii], ys[ii], es[ii], loc)
            if rr is None:
                continue
            rebuilt.append(rr)
        if not rebuilt:
            raise RuntimeError(
                "全局类别均衡后已无训练节点；可降低采样强度或将 T3_GLOBAL_NODE_BALANCE_BEFORE_TRAIN=False。"
            )
        y2 = np.concatenate([r[1] for r in rebuilt], axis=0)
        bc_a = np.bincount(np.clip(y2, 0, nc - 1), minlength=nc)
        dropped = max(0, n_before - int(y2.shape[0]))
        line = (
            f"全局节点类别均衡「{balance_mode}」：每类目标上限≈{cap} "
            + f"(合并后总节点 {n_before} → {int(y2.shape[0])}，砍掉约 {dropped}); "
            + f"各计数 {before_map} → {dict(zip(class_names, bc_a.astype(int).tolist()))}。"
        )
        return rebuilt, line

    def t3_collect_labels(
        self,
        *,
        progress: Callable[[int, int, str], None] | None = None,
        total_steps: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[str], str]:
        if self.t3_label_dir is None:
            raise RuntimeError("未选择标记目录")
        files = sorted(self.t3_label_dir.glob("**/*_labels.npz"))
        if not files:
            raise RuntimeError("目录中无 *_labels.npz")
        cur_holder = {"c": 0}

        def tick(msg: str) -> None:
            if progress is None or total_steps is None:
                return
            cur_holder["c"] += 1
            c = min(cur_holder["c"], int(total_steps))
            progress(c, int(total_steps), msg)

        if progress is not None and total_steps is not None:
            progress(0, int(total_steps), "开始载入标注数据…")

        name_set: set[str] = set()
        for fp in files:
            d = np.load(str(fp), allow_pickle=True)
            labs = np.asarray(d["labels_per_seg"]).ravel()
            cnames = [str(x).strip() for x in d["class_names"].tolist()]
            for sid in range(int(labs.shape[0])):
                Li = int(labs[sid])
                if Li < 0:
                    continue
                name_set.add(cnames[Li])
            tick(f"读取类别摘要 · {fp.name}")
        if not name_set:
            raise RuntimeError("未发现任何已标注类别，请确认 labels_per_seg 与 class_names 一致")

        name_candidates = sorted(name_set)
        ctr: Counter[str] = Counter()
        for fp in files:
            d = np.load(str(fp), allow_pickle=True)
            seg = np.asarray(d["seg"])
            lab = np.asarray(d["labels_per_seg"]).ravel()
            cnames = [str(x).strip() for x in d["class_names"].tolist()]
            cube_p = Path(str(d["cube_path"]))
            cube, _ = cube_io.load_cube_npz(cube_p)
            if cube.shape[-1] != len(np.asarray(d["wavelengths"])):
                raise RuntimeError(f"{fp.name}: 立方体波段数与标记文件 wavelengths 不符")
            _feats, ids = superpixel_graph.region_mean_spectra(cube, seg)
            for _k, sid in enumerate(ids):
                Li = int(lab[int(sid)])
                if Li < 0:
                    continue
                ctr[cnames[Li]] += 1
            tick(f"统计各类节点 · {fp.name}")

        dropped_rare = sorted(n for n in name_candidates if ctr[n] < T3_MIN_SAMPLES_PER_CLASS)
        global_names = sorted(n for n in name_candidates if ctr[n] >= T3_MIN_SAMPLES_PER_CLASS)
        if not global_names:
            raise RuntimeError(
                f"在阈值（每类最少 {T3_MIN_SAMPLES_PER_CLASS} 个有标注的超像素节点）过滤后已无可用类别，"
                f"请先增加稀有类标注或下调常量 T3_MIN_SAMPLES_PER_CLASS。"
            )
        name_to_gid = {n: i for i, n in enumerate(global_names)}
        bg_gid_infer = name_to_gid.get(TAB2_BACKGROUND_CLASS_NAME)
        rng = np.random.default_rng(int(T3_TRAIN_GRAPH_RNG_SEED))

        report_lines: list[str] = []
        if dropped_rare:
            report_lines.append(
                f"已跳过样本过少类别（全局计数 < {T3_MIN_SAMPLES_PER_CLASS}）：{', '.join(dropped_rare)}"
            )

        chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        n_bg_removed = 0
        n_grap_skip_only_bg = 0

        for fp in files:
            d = np.load(str(fp), allow_pickle=True)
            seg = d["seg"]
            lab = d["labels_per_seg"]
            cnames = [str(x).strip() for x in d["class_names"].tolist()]
            cube_p = Path(str(d["cube_path"]))
            cube, _ = cube_io.load_cube_npz(cube_p)
            if cube.shape[-1] != len(np.asarray(d["wavelengths"])):
                raise RuntimeError(f"{fp.name}: 立方体波段数与标记文件 wavelengths 不符")
            feats, ids = superpixel_graph.region_mean_spectra(cube, seg)
            pseudo_gray = superpixel_graph.cube_spatial_mean_gray_rgb(cube)
            adj_seg = superpixel_graph.build_adjacency(seg, pseudo_gray)
            ylist = []
            valid = []
            for k, sid in enumerate(ids):
                Li = int(lab[int(sid)])
                if Li < 0:
                    continue
                nm = str(cnames[Li]).strip()
                if nm not in name_to_gid:
                    continue
                ylist.append(int(name_to_gid[nm]))
                valid.append(k)
            if not valid:
                tick(f"构图 · {fp.name}（无有效标注节点，已跳过）")
                continue
            F = feats[valid]
            yv = np.array(ylist, dtype=np.int64)
            sub_ids = ids[valid]
            id_map = {int(old): new for new, old in enumerate(sub_ids)}
            lab_edges: list[tuple[int, int]] = []
            for a_s, b_s in adj_seg:
                a_s = int(a_s)
                b_s = int(b_s)
                ia = id_map.get(a_s)
                ib = id_map.get(b_s)
                if ia is None or ib is None:
                    continue
                if ia == ib:
                    continue
                if ia > ib:
                    ia, ib = ib, ia
                lab_edges.append((ia, ib))
            sub_adj = np.array(sorted(set(lab_edges)), dtype=np.int64) if lab_edges else np.zeros((0, 2), dtype=np.int64)

            cap_res = self._t3_apply_fg_bg_node_cap_on_subgraph(
                F,
                yv,
                sub_adj,
                bg_gid=bg_gid_infer,
                rng=rng,
                ratio_cap=float(T3_BG_SUBSAMPLE_TO_FG_RATIO),
                cap_floor=int(T3_BG_SUBSAMPLE_MIN_CAP),
            )
            if cap_res is None:
                tick(f"构图 · {fp.name}（仅背景或无可训练前景，已跳过）")
                n_grap_skip_only_bg += 1
                continue
            F2, y2, sub_adj_c = cap_res
            if F2.shape[0] != F.shape[0]:
                n_bg_removed += int(F.shape[0] - F2.shape[0])
            chunks.append((np.asarray(F2, dtype=np.float32), np.asarray(y2, dtype=np.int64), np.asarray(sub_adj_c, dtype=np.int64)))
            tick(f"构图与特征 · {fp.name}")

        if not chunks:
            raise RuntimeError(
                "无有效训练子图：可能全部为「背景-only」或对稀有类的过滤过猛，请新增跨类标注或减小 T3_MIN_SAMPLES_PER_CLASS。"
            )
        report_lines.append(
            f"训练类别（{len(global_names)} 类）：{'、'.join(global_names)}。\n"
            f"前景/背景均衡：每张图存在「背景」类时，背景节点上限为 max(T3_BG_SUBSAMPLE_MIN_CAP="
            f"{T3_BG_SUBSAMPLE_MIN_CAP}, ⌈{T3_BG_SUBSAMPLE_TO_FG_RATIO:g} × 图中前景节点数⌉)；"
            f"跳过仅为背景或无前景的训练子图次数：{n_grap_skip_only_bg}。"
        )
        if n_bg_removed > 0:
            report_lines.append(
                f"本轮累计随机剪掉背景节点约 {n_bg_removed}（固定随机种子 {T3_TRAIN_GRAPH_RNG_SEED}）。"
            )

        if bool(T3_GLOBAL_NODE_BALANCE_BEFORE_TRAIN):
            rng_bal = np.random.default_rng(int(T3_TRAIN_GRAPH_RNG_SEED) + 9001)
            chunks, glob_bal_line = self._t3_balance_graph_chunks_by_class_targets(
                chunks,
                len(global_names),
                balance_mode=str(T3_GLOBAL_NODE_BALANCE_MODE),
                rng=rng_bal,
                class_names=list(global_names),
            )
            report_lines.append(glob_bal_line)

        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        adjs: list[np.ndarray] = []
        for F_b, y_b, ed_b in chunks:
            nb = int(F_b.shape[0])
            xs.append(F_b)
            ys.append(y_b)
            adjs.append(superpixel_graph.adjacency_to_symmetric(np.asarray(ed_b, dtype=np.int64), nb))

        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        return X, y, adjs, global_names, "\n".join(report_lines)

    def t3_train(self):
        if self._t3_train_busy:
            messagebox.showinfo("提示", "训练正在进行，请稍候。")
            return
        if self.t3_label_dir is None:
            messagebox.showwarning("提示", "请先选择打标 NPZ 根目录")
            return
        files_pre = sorted(self.t3_label_dir.glob("**/*_labels.npz"))
        if not files_pre:
            messagebox.showerror("训练失败", "目录中无 *_labels.npz")
            return

        self._t3_train_busy = True
        try:
            self.btn_t3_train.config(state=tk.DISABLED)
        except tk.TclError:
            pass
        self.t3_train_prog["value"] = 0.0
        self.lab_t3_train_prog.config(text="准备训练…", foreground="darkorange")

        try:
            shape_mode_pick = str(self.var_t3_spectrum_norm.get()).strip().lower()
        except (tk.TclError, AttributeError):
            shape_mode_pick = "snv"
        if shape_mode_pick not in ("none", "snv"):
            shape_mode_pick = "snv"

        epochs_run = int(max(80, min(800, int(T3_TRAIN_EPOCHS))))
        nf_files = len(files_pre)
        total_steps = max(1, 3 * nf_files + epochs_run)
        root = self._main_window

        def worker() -> None:
            err: Exception | None = None
            bundle: dict | None = None
            gnames: list[str] | None = None
            train_notes = ""

            try:

                def prog(cur: int, tot: int, msg: str) -> None:
                    self._t3_schedule_train_prog(cur, tot, msg)

                X, y, adjs, global_names, train_report = self.t3_collect_labels(
                    progress=prog,
                    total_steps=total_steps,
                )
                train_notes = (train_report or "").strip()
                n_class = len(global_names)
                in_dim = int(X.shape[1])
                import torch

                dropout_tr = 0.12
                std_on = bool(T3_STANDARDIZE_NODE_FEATURES)
                X_np = np.asarray(X, dtype=np.float32)
                shape_mode = shape_mode_pick
                X_np = preprocess.normalize_hs_node_spectra(X_np, shape_mode)
                if std_on:
                    mu = np.mean(X_np, axis=0, dtype=np.float64).astype(np.float32)
                    s = np.std(X_np, axis=0, dtype=np.float64).astype(np.float32)
                    if X_np.shape[0] < 2:
                        s = np.ones(in_dim, dtype=np.float32)
                    s = np.maximum(s, 1e-5).astype(np.float32)
                    X_used = ((X_np - mu) / s).astype(np.float32)
                else:
                    mu = np.zeros(in_dim, dtype=np.float32)
                    s = np.ones(in_dim, dtype=np.float32)
                    X_used = X_np.copy()

                hid = max(64, min(160, int(in_dim * 2)))
                model = GCN2Layer(
                    in_dim,
                    hidden=hid,
                    n_classes=n_class,
                    dropout=float(dropout_tr),
                    msg_mix_init_logit=float(T3_GCN_MSG_MIX_INIT_LOGIT),
                )
                lr = float(np.clip(T3_TRAIN_LR, 1e-6, 0.06))
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
                X_t = torch.from_numpy(X_used).float()
                y_t = torch.from_numpy(y)
                label_smooth_global = float(np.clip(T3_CE_LABEL_SMOOTHING, 0.0, 0.5))
                loss_mode = str(T3_TRAIN_LOSS_MODE).strip().lower()
                bc_np = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_class)
                cnt_map = dict(zip(global_names, bc_np.astype(int).tolist()))

                ce_note = ""
                loss_fn: object | None = None
                if loss_mode == "weighted_ce":
                    ce_w = None
                    if bool(T3_USE_CLASS_WEIGHTED_CE):
                        ce_w = torch.from_numpy(self._t3_class_weights_np(y, n_class))
                    ls = label_smooth_global
                    loss_kw: dict = {}
                    if ce_w is not None:
                        loss_kw["weight"] = ce_w
                    if ls > 1e-6:
                        loss_kw["label_smoothing"] = ls
                    try:
                        loss_fn = torch.nn.CrossEntropyLoss(**loss_kw)
                    except TypeError:
                        loss_kw.pop("label_smoothing", None)
                        loss_fn = torch.nn.CrossEntropyLoss(**loss_kw)
                        ls = 0.0
                    if bool(T3_USE_CLASS_WEIGHTED_CE) and ce_w is not None:
                        w_np = self._t3_class_weights_np(y, n_class)
                        ce_note = (
                            "\n损失：weighted CE，w∝r^"
                            + f"{float(T3_CE_WEIGHT_POWER):g}"
                            + ("+中位数封顶" if float(T3_CE_WEIGHT_CAP_OVER_MEDIAN) > 1e-6 else "")
                            + f"；各类计数 {cnt_map}；权重≈{np.round(w_np, 4).tolist()}。"
                        )
                    else:
                        ce_note = f"\n损失：PyTorch CE（均匀或未加权）；各类计数 {cnt_map}。"
                    if ls > 1e-6:
                        ce_note += f" Label smoothing={ls:g}。"
                else:
                    ce_note = (
                        f"\n损失：equal_class_mean_ce（各类子集 CE 均值再对类平均，与该类节点数无关；"
                        + f"缓解「全是背景」）。各类计数 {cnt_map}。"
                    )
                    if label_smooth_global > 1e-6:
                        ce_note += f" Label smoothing={label_smooth_global:g}（若不支持则静默忽略）。"
                train_notes = (train_notes or "").strip() + ce_note
                train_notes += (
                    "\n特征：逐波段标准化（均值/σ 存入模型）。" if std_on else "\n特征：未启用逐波段标准化。"
                )
                train_notes += f"\n节点谱形预处理（本次训练所选）: {shape_mode or 'none'}（none | SNV；在 z-score 前）。"
                train_notes += f"\n网络：GCN 首层可学习混合（smooth/原始谱）；初 mix_logit={float(T3_GCN_MSG_MIX_INIT_LOGIT)}。"
                big_adj = np.zeros((X.shape[0], X.shape[0]), dtype=np.float32)
                off = 0
                for A in adjs:
                    n_i = int(A.shape[0])
                    big_adj[off : off + n_i, off : off + n_i] = A
                    off += n_i
                A_t = torch.from_numpy(big_adj).float()
                model.train()
                loss_hist: list[float] = []
                for epoch in range(epochs_run):
                    opt.zero_grad()
                    logits = model(X_t, A_t)
                    if loss_fn is not None:
                        loss = loss_fn(logits, y_t)
                    else:
                        loss = self._t3_equal_class_mean_ce(
                            logits, y_t, label_smoothing=label_smooth_global
                        )
                    loss.backward()
                    opt.step()
                    loss_hist.append(float(loss.detach().float().cpu().item()))
                    prog(
                        3 * nf_files + epoch + 1,
                        total_steps,
                        f"训练中 epoch {epoch + 1}/{epochs_run}",
                    )
                model.eval()
                train_acc = 0.0
                train_cm_np = np.zeros((n_class, n_class), dtype=np.int64)
                with torch.no_grad():
                    logits_eval = model(X_t, A_t)
                    pred_tr = np.asarray(logits_eval.argmax(dim=-1).detach().cpu().numpy(), dtype=np.int64).ravel()
                y_numpy = np.asarray(y, dtype=np.int64).ravel()
                m = min(pred_tr.shape[0], y_numpy.shape[0])
                if m > 0:
                    train_acc = float(np.mean(pred_tr[:m] == y_numpy[:m]))
                    train_cm_np = self._t3_confusion_matrix_np(y_numpy[:m], pred_tr[:m], n_class)

                bundle = {
                    "state": model.state_dict(),
                    "in_dim": in_dim,
                    "hidden": hid,
                    "n_classes": n_class,
                    "class_names": np.array(global_names, dtype=object),
                    "train_loss_mode": loss_mode,
                    "dropout": float(dropout_tr),
                    "feat_standardized": std_on,
                    "feat_mu": mu,
                    "feat_std": s,
                    "spectrum_shape_norm": shape_mode or "none",
                    "gcn_msg_mix_init": float(T3_GCN_MSG_MIX_INIT_LOGIT),
                    "train_loss_history": np.asarray(loss_hist, dtype=np.float32),
                    "train_epochs": int(epochs_run),
                    "train_lr": float(lr),
                    "train_accuracy": float(train_acc),
                    "train_confusion_matrix": train_cm_np,
                    "train_report_text": train_notes.strip(),
                }
                gnames = list(global_names)
                prog(total_steps, total_steps, "训练完成")
            except Exception as e:
                err = e

            def finish() -> None:
                self._t3_train_busy = False
                try:
                    self.btn_t3_train.config(state=tk.NORMAL)
                except tk.TclError:
                    pass
                if err is not None:
                    self.t3_train_prog["value"] = 0.0
                    self.lab_t3_train_prog.config(text=f"失败：{err}", foreground="red")
                    messagebox.showerror("训练失败", str(err))
                else:
                    if bundle is not None:
                        self._model_bundle = bundle
                    self.lab_t3_train_prog.config(text="训练完成（可保存模型）", foreground="gray")
                    self.t3_train_prog["value"] = 100.0
                    msg_box = f"完成，类别：{gnames}"
                    if train_notes.strip():
                        msg_box += "\n\n" + train_notes.strip()
                    messagebox.showinfo("训练", msg_box)

            try:
                root.after(0, finish)
            except tk.TclError:
                self._t3_train_busy = False

        threading.Thread(target=worker, daemon=True).start()

    def t3_save_model(self):
        if self._model_bundle is None:
            messagebox.showwarning("提示", "尚无训练好的模型")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".pt", filetypes=[("PyTorch", "*.pt")])
        if not fn:
            return
        import torch as T

        raw = dict(self._model_bundle)
        raw["class_names"] = [str(x) for x in np.asarray(raw["class_names"]).tolist()]
        T.save(raw, fn)
        side_msg = self._t3_write_train_artifacts(Path(fn), self._model_bundle)
        messagebox.showinfo("已保存", f"{fn}\n\n{side_msg}")

    def t3_load_model_dialog(self):
        fn = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt"), ("Any", "*.*")])
        if not fn:
            return None
        import torch

        try:
            m = torch.load(fn, map_location="cpu", weights_only=False)
        except TypeError:
            m = torch.load(fn, map_location="cpu")
        if isinstance(m.get("class_names"), list):
            m["class_names"] = np.array(m["class_names"], dtype=object)
        self._model_bundle = m
        messagebox.showinfo("模型", f"已加载，类别数 {int(m['n_classes'])}")
        return m

    def t3_pick_infer_image(self):
        fn = filedialog.askopenfilename(filetypes=[("PNG", "*.png"), ("Any", "*.*")])
        if not fn:
            return
        self.t3_infer_path = Path(fn)
        self.var_t3_cc_otsu_ref.set("导入图像后点「预览」可显示 Otsu 参考值")
        messagebox.showinfo("图像", str(self.t3_infer_path))

    def _t3_parse_infer_cc_threshold(self) -> float | None:
        try:
            return _parse_optional_gray_threshold(self.var_t3_cc_thresh)
        except ValueError as e:
            raise RuntimeError(str(e)) from e

    @staticmethod
    def _class_paint_palette() -> np.ndarray:
        # 避免与常见「绿伪彩」底图混淆：不做纯绿叠色；含 SLIC 边界默认黄时，类 1 用偏琥珀黄。
        return np.array(
            [
                [255, 0, 0],
                [255, 210, 0],
                [0, 128, 255],
                [255, 128, 0],
                [200, 0, 200],
                [0, 200, 200],
                [255, 160, 0],
                [128, 64, 0],
            ],
            dtype=np.uint8,
        )

    @staticmethod
    def _t3_overlay_binary_on_slic_rgb(
        rgb: np.ndarray,
        seg: np.ndarray,
        thr: float | None,
    ) -> tuple[np.ndarray, float]:
        """二值化与黄色叠加均以伪彩色 RGB 经内部转灰为准（与连通域平滑一致）。"""
        from skimage.segmentation import mark_boundaries

        t_eff, bw = voting.threshold_and_binary(rgb, thr)
        base = np.asarray(rgb, dtype=np.float32) / 255.0
        marked = mark_boundaries(base, seg, mode="outer").astype(np.float32)
        base_u8 = np.clip(marked * 255.0, 0.0, 255.0).astype(np.uint8)
        m = (bw > 0).astype(np.float32)[..., None]
        tint = np.array([255.0, 220.0, 50.0], dtype=np.float32)
        alpha = 0.44
        out = base_u8.astype(np.float32)
        out = out * (1.0 - alpha * m) + tint * (alpha * m)
        return np.clip(out, 0.0, 255.0).astype(np.uint8), t_eff

    def _t3_infer_load_common(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        if self.t3_infer_path is None:
            raise RuntimeError("请先选择待鉴别伪彩色 PNG")
        p = self.t3_infer_path
        fold = p.parent
        ck = cube_io.find_cube_in_folder(fold, rgb_stem=p.stem)
        if ck is None:
            raise RuntimeError(
                f"未找到与该伪彩匹配的立方体。请将 NPZ 命名为「{p.stem}_hyperspectral_cube.npz」，"
                f"与本图置于同一文件夹；若文件夹内有多个 NPZ，必须使用该文件名以免载入错误样品。"
            )
        cube, _ = cube_io.load_cube_npz(ck)
        from PIL import Image

        rgb = np.asarray(Image.open(p).convert("RGB"))
        hi, wi = rgb.shape[:2]
        hc, wc = cube.shape[:2]
        if (hi, wi) != (hc, wc):
            raise RuntimeError(
                f"伪彩色与立方体空间尺寸不一致：图 ({hi},{wi})，立方体 ({hc},{wc})"
            )
        try:
            n_seg = max(50, int(str(self.t3_sp_n_seg.get()).strip()))
            cmpv = float(str(self.t3_sp_compact.get()).strip().replace(",", "."))
        except (ValueError, tk.TclError):
            raise RuntimeError("「区域数」须为≥50 的整数，「紧凑度」须为数字") from None

        seg_note_lines: list[str] = [f"立方体：`{Path(ck).name}`。\n"]
        used_lab_seg = False
        seg: np.ndarray
        lab_npz = fold / "labeled_data" / f"{p.stem}_labels.npz"
        allow_npz = bool(T3_INFER_SEG_FROM_LABELED_NPZ) and bool(self.var_t3_use_saved_npz_seg.get())
        if allow_npz and lab_npz.is_file():
            try:
                d_ld = np.load(str(lab_npz), allow_pickle=True)
                sg = np.asarray(d_ld["seg"], dtype=np.int32)
                if sg.shape[:2] == (hi, wi):
                    seg = sg
                    used_lab_seg = True
                    seg_note_lines.append(f"分割：沿用标记文件 `{lab_npz.name}` 中的 seg（与 Tab2 标注同源；超像素标签数≈{int(seg.max()) + 1}）。")
                    try:
                        cpath_ld = Path(str(d_ld.get("cube_path", ""))).resolve()
                        if str(cpath_ld) and Path(ck).resolve() != cpath_ld:
                            seg_note_lines.append(
                                "注意：标记文件内 cube_path 与当前识别的立方体 npz 不同，可能影响谱一致。"
                            )
                    except (ValueError, OSError, TypeError):
                        pass
            except Exception:
                used_lab_seg = False
        if not used_lab_seg:
            seg = superpixel_graph.run_slic(rgb, n_segments=n_seg, compactness=cmpv)
            seg_note_lines.append(
                f"分割：Tab3 即时 SLIC（区域数 {n_seg}，紧凑度 {cmpv}，超像素≈{int(seg.max()) + 1} 个连通标签区间）。"
            )
        hdr = "".join(seg_note_lines)
        return cube, rgb, seg, hdr

    @staticmethod
    def _mosaic_tile_map_from_meta(meta: dict, H: int, W: int) -> np.ndarray | None:
        """根据保存的拼接 JSON 生成「图源」整型标签图；与当前 H×W 不一致则失败。"""
        try:
            if str(meta.get("kind", "")) != "hsi_mosaic_v1":
                return None
            if int(meta["h_out"]) != int(H) or int(meta["w_out"]) != int(W):
                return None
            ly = str(meta["layout"])
            out = np.zeros((H, W), dtype=np.int32)
            if ly == "lr":
                lw = int(meta["left_width"])
                if not (0 < lw < W):
                    return None
                out[:, :lw] = 0
                out[:, lw:] = 1
                return out
            if ly == "tb":
                th = int(meta["top_height"])
                if not (0 < th < H):
                    return None
                out[:th, :] = 0
                out[th:, :] = 1
                return out
            if ly == "d45":
                if H <= 1 or W <= 1:
                    return None
                mh = max(H - 1, 1)
                mw = max(W - 1, 1)
                ii, jj = np.ogrid[:H, :W]
                m = jj.astype(np.int64) * mh <= ii.astype(np.int64) * mw
                out[m] = 0
                out[~m] = 1
                return out
            if ly == "quad4":
                h2 = H // 2
                w2 = W // 2
                if h2 <= 0 or w2 <= 0:
                    return None
                out[:h2, :w2] = 0
                out[:h2, w2:] = 1
                out[h2:, :w2] = 2
                out[h2:, w2:] = 3
                return out
        except (KeyError, TypeError, ValueError):
            return None
        return None

    def _t3_infer_region_features(
        self,
        cube: np.ndarray,
        seg: np.ndarray,
        png_path: Path,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """优先 ``*_mosaic_tile_labels.npz``；其次 ``*_mosaic_layout.json``；否则全区域均值谱。"""
        H, W = seg.shape[:2]
        tile_np = png_path.parent / f"{png_path.stem}_mosaic_tile_labels.npz"
        if tile_np.is_file():
            try:
                d = np.load(str(tile_np))
                slab = np.asarray(d["tile_labels"], dtype=np.int32)
                if slab.shape == (H, W):
                    feats, ids = superpixel_graph.region_mean_spectra_majority_source_tile(cube, seg, slab)
                    return (
                        feats,
                        ids,
                        f"\n拼接：已读 `{tile_np.name}` 图源栅格（0=背景，≥1=各图源块）。\n",
                    )
            except Exception:
                pass

        meta_fp = png_path.parent / f"{png_path.stem}_mosaic_layout.json"
        if not meta_fp.is_file():
            feats, ids = superpixel_graph.region_mean_spectra(cube, seg)
            return feats, ids, ""
        try:
            meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            feats, ids = superpixel_graph.region_mean_spectra(cube, seg)
            return feats, ids, f"\n警告：无法解析 `{meta_fp.name}`，退回普通区域均值谱。\n"
        slab = HsiWorkbench._mosaic_tile_map_from_meta(meta, H, W)
        if slab is None:
            feats, ids = superpixel_graph.region_mean_spectra(cube, seg)
            return (
                feats,
                ids,
                f"\n警告：`{meta_fp.name}` 与当前图尺寸或布局字段不符，退回普通区域均值谱。\n",
            )
        feats, ids = superpixel_graph.region_mean_spectra_majority_source_tile(cube, seg, slab)
        return (
            feats,
            ids,
            f"\n拼接：已用 `{meta_fp.name}` ，各 SLIC 在图源占多数的一侧像素求均值谱（减轻接缝混合）。\n",
        )

    def t3_preview_binary_overlay(self) -> None:
        try:
            _cube, rgb, seg, _infer_hdr = self._t3_infer_load_common()
            thr = self._t3_parse_infer_cc_threshold()
            vis, t_used = self._t3_overlay_binary_on_slic_rgb(rgb, seg, thr)
            t_otsu, _ = voting.threshold_and_binary(rgb, None)
            mode = "Otsu 自动" if thr is None else "手动阈值"
            self.var_t3_cc_otsu_ref.set(
                f"伪彩→灰度：Otsu 参考={t_otsu:.4f}；本次预览{mode}，实际二值阈值={t_used:.4f}（量纲 0–255）。"
            )
            self.ax_inf.clear()
            self.ax_inf.imshow(vis)
            self.ax_inf.axis("off")
            self.ax_inf.set_title("预览：黄区=伪彩前景；底图为 SLIC+伪彩", fontsize=9)
            self._t3_infer_canvas_margins(legend_side=False)
            self.canvas_inf.draw()
        except Exception as e:
            messagebox.showerror("预览失败", str(e))

    def t3_infer(self):
        if self._model_bundle is None:
            messagebox.showwarning("提示", "请先「加载模型」")
            return
        if self.t3_infer_path is None:
            messagebox.showwarning("提示", "请先选择待鉴别图像")
            return
        try:
            import torch

            cube, rgb, seg, infer_seg_note = self._t3_infer_load_common()
            thr_cc = self._t3_parse_infer_cc_threshold()
            t_otsu, _ = voting.threshold_and_binary(rgb, None)
            self.var_t3_cc_otsu_ref.set(
                "伪彩→灰度（连通域）：Otsu 参考="
                + f"{t_otsu:.4f}"
                + "；本次="
                + ("Otsu" if thr_cc is None else f"手动 {thr_cc:.4f}")
                + "。"
            )
            feats, ids, mosaic_feat_note = self._t3_infer_region_features(
                cube, seg, Path(self.t3_infer_path)
            )
            infer_seg_note = infer_seg_note + mosaic_feat_note

            bundle = self._model_bundle

            feats = np.asarray(feats, dtype=np.float32)
            shape_mode = str(bundle.get("spectrum_shape_norm", "none")).strip()
            feats = preprocess.normalize_hs_node_spectra(feats, shape_mode or "none")
            if bundle.get("feat_standardized"):
                fm = bundle.get("feat_mu")
                fs = bundle.get("feat_std")
                if fm is not None and fs is not None:
                    mu_np = np.asarray(fm, dtype=np.float32)
                    sg_np = np.maximum(np.asarray(fs, dtype=np.float32), 1e-8)
                    if mu_np.shape[0] == feats.shape[1] == sg_np.shape[0]:
                        feats = ((feats - mu_np.reshape(1, -1)) / sg_np.reshape(1, -1)).astype(np.float32)

            pseudo_gray = superpixel_graph.cube_spatial_mean_gray_rgb(cube)
            adj = superpixel_graph.build_adjacency(seg, pseudo_gray)
            adj_feat = superpixel_graph.remap_superpixel_edges_to_feat_rows(ids, adj)
            n = feats.shape[0]
            A = torch.from_numpy(superpixel_graph.adjacency_to_symmetric(adj_feat, n))
            cnames_infer = [str(x) for x in np.asarray(bundle["class_names"]).tolist()]
            infer_skip_bg_idx = {
                i for i, n in enumerate(cnames_infer) if str(n).strip() == TAB2_BACKGROUND_CLASS_NAME
            }
            model = GCN2Layer(
                int(bundle["in_dim"]),
                int(bundle["hidden"]),
                int(bundle["n_classes"]),
                dropout=float(bundle.get("dropout", 0.12)),
            )
            try:
                model.load_state_dict(bundle["state"], strict=True)
            except RuntimeError:
                model.load_state_dict(bundle["state"], strict=False)
            model.eval()
            with torch.no_grad():
                logits = model(torch.from_numpy(feats).float(), A.float())
                pred = np.asarray(logits.argmax(dim=-1).detach().cpu().numpy(), dtype=np.int64).copy()

            gate_note = ""
            bg_gid_infer: int | None = None
            if len(infer_skip_bg_idx) == 1:
                bg_gid_infer = int(next(iter(infer_skip_bg_idx)))
            if (
                bool(T3_INFER_BG_BINARY_GATE)
                and bg_gid_infer is not None
                and self.var_t3_binary_gate_bg.get()
            ):
                _, bw_img = voting.threshold_and_binary(rgb, thr_cc)
                bin01 = (np.asarray(bw_img, dtype=np.uint8) > 0).astype(np.uint8)
                frac_fg, _, _ = superpixel_graph.foreground_fraction_per_segment(seg, bin01)
                thr_bright = float(np.clip(T3_INFER_BG_GATE_MIN_BRIGHT_FRAC, 0.0, 1.0))
                idv = np.asarray(ids, dtype=np.int64).ravel()
                nf = min(int(pred.shape[0]), int(idv.shape[0]))
                n_flip = 0
                for ri in range(nf):
                    si = int(idv[ri])
                    if 0 <= si < int(frac_fg.shape[0]) and float(frac_fg[si]) < thr_bright:
                        if int(pred[ri]) != bg_gid_infer:
                            pred[ri] = bg_gid_infer
                            n_flip += 1
                if n_flip > 0:
                    gate_note = (
                        f"\n二值门控（亮像素占比<{thr_bright:g}）：已将 {n_flip} 个超像素改判为「{TAB2_BACKGROUND_CLASS_NAME}」。"
                    )

            n_infer_nodes = int(pred.shape[0])
            pred_img = superpixel_graph.paint_segment_prediction(seg, pred, ids)
            n_cls = int(bundle["n_classes"])
            node_hist_pred = np.bincount(np.asarray(pred, dtype=np.int64), minlength=n_cls)
            # 像素级频次（模型 argmax→超像素铺图），用于区分「真全为背景」还是「叠色跳过背景」错觉
            pix_hist_pred = np.bincount(
                np.asarray(pred_img, dtype=np.int64).ravel(), minlength=n_cls
            )
            bg_single = infer_skip_bg_idx
            exclude_cc_bg: int | None = None
            if len(bg_single) == 1:
                exclude_cc_bg = next(iter(bg_single))

            pred_img_vote = pred_img
            if self.var_vote.get() == "otsu_cc":
                pred_img_vote = voting.connected_component_majority(
                    seg,
                    pred_img,
                    rgb,
                    threshold=thr_cc,
                    exclude_label_from_majority=exclude_cc_bg,
                )
                pix_hist_cc = np.bincount(
                    np.asarray(pred_img_vote, dtype=np.int64).ravel(), minlength=n_cls
                )
            else:
                pix_hist_cc = pix_hist_pred.copy()

            def _hist_line(h: np.ndarray) -> str:
                parts = [
                    f"{cnames_infer[i]}:{int(h[i])}"
                    for i in range(min(int(h.shape[0]), len(cnames_infer)))
                    if i < len(cnames_infer) and int(h[i]) > 0
                ]
                return "；".join(parts) if parts else "（无非零类）"

            diag = infer_seg_note + gate_note + "\n\n" + (
                f"推断：本图共 {n_infer_nodes} 个分割区域（图节点）；"
                + "对每个区域有一条平均谱向量与一行分类 logits→argmax，再按区域铺满像素。\n"
                + f"【诊断·分割区域计数】{_hist_line(node_hist_pred)}\n"
                + f"【诊断·像素（铺图后）】模型裸输出 {_hist_line(pix_hist_pred)}"
                + (
                    f"。连通域精炼后 {_hist_line(pix_hist_cc)}"
                    if self.var_vote.get() == "otsu_cc"
                    else "（未做连通域精炼）"
                )
                + '。「背景」若有计数但画面无该类叠色属正常显示策略。'
            )

            pred_img = pred_img_vote
            vote_mode = self.var_vote.get()
            overlay_fg_only: np.ndarray | None = None
            if vote_mode == "otsu_cc":
                _, bw_vis = voting.threshold_and_binary(rgb, thr_cc)
                overlay_fg_only = np.asarray(bw_vis, dtype=np.uint8) > 0

            vis_out = self._t3_inference_result_on_rgb(
                rgb,
                pred_img,
                n_classes=int(bundle["n_classes"]),
                skip_class_indices=infer_skip_bg_idx,
                overlay_fg_only_mask=overlay_fg_only,
                seg_for_boundaries=(seg if vote_mode == "none" else None),
            )
            self.t3_last_infer_vis = vis_out
            self.ax_inf.clear()
            self._t3_infer_canvas_margins(legend_side=True)
            self.ax_inf.imshow(vis_out)
            self.ax_inf.axis("off")
            self.ax_inf.set_title("")
            pal_vis = self._class_paint_palette()
            from matplotlib.patches import Patch

            leg_handles: list = []
            for i, nm in enumerate(cnames_infer):
                if i in infer_skip_bg_idx:
                    continue
                col = tuple(pal_vis[i % len(pal_vis)] / 255.0)
                leg_handles.append(
                    Patch(
                        facecolor=col,
                        edgecolor="#555555",
                        linewidth=0.5,
                        label=str(nm),
                    )
                )
            if leg_handles:
                self.ax_inf.legend(
                    handles=leg_handles,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    fontsize=8,
                    frameon=True,
                    title="种类对照",
                    labelspacing=0.55,
                )
            self.canvas_inf.draw()
            if vote_mode == "otsu_cc":
                refine_note = (
                    "精炼 otsu_cc：不绘制 SLIC 分割线；仅在伪彩二值前景像素上叠连通域精炼后的类别。"
                )
            else:
                refine_note = "精炼 none：保留 SLIC 超像素分割线；整幅画布叠模型裸输出。"
            done_hint = "类别「背景」不叠色；右侧种类对照。\n" + refine_note + "\n"
            messagebox.showinfo("鉴别", done_hint + "\n\n" + diag)
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def t3_save_infer_result(self) -> None:
        if self.t3_last_infer_vis is None:
            messagebox.showwarning("提示", "请先运行「鉴别并可视化」")
            return
        stem = (
            self.t3_infer_path.stem
            if self.t3_infer_path is not None
            else "inference_vis"
        )
        init_dir = (
            str(self.t3_infer_path.parent)
            if self.t3_infer_path is not None
            else str(Path.home())
        )
        fp = filedialog.asksaveasfilename(
            title="保存鉴别效果图",
            defaultextension=".png",
            initialdir=init_dir,
            initialfile=f"{stem}_鉴别结果.png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("TIFF", "*.tif"), ("任意", "*.*")],
        )
        if not fp:
            return
        from PIL import Image

        img = Image.fromarray(np.asarray(self.t3_last_infer_vis, dtype=np.uint8))
        outp = Path(fp)
        try:
            if outp.suffix.lower() in (".jpg", ".jpeg"):
                img.convert("RGB").save(str(outp), quality=92)
            else:
                img.save(str(outp))
        except OSError as e:
            messagebox.showerror("保存失败", str(e))
            return
        messagebox.showinfo("已保存", str(outp.resolve()))

    @staticmethod
    def _mosaic_stitch_two_layout(
        rgbs: list[np.ndarray], cubes: list[np.ndarray], layout: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """各图裁到公共区域后：左右/上下各取半幅；或沿左上→右下对角线 45° 两侧各取一图。"""
        h = min(int(r.shape[0]) for r in rgbs)
        w = min(int(r.shape[1]) for r in rgbs)
        r0 = np.asarray(rgbs[0], dtype=np.uint8)[:h, :w]
        r1 = np.asarray(rgbs[1], dtype=np.uint8)[:h, :w]
        c0 = np.asarray(cubes[0], dtype=np.float32)[:h, :w, :]
        c1 = np.asarray(cubes[1], dtype=np.float32)[:h, :w, :]
        if layout in ("d45", "diag45", "45"):
            # 边界线连接 (0,0) 与 (h-1,w-1)；mask 为 True 时取图1，False 取图2（线上归图1）
            if h <= 1 or w <= 1:
                rgb_out = r0.copy()
                cube_out = c0.copy()
                return rgb_out, cube_out
            mh = max(h - 1, 1)
            mw = max(w - 1, 1)
            ii, jj = np.ogrid[:h, :w]
            mask = jj.astype(np.int64) * mh <= ii.astype(np.int64) * mw
            rgb_out = np.empty_like(r0)
            rgb_out[mask] = r0[mask]
            rgb_out[~mask] = r1[~mask]
            m3 = mask[..., None]
            cube_out = np.where(m3, c0, c1)
            return rgb_out, cube_out
        w2 = w // 2
        h2 = h // 2
        if layout == "tb":
            rgb_out = np.concatenate([r0[:h2, :], r1[-h2:, :]], axis=0)
            cube_out = np.concatenate([c0[:h2, :, :], c1[-h2:, :, :]], axis=0)
            return rgb_out, cube_out
        rgb_out = np.concatenate([r0[:, :w2], r1[:, -w2:]], axis=1)
        cube_out = np.concatenate([c0[:, :w2, :], c1[:, -w2:, :]], axis=1)
        return rgb_out, cube_out

    @staticmethod
    def _mosaic_stitch_four_quads(rgbs: list[np.ndarray], cubes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """四象限：图1左上、图2右上、图3左下、图4右下（各取自家对应象限）。"""
        h = min(int(r.shape[0]) for r in rgbs)
        w = min(int(r.shape[1]) for r in rgbs)
        r = [np.asarray(rgbs[i], dtype=np.uint8)[:h, :w] for i in range(4)]
        c = [np.asarray(cubes[i], dtype=np.float32)[:h, :w, :] for i in range(4)]
        h2 = h // 2
        w2 = w // 2
        tl_r, tr_r = r[0][:h2, :w2], r[1][:h2, -w2:]
        bl_r, br_r = r[2][-h2:, :w2], r[3][-h2:, -w2:]
        rgb_out = np.concatenate(
            [
                np.concatenate([tl_r, tr_r], axis=1),
                np.concatenate([bl_r, br_r], axis=1),
            ],
            axis=0,
        )
        tl_c, tr_c = c[0][:h2, :w2, :], c[1][:h2, -w2:, :]
        bl_c, br_c = c[2][-h2:, :w2, :], c[3][-h2:, -w2:, :]
        cube_out = np.concatenate(
            [
                np.concatenate([tl_c, tr_c], axis=1),
                np.concatenate([bl_c, br_c], axis=1),
            ],
            axis=0,
        )
        return rgb_out, cube_out

    @staticmethod
    def _mosaic_parse_ui_int(var: tk.StringVar, default: int, lo: int, hi: int) -> int:
        try:
            v = int(str(var.get()).strip())
        except (ValueError, tk.TclError):
            v = default
        return int(np.clip(v, lo, hi))

    @staticmethod
    def _mosaic_largest_cc_mask_full(
        rgb: np.ndarray,
        cube: np.ndarray,
        threshold: float | None,
        min_area: int,
    ) -> tuple[np.ndarray, float] | None:
        """整张图尺寸上，最大前景连通域的二值掩膜；无合格域则 None。"""
        import cv2

        _ = cube  # 与伪彩同尺寸，二值仅基于 RGB
        t_used, bw = voting.threshold_and_binary(rgb, threshold)
        bin01 = (np.asarray(bw, dtype=np.uint8) > 0).astype(np.uint8)
        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(bin01, connectivity=8)
        best_lab = -1
        best_a = 0
        for lb in range(1, nlab):
            a = int(stats[lb, cv2.CC_STAT_AREA])
            if a >= min_area and a > best_a:
                best_a = a
                best_lab = lb
        if best_lab < 0:
            return None
        m = labels == best_lab
        return m.astype(bool), float(t_used)

    @staticmethod
    def _mosaic_bg_mean_from_dark_region(
        rgb: np.ndarray,
        cube: np.ndarray,
        threshold: float | None,
        patch: int,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """二值暗区内滑动小窗的 RGB / 光谱均值。"""
        t_used, bw = voting.threshold_and_binary(rgb, threshold)
        bg = np.asarray(bw, dtype=np.uint8) == 0
        h, w = bg.shape
        B = int(cube.shape[-1])
        ph = max(2, min(int(patch), h))
        pw = max(2, min(int(patch), w))
        step = max(2, ph // 4)
        for y0 in range(0, max(1, h - ph + 1), step):
            for x0 in range(0, max(1, w - pw + 1), step):
                sl = bg[y0 : y0 + ph, x0 : x0 + pw]
                if sl.size and float(np.mean(sl)) > 0.92:
                    mr = np.mean(rgb[y0 : y0 + ph, x0 : x0 + pw, :].astype(np.float64), axis=(0, 1))
                    mc = np.mean(cube[y0 : y0 + ph, x0 : x0 + pw, :].astype(np.float64), axis=(0, 1))
                    return mr.astype(np.float32), mc.astype(np.float32), float(t_used)
        idx = np.where(bg)
        if idx[0].size == 0:
            mr = np.mean(rgb.astype(np.float64).reshape(-1, 3), axis=0)
            mc = np.mean(cube.astype(np.float64).reshape(-1, B), axis=0)
            return mr.astype(np.float32), mc.astype(np.float32), float(t_used)
        rng = np.random.default_rng(0)
        sel = min(8000, int(idx[0].size))
        pick = rng.choice(idx[0].size, size=sel, replace=False)
        py, px = idx[0][pick], idx[1][pick]
        mr = np.mean(rgb[py, px].astype(np.float64), axis=0)
        mc = np.mean(cube[py, px, :].astype(np.float64), axis=0)
        return mr.astype(np.float32), mc.astype(np.float32), float(t_used)

    @staticmethod
    def _mosaic_cc_connected_labels(rgb_u8: np.ndarray, threshold: float | None) -> tuple[np.ndarray, float]:
        import cv2

        t_used, bw = voting.threshold_and_binary(rgb_u8, threshold)
        bin01 = (np.asarray(bw, dtype=np.uint8) > 0).astype(np.uint8)
        _n, labels = cv2.connectedComponents(bin01, connectivity=8)
        return labels.astype(np.int32), float(t_used)

    @staticmethod
    def _mosaic_cc_mask_from_lasso_poly(
        labels: np.ndarray, poly_xy: np.ndarray, min_area: int
    ) -> tuple[np.ndarray, int, int] | None:
        from matplotlib.path import Path as MplPath

        poly_xy = np.asarray(poly_xy, dtype=np.float64)
        if poly_xy.ndim != 2 or poly_xy.shape[0] < 3 or poly_xy.shape[1] != 2:
            return None
        if not np.array_equal(poly_xy[0], poly_xy[-1]):
            poly_xy = np.vstack([poly_xy, poly_xy[:1]])
        h, w = labels.shape
        mp = MplPath(poly_xy)
        yy, xx = np.mgrid[0:h, 0:w]
        grid = np.column_stack([xx.ravel().astype(np.float64), yy.ravel().astype(np.float64)])
        inside = mp.contains_points(grid).reshape(h, w)
        best_lb = -1
        best_ov = 0
        for lb in range(1, int(labels.max()) + 1):
            comp = labels == lb
            a = int(np.count_nonzero(comp))
            if a < min_area:
                continue
            ov = int(np.count_nonzero(comp & inside))
            if ov < min_area:
                continue
            if ov > best_ov:
                best_ov = ov
                best_lb = lb
        if best_lb < 0:
            return None
        return ((labels == best_lb).astype(bool)), best_lb, best_ov

    def _mosaic_cc_empty_pick_axes(self) -> None:
        self.ax_cc0.clear()
        self.ax_cc1.clear()
        self.ax_cc0.axis("off")
        self.ax_cc1.axis("off")
        self.ax_cc0.set_title("图1（左键拖绘）", fontsize=9)
        self.ax_cc1.set_title("图2（左键拖绘）", fontsize=9)
        self.ax_cc0.text(
            0.5,
            0.5,
            "未加载",
            ha="center",
            va="center",
            transform=self.ax_cc0.transAxes,
            color="gray",
        )
        self.ax_cc1.text(
            0.5,
            0.5,
            "未加载",
            ha="center",
            va="center",
            transform=self.ax_cc1.transAxes,
            color="gray",
        )
        self._mosaic_cc_reset_preview_panel()
        self.fig_cc_pick.tight_layout()
        self.canvas_cc_pick.draw_idle()

    def _mosaic_cc_reset_preview_panel(self) -> None:
        self.ax_mosaic.clear()
        self.ax_mosaic.axis("off")
        self.ax_mosaic.set_title("拼接预览", fontsize=9)
        self.ax_mosaic.text(
            0.5,
            0.5,
            "执行拼接并预览\n后显示",
            ha="center",
            va="center",
            transform=self.ax_mosaic.transAxes,
            color="gray",
            fontsize=9,
        )

    def _mosaic_cc_invalidate_pick_state(self, *, reason: str = "") -> None:
        self._cc_pick_r0 = None
        self._cc_pick_r1 = None
        self._cc_pick_c0 = None
        self._cc_pick_c1 = None
        self._cc_pick_h = 0
        self._cc_pick_w = 0
        self._cc_labels0 = None
        self._cc_labels1 = None
        self._cc_sel_thr_otsu = True
        self._cc_sel_mask_src0 = None
        self._cc_sel_mask_src1 = None
        self._cc_lasso_poly0 = None
        self._cc_lasso_poly1 = None
        self._cc_t_used_sel = (0.0, 0.0)
        self._cc_dragging = False
        self._cc_drag_pts = []
        self._cc_preview_line = [None, None]
        if reason == "paths":
            self.lab_cc_sel_status.config(text="图1/图2 已更换，请重新「加载到选区画布」", foreground="orange")
        elif reason:
            pass
        else:
            self.lab_cc_sel_status.config(
                text="请先选两张图后加载画布；在各自图内拖绘手绘区域", foreground="gray"
            )
        self._mosaic_cc_empty_pick_axes()

    def _mosaic_cc_redraw_pick_ui(self) -> None:
        self.ax_cc0.clear()
        self.ax_cc1.clear()
        self.ax_cc0.axis("off")
        self.ax_cc1.axis("off")
        if self._cc_pick_r0 is None or self._cc_pick_r1 is None:
            self._mosaic_cc_empty_pick_axes()
            return
        self.ax_cc0.imshow(self._cc_pick_r0)
        self.ax_cc1.imshow(self._cc_pick_r1)
        self.ax_cc0.set_title("图1（左键拖绘）", fontsize=9)
        self.ax_cc1.set_title("图2（左键拖绘）", fontsize=9)
        for _ax_i, m in ((0, self._cc_sel_mask_src0), (1, self._cc_sel_mask_src1)):
            ax = self.ax_cc0 if _ax_i == 0 else self.ax_cc1
            if m is not None and np.any(m):
                ax.contour(np.asarray(m, dtype=np.float32), levels=[0.5], colors="lime", linewidths=1.2)
        self.fig_cc_pick.tight_layout()
        self.canvas_cc_pick.draw_idle()

    def mosaic_cc_load_pick_canvas(self) -> None:
        from PIL import Image

        if str(self.var_mosaic_n.get()).strip() != "2cc":
            messagebox.showinfo("提示", "请先选择「2 张：手绘圈选连通域·原位同尺寸」模式。")
            return
        p0, p1 = self.mosaic_paths[0], self.mosaic_paths[1]
        if p0 is None or p1 is None:
            messagebox.showwarning("提示", "请先选择图 1、图 2")
            return
        try:
            thr = _parse_optional_gray_threshold(self.var_mosaic_cc_thresh)
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return
        try:
            min_a = max(4, int(str(self.var_mosaic_cc_min_area.get()).strip()))
        except (ValueError, tk.TclError):
            min_a = 80

        rgbs: list[np.ndarray] = []
        cubes: list[np.ndarray] = []
        wls_ref: np.ndarray | None = None
        for ki, pth in enumerate([p0, p1]):
            ck = cube_io.find_cube_in_folder(pth.parent, rgb_stem=pth.stem)
            if ck is None:
                messagebox.showerror("加载失败", f"「{pth.name}」同目录未找到光谱立方体 NPZ")
                return
            cube, wl = cube_io.load_cube_npz(ck)
            img = Image.open(pth).convert("RGB")
            try:
                rgb = np.asarray(img)
            finally:
                img.close()
            if rgb.shape[:2] != cube.shape[:2]:
                messagebox.showerror("加载失败", f"图 {ki + 1} 伪彩与立方体空间尺寸不一致")
                return
            wl_arr = np.asarray(wl, dtype=np.float64).ravel()
            if wls_ref is None:
                wls_ref = wl_arr.copy()
            elif wl_arr.shape != wls_ref.shape or not np.allclose(wl_arr, wls_ref, rtol=1e-5, atol=1e-4):
                messagebox.showerror("加载失败", f"图 {ki + 1} 波长轴与首张不一致")
                return
            rgbs.append(np.asarray(rgb, dtype=np.uint8, copy=False))
            cubes.append(np.asarray(cube, dtype=np.float32, copy=False))
        assert wls_ref is not None

        h = min(int(rgbs[0].shape[0]), int(rgbs[1].shape[0]))
        w = min(int(rgbs[0].shape[1]), int(rgbs[1].shape[1]))
        if h < 2 or w < 2:
            messagebox.showerror("加载失败", "两图公共区域过小（高或宽不足）。")
            return
        r0 = np.asarray(rgbs[0][:h, :w], dtype=np.uint8, copy=True)
        r1 = np.asarray(rgbs[1][:h, :w], dtype=np.uint8, copy=True)
        c0 = np.asarray(cubes[0][:h, :w, :], dtype=np.float32, copy=True)
        c1 = np.asarray(cubes[1][:h, :w, :], dtype=np.float32, copy=True)
        lb0, t0 = HsiWorkbench._mosaic_cc_connected_labels(r0, thr)
        lb1, t1 = HsiWorkbench._mosaic_cc_connected_labels(r1, thr)

        self._cc_pick_r0 = r0
        self._cc_pick_r1 = r1
        self._cc_pick_c0 = c0
        self._cc_pick_c1 = c1
        self._cc_pick_h = int(h)
        self._cc_pick_w = int(w)
        self._cc_labels0 = lb0
        self._cc_labels1 = lb1
        self._cc_sel_thr_otsu = thr is None
        self._cc_t_used_sel = (float(t0), float(t1))
        self._cc_sel_mask_src0 = None
        self._cc_sel_mask_src1 = None
        self._cc_lasso_poly0 = None
        self._cc_lasso_poly1 = None
        self._cc_preview_line = [None, None]
        self._mosaic_cc_redraw_pick_ui()
        self._mosaic_cc_reset_preview_panel()
        self.fig_cc_pick.tight_layout()
        self.canvas_cc_pick.draw_idle()
        thr_note = "Otsu" if thr is None else "手动"
        self.lab_cc_sel_status.config(
            text=f"画布 {w}×{h}｜二值阈值 {thr_note}（≈ {t0:.1f}/{t1:.1f}）｜前景面积/交叠均 ≥ {min_a}px；请分别在左右图拖绘选区",
            foreground="black",
        )
        messagebox.showinfo(
            "选区画布",
            f"已加载公共左上角 {w}×{h}。请在左右图分别按住左键拖绘闭合手绘线；"
            f"程序会选取与手绘交叠最强的前景连通域（面积与交叠均须 ≥ {min_a} px）。完成后点「执行拼接」。",
        )

    def mosaic_cc_clear_sel(self, axis_idx: int) -> None:
        ln = self._cc_preview_line[axis_idx]
        if ln is not None:
            try:
                ln.remove()
            except Exception:
                pass
            self._cc_preview_line[axis_idx] = None
        if axis_idx == 0:
            self._cc_sel_mask_src0 = None
            self._cc_lasso_poly0 = None
        else:
            self._cc_sel_mask_src1 = None
            self._cc_lasso_poly1 = None
        self._mosaic_cc_redraw_pick_ui()
        self.canvas_cc_pick.draw_idle()
        other = (
            self._cc_sel_mask_src1 is None
            if axis_idx == 0
            else self._cc_sel_mask_src0 is None
        )
        if other and (self._cc_sel_mask_src0 is None or self._cc_sel_mask_src1 is None):
            self.lab_cc_sel_status.config(
                text="已清空一侧选区；请重新拖绘或完成另一侧", foreground="gray"
            )

    def _mosaic_cc_mouse_press(self, event):
        from matplotlib.lines import Line2D

        if str(self.var_mosaic_n.get()).strip() != "2cc":
            return
        if self._cc_pick_r0 is None:
            return
        if getattr(event, "button", None) != 1 or event.inaxes is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        ax_i = 0 if event.inaxes == self.ax_cc0 else 1 if event.inaxes == self.ax_cc1 else -1
        if ax_i < 0:
            return
        self._cc_dragging = True
        self._cc_drag_axis = ax_i
        self._cc_drag_pts = [(float(event.xdata), float(event.ydata))]
        prev = self._cc_preview_line[ax_i]
        if prev is not None:
            try:
                prev.remove()
            except Exception:
                pass
        ln = Line2D([event.xdata], [event.ydata], color="yellow", linewidth=1.35)
        event.inaxes.add_line(ln)
        self._cc_preview_line[ax_i] = ln
        self.canvas_cc_pick.draw_idle()

    def _mosaic_cc_mouse_motion(self, event):
        if not getattr(self, "_cc_dragging", False):
            return
        if self._cc_preview_line[self._cc_drag_axis] is None:
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        want = self.ax_cc0 if self._cc_drag_axis == 0 else self.ax_cc1
        if event.inaxes != want:
            return
        self._cc_drag_pts.append((float(event.xdata), float(event.ydata)))
        xs = [p[0] for p in self._cc_drag_pts]
        ys = [p[1] for p in self._cc_drag_pts]
        self._cc_preview_line[self._cc_drag_axis].set_data(xs, ys)
        self.canvas_cc_pick.draw_idle()

    def _mosaic_cc_mouse_release(self, event):
        if not getattr(self, "_cc_dragging", False):
            return
        self._cc_dragging = False
        ax_i = self._cc_drag_axis
        ln = self._cc_preview_line[ax_i]
        if ln is not None:
            try:
                ln.remove()
            except Exception:
                pass
            self._cc_preview_line[ax_i] = None
        pts = self._cc_drag_pts
        self._cc_drag_pts = []
        labels = self._cc_labels0 if ax_i == 0 else self._cc_labels1
        try:
            min_a = max(4, int(str(self.var_mosaic_cc_min_area.get()).strip()))
        except (ValueError, tk.TclError):
            min_a = 80
        if len(pts) < 3:
            messagebox.showwarning("选区", "曲线过短，请重新按住左键拖绘。")
            self._mosaic_cc_redraw_pick_ui()
            return
        poly = np.asarray(pts + [pts[0]], dtype=np.float64)
        got = (
            None
            if labels is None
            else HsiWorkbench._mosaic_cc_mask_from_lasso_poly(labels, poly, min_a)
        )
        if got is None:
            messagebox.showwarning(
                "选区",
                "未匹配到合格的前景连通域：请包住更完整的样本区域，或调小二值阈值/降低最小面积阈值。",
            )
            self._mosaic_cc_redraw_pick_ui()
            return
        mask_sel, best_lb, best_ov = got
        if ax_i == 0:
            self._cc_sel_mask_src0 = mask_sel
            self._cc_lasso_poly0 = poly.copy()
        else:
            self._cc_sel_mask_src1 = mask_sel
            self._cc_lasso_poly1 = poly.copy()
        npix = int(np.count_nonzero(mask_sel))
        self._mosaic_cc_redraw_pick_ui()
        side = ax_i + 1
        self.lab_cc_sel_status.config(
            text=f"图{side}：连通域标签 id={best_lb}，手绘交叠 {best_ov}px，区域 {npix}px。请确认另一侧后「执行拼接」",
            foreground="darkgreen" if ax_i == 1 and self._cc_sel_mask_src0 is not None else "black",
        )

    def _mosaic_load_two_mosaic_slots(
        self, p0: Path, p1: Path
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray] | None:
        from PIL import Image

        rgbs: list[np.ndarray] = []
        cubes: list[np.ndarray] = []
        wls_ref: np.ndarray | None = None
        for ki, pth in enumerate([p0, p1]):
            ck = cube_io.find_cube_in_folder(pth.parent, rgb_stem=pth.stem)
            if ck is None:
                messagebox.showerror("拼接失败", f"「{pth.name}」同目录未找到光谱立方体 NPZ")
                return None
            cube, wl = cube_io.load_cube_npz(ck)
            img = Image.open(pth).convert("RGB")
            try:
                rgb = np.asarray(img)
            finally:
                img.close()
            if rgb.shape[:2] != cube.shape[:2]:
                messagebox.showerror(
                    "拼接失败",
                    f"图 {ki + 1} 伪彩空间与立方体尺寸不一致",
                )
                return None
            wl_arr = np.asarray(wl, dtype=np.float64).ravel()
            if wls_ref is None:
                wls_ref = wl_arr.copy()
            elif wl_arr.shape != wls_ref.shape or not np.allclose(wl_arr, wls_ref, rtol=1e-5, atol=1e-4):
                messagebox.showerror("拼接失败", f"图 {ki + 1} 波长轴与首张不一致")
                return None
            rgbs.append(np.asarray(rgb, dtype=np.uint8, copy=False))
            cubes.append(np.asarray(cube, dtype=np.float32, copy=False))
        assert wls_ref is not None
        return rgbs, cubes, wls_ref

    def _mosaic_run_connected_components_stitch(self) -> None:
        p0, p1 = self.mosaic_paths[0], self.mosaic_paths[1]
        if p0 is None or p1 is None:
            messagebox.showwarning("提示", "请先选择图 1、图 2")
            return
        if self._cc_lasso_poly0 is None or self._cc_lasso_poly1 is None:
            messagebox.showwarning("选区未完成", "请先在「选区画布」上分别为图1、图2 拖绘选区成功匹配连通域后再拼接。")
            return
        try:
            thr = _parse_optional_gray_threshold(self.var_mosaic_cc_thresh)
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return
        try:
            min_a = max(4, int(str(self.var_mosaic_cc_min_area.get()).strip()))
        except (ValueError, tk.TclError):
            min_a = 80
        patch = HsiWorkbench._mosaic_parse_ui_int(self.var_mosaic_cc_patch, 16, 3, 512)
        bg_idx = 0 if str(self.var_mosaic_cc_bg_src.get()).strip() != "2" else 1

        loaded = self._mosaic_load_two_mosaic_slots(p0, p1)
        if loaded is None:
            return
        rgbs, cubes, wls_ref = loaded

        h = min(int(rgbs[0].shape[0]), int(rgbs[1].shape[0]))
        w = min(int(rgbs[0].shape[1]), int(rgbs[1].shape[1]))
        if h < 2 or w < 2:
            messagebox.showerror("拼接失败", "两图公共区域过小（高或宽不足）。")
            return
        r0 = np.asarray(rgbs[0][:h, :w], dtype=np.uint8, copy=True)
        r1 = np.asarray(rgbs[1][:h, :w], dtype=np.uint8, copy=True)
        c0 = np.asarray(cubes[0][:h, :w, :], dtype=np.float32, copy=True)
        c1 = np.asarray(cubes[1][:h, :w, :], dtype=np.float32, copy=True)

        lb0, t_used0 = HsiWorkbench._mosaic_cc_connected_labels(r0, thr)
        lb1, t_used1 = HsiWorkbench._mosaic_cc_connected_labels(r1, thr)
        g0 = HsiWorkbench._mosaic_cc_mask_from_lasso_poly(lb0, self._cc_lasso_poly0, min_a)
        g1 = HsiWorkbench._mosaic_cc_mask_from_lasso_poly(lb1, self._cc_lasso_poly1, min_a)
        if g0 is None or g1 is None:
            messagebox.showerror(
                "拼接失败",
                "按当前二值阈值已无法重现选区连通域（可能阈值或图像已变更）。请「重新加载到选区画布」并拖绘后再试。",
            )
            return
        m0, id0, ov0 = g0
        m1, id1, ov1 = g1

        rb = r0 if bg_idx == 0 else r1
        cb = c0 if bg_idx == 0 else c1
        rgb_bgm, spec_bgm, t_bg = HsiWorkbench._mosaic_bg_mean_from_dark_region(rb, cb, thr, patch)

        B = int(c0.shape[-1])
        bf = np.clip(np.round(rgb_bgm), 0, 255).astype(np.uint8)
        rgb_out = np.broadcast_to(bf.reshape(1, 1, 3), (h, w, 3)).copy()
        cube_out = np.broadcast_to(spec_bgm.reshape(1, 1, B), (h, w, B)).copy().astype(np.float32)
        tile_map = np.zeros((h, w), dtype=np.uint8)

        rgb_out[m0] = r0[m0]
        cube_out[m0] = c0[m0]
        tile_map[m0] = 1
        rgb_out[m1] = r1[m1]
        cube_out[m1] = c1[m1]
        tile_map[m1] = 2

        ov = int(np.count_nonzero(m0 & m1))
        ys0, xs0 = np.nonzero(m0)
        bb0_y0y1x0x1 = [int(ys0.min()), int(ys0.max()) + 1, int(xs0.min()), int(xs0.max()) + 1]
        ys1, xs1 = np.nonzero(m1)
        bb1_y0y1x0x1 = [int(ys1.min()), int(ys1.max()) + 1, int(xs1.min()), int(xs1.max()) + 1]

        poly0_list = np.asarray(self._cc_lasso_poly0, dtype=np.float64).tolist()
        poly1_list = np.asarray(self._cc_lasso_poly1, dtype=np.float64).tolist()

        self.mosaic_preview_rgb = rgb_out
        self.mosaic_preview_cube = cube_out
        self.mosaic_preview_wavelengths = wls_ref
        self.mosaic_cc_tile_map = tile_map.astype(np.uint8)
        self.mosaic_last_meta = {
            "kind": "hsi_mosaic_v1",
            "layout": "cc_lasso_inplace",
            "h_out": int(h),
            "w_out": int(w),
            "in_place_original_coords": True,
            "crop_to_common_hw": [int(h), int(w)],
            "binary_threshold_otsu": bool(thr is None),
            "cc_gray_threshold_used": [float(t_used0), float(t_used1)],
            "bg_sample_gray_threshold_used": float(t_bg),
            "min_area_px_requirement": int(min_a),
            "bg_from_image": int(bg_idx) + 1,
            "tile_labels_key": "tile_labels",
            "overlap_px": int(ov),
            "overlap_policy": "image2_on_conflict",
            "tiles": [
                {
                    "tile_id": 1,
                    "src_image_slot": 1,
                    "dest_y0": 0,
                    "dest_x0": 0,
                    "native_pixel_coords_on_common_crop": True,
                    "bbox_y0_y1_x0_x1": bb0_y0y1x0x1,
                    "foreground_pixels": int(np.count_nonzero(m0)),
                    "lasso_polygon_xy_in_common_crop": poly0_list,
                    "matched_cc_label_id": int(id0),
                    "handdraw_overlap_px": int(ov0),
                },
                {
                    "tile_id": 2,
                    "src_image_slot": 2,
                    "dest_y0": 0,
                    "dest_x0": 0,
                    "native_pixel_coords_on_common_crop": True,
                    "bbox_y0_y1_x0_x1": bb1_y0y1x0x1,
                    "foreground_pixels": int(np.count_nonzero(m1)),
                    "lasso_polygon_xy_in_common_crop": poly1_list,
                    "matched_cc_label_id": int(id1),
                    "handdraw_overlap_px": int(ov1),
                },
            ],
        }
        hh, ww = int(h), int(w)
        self.ax_mosaic.clear()
        self.ax_mosaic.imshow(rgb_out)
        self.ax_mosaic.axis("off")
        self.ax_mosaic.set_title(f"手绘连通域原位拼接｜{ww}×{hh}｜{int(B)} 波段")
        self.fig_cc_pick.tight_layout()
        self.canvas_cc_pick.draw()
        thr_note = "Otsu" if thr is None else "手动阈值"
        ov_note = f"重叠 {ov}px 处以图 2 为准。" if ov > 0 else "两连通域像素无重叠。"
        messagebox.showinfo(
            "拼接",
            f"完成：输出 {ww}×{hh}（与公共左上角裁切一致），连通域在原坐标保持原尺度；其余填图{bg_idx + 1} 暗区背景均值。{ov_note}\n"
            f"二值：{thr_note}；图1/图2 阈值={t_used0:.2f}/{t_used1:.2f}；背景取样阈值={t_bg:.2f}。\n"
            f"匹配：图1 标签 {id0}（手绘交叠 {ov0}px），图2 标签 {id1}（手绘交叠 {ov1}px）。",
        )

    def mosaic_pick_image(self, idx: int) -> None:
        fn = filedialog.askopenfilename(filetypes=[("PNG", "*.png"), ("任意", "*.*")])
        if not fn:
            return
        self.mosaic_paths[idx] = Path(fn)
        self.mosaic_path_labels[idx].config(text=self.mosaic_paths[idx].name, foreground="black")
        if idx in (0, 1):
            self._mosaic_cc_invalidate_pick_state(reason="paths")

    def mosaic_run_stitch(self) -> None:
        from PIL import Image

        mode_raw = str(self.var_mosaic_n.get()).strip()
        if mode_raw == "2cc":
            self._mosaic_run_connected_components_stitch()
            return

        self.mosaic_cc_tile_map = None
        try:
            n = int(mode_raw)
        except (ValueError, tk.TclError):
            n = 2
        if n not in (2, 4):
            messagebox.showwarning("提示", "请选择 2 张或 4 张模式")
            return
        slots: list[Path] = []
        for k in range(n):
            pk = self.mosaic_paths[k]
            if pk is None:
                messagebox.showwarning("提示", f"请先选择伪彩 PNG 第 {k + 1} 槽位")
                return
            slots.append(pk)

        rgbs: list[np.ndarray] = []
        cubes: list[np.ndarray] = []
        wls_ref: np.ndarray | None = None
        for ki, pth in enumerate(slots):
            ck = cube_io.find_cube_in_folder(pth.parent, rgb_stem=pth.stem)
            if ck is None:
                messagebox.showerror("拼接失败", f"「{pth.name}」同目录未找到光谱立方体 NPZ")
                return
            cube, wl = cube_io.load_cube_npz(ck)
            img = Image.open(pth).convert("RGB")
            try:
                rgb = np.asarray(img)
            finally:
                img.close()
            if rgb.shape[:2] != cube.shape[:2]:
                messagebox.showerror(
                    "拼接失败",
                    f"图 {ki + 1} 伪彩空间 {rgb.shape[0]}×{rgb.shape[1]} 与立方体 {cube.shape[0]}×{cube.shape[1]} 不一致",
                )
                return
            wl_arr = np.asarray(wl, dtype=np.float64).ravel()
            if wls_ref is None:
                wls_ref = wl_arr.copy()
            elif wl_arr.shape != wls_ref.shape or not np.allclose(wl_arr, wls_ref, rtol=1e-5, atol=1e-4):
                messagebox.showerror("拼接失败", f"图 {ki + 1} 波长轴与首张不一致，无法拼接光谱")
                return
            rgbs.append(rgb.astype(np.uint8, copy=False))
            cubes.append(np.asarray(cube, dtype=np.float32, copy=False))
        assert wls_ref is not None
        lay = str(self.var_mosaic_2_layout.get()).strip().lower()
        try:
            if n == 2:
                if lay in ("diag45", "45"):
                    lay = "d45"
                if lay not in ("lr", "tb", "d45"):
                    lay = "lr"
                rgb_o, cube_o = self._mosaic_stitch_two_layout(rgbs, cubes, lay)
            else:
                rgb_o, cube_o = self._mosaic_stitch_four_quads(rgbs, cubes)
        except Exception as e:
            messagebox.showerror("拼接失败", str(e))
            return
        self.mosaic_preview_rgb = rgb_o
        self.mosaic_preview_cube = cube_o
        self.mosaic_preview_wavelengths = wls_ref
        hh = int(rgb_o.shape[0])
        ww = int(rgb_o.shape[1])
        h_cm = min(int(r.shape[0]) for r in rgbs)
        w_cm = min(int(r.shape[1]) for r in rgbs)
        h2c = h_cm // 2
        w2c = w_cm // 2
        if n == 2:
            if lay == "lr":
                self.mosaic_last_meta = {
                    "kind": "hsi_mosaic_v1",
                    "layout": "lr",
                    "h_out": hh,
                    "w_out": ww,
                    "left_width": int(w2c),
                }
            elif lay == "tb":
                self.mosaic_last_meta = {
                    "kind": "hsi_mosaic_v1",
                    "layout": "tb",
                    "h_out": hh,
                    "w_out": ww,
                    "top_height": int(h2c),
                }
            else:
                self.mosaic_last_meta = {
                    "kind": "hsi_mosaic_v1",
                    "layout": "d45",
                    "h_out": hh,
                    "w_out": ww,
                }
        else:
            self.mosaic_last_meta = {"kind": "hsi_mosaic_v1", "layout": "quad4", "h_out": hh, "w_out": ww}
        self.ax_mosaic.clear()
        self.ax_mosaic.imshow(rgb_o)
        self.ax_mosaic.axis("off")
        hh, ww, bb = int(rgb_o.shape[0]), int(rgb_o.shape[1]), int(cube_o.shape[2])
        self.ax_mosaic.set_title(f"拼接预览｜{ww}×{hh}｜{bb} 波段")
        self.fig_cc_pick.tight_layout()
        self.canvas_cc_pick.draw()
        messagebox.showinfo("拼接", f"完成：伪彩 / 立方体 {ww} × {hh}，{bb} 波段")

    def mosaic_save_outputs(self) -> None:
        if (
            self.mosaic_preview_rgb is None
            or self.mosaic_preview_cube is None
            or self.mosaic_preview_wavelengths is None
        ):
            messagebox.showwarning("提示", "请先「执行拼接并预览」")
            return
        fp = filedialog.asksaveasfilename(
            title="保存拼接伪彩 PNG",
            defaultextension=".png",
            initialfile="mosaic_rgb.png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("TIFF", "*.tif"), ("任意", "*.*")],
        )
        if not fp:
            return
        outp = Path(fp)
        from PIL import Image

        im = Image.fromarray(np.asarray(self.mosaic_preview_rgb, dtype=np.uint8))
        try:
            suf = outp.suffix.lower()
            if suf in (".jpg", ".jpeg"):
                im.convert("RGB").save(str(outp), quality=93)
            else:
                im.save(str(outp))
        except OSError as e:
            messagebox.showerror("保存伪彩失败", str(e))
            return
        npz_path = outp.with_name(outp.stem + "_hyperspectral_cube.npz")
        try:
            cube_io.save_cube_npz(
                outp.parent,
                self.mosaic_preview_cube,
                np.asarray(self.mosaic_preview_wavelengths, dtype=np.float64),
                path=npz_path,
            )
        except OSError as e:
            messagebox.showerror("保存立方体失败", str(e))
            return
        saved_msg = [str(outp.resolve()), str(npz_path.resolve())]
        if self.mosaic_last_meta is not None:
            try:
                jpath = outp.with_name(outp.stem + "_mosaic_layout.json")
                jpath.write_text(
                    json.dumps(self.mosaic_last_meta, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                saved_msg.append(str(jpath.resolve()))
            except OSError as e:
                messagebox.showwarning("布局文件", f"立方体已保存，但写入拼接布局 JSON 失败：{e}")
        if self.mosaic_cc_tile_map is not None:
            try:
                tlab = outp.with_name(outp.stem + "_mosaic_tile_labels.npz")
                np.savez_compressed(str(tlab), tile_labels=np.asarray(self.mosaic_cc_tile_map, dtype=np.uint8))
                saved_msg.append(str(tlab.resolve()))
            except OSError as e:
                messagebox.showwarning("图源栅格", f"写入 {tlab.name} 失败：{e}")
        messagebox.showinfo("已保存", "\n".join(saved_msg))

    def _t3_inference_result_on_rgb(
        self,
        rgb: np.ndarray,
        labels_hw: np.ndarray,
        *,
        n_classes: int,
        skip_class_indices: set[int] | frozenset[int] | None = None,
        blend_alpha: float = 0.52,
        overlay_fg_only_mask: np.ndarray | None = None,
        seg_for_boundaries: np.ndarray | None = None,
    ) -> np.ndarray:
        """在伪彩色底图上按预测类别半透明叠色（可选跳过若干类）。

        *overlay_fg_only_mask*
            若为布尔阵 (H,W)  True，仅在 True 像素上叠类别色（otsu_cc 精炼时常用）。
        *seg_for_boundaries*
            若给定且在鉴别精炼为 ``none`` 时使用：先画 SLIC 外轮廓再叠色。
        """

        skip = frozenset(skip_class_indices or ())
        if seg_for_boundaries is not None:
            from skimage.segmentation import mark_boundaries

            seg_u = np.asarray(seg_for_boundaries, dtype=np.int32)
            if seg_u.shape[:2] == rgb.shape[:2]:
                base = np.asarray(rgb, dtype=np.float32) / 255.0
                marked = mark_boundaries(base, seg_u, mode="outer").astype(np.float32)
                vis = np.clip(marked * 255.0, 0.0, 255.0)
            else:
                vis = np.asarray(rgb, dtype=np.float32).copy()
        else:
            vis = np.asarray(rgb, dtype=np.float32).copy()
        fg_m: np.ndarray | None = None
        if overlay_fg_only_mask is not None:
            fg_m = np.asarray(overlay_fg_only_mask, dtype=bool).reshape(rgb.shape[:2])
            if fg_m.shape != rgb.shape[:2]:
                fg_m = None
        palette = self._class_paint_palette().astype(np.float32)
        alpha = float(np.clip(blend_alpha, 0.15, 0.92))
        max_lab = max(int(labels_hw.max()), max(0, n_classes - 1))
        for c in range(max_lab + 1):
            if c in skip:
                continue
            m = labels_hw == c
            if fg_m is not None:
                m = m & fg_m
            if not np.any(m):
                continue
            col = palette[c % len(palette)]
            vis[m] = vis[m] * (1.0 - alpha) + col * alpha
        return np.clip(vis, 0.0, 255.0).astype(np.uint8)

    def _pseudocolor(self, lab: np.ndarray, ncls: int) -> np.ndarray:
        palette = self._class_paint_palette()
        if ncls <= 0:
            ncls = int(lab.max()) + 1
        out = np.zeros(lab.shape + (3,), dtype=np.uint8)
        for c in range(int(lab.max()) + 1):
            m = lab == c
            col = palette[c % len(palette)]
            out[m] = col
        return out


def main():
    root = tk.Tk()
    root.title("高光谱·超像素·图卷积工作台")
    root.geometry("1280x860")
    HsiWorkbench(root)
    root.mainloop()


if __name__ == "__main__":
    main()
