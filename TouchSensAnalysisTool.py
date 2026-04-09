#!/usr/bin/env python3
"""
Touch Sensitivity Data Analysis Tool
GUI-only (Tkinter)
"""

from __future__ import annotations

import datetime as dt
import math
import os
import threading
import queue
from pathlib import Path
from typing import Iterable, Optional, Callable

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def _pick_font_family() -> str:
    preferred = ["Malgun Gothic", "NanumGothic", "AppleGothic", "DejaVu Sans"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            return name
    return "DejaVu Sans"


matplotlib.rcParams["font.family"] = [_pick_font_family()]
matplotlib.rcParams["axes.unicode_minus"] = False

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except Exception:  # pragma: no cover - GUI only
    tk = None
    filedialog = None
    messagebox = None
    ttk = None

from touch_sens.analysis import analyze_series, build_contact_mask, safe_parse_time
from touch_sens.common import (
    build_sample_id,
    data_root_tag,
    extract_replicate_id,
    group_sort_key,
    log_line,
    material_option_from_stem,
    parse_filename,
    safe_ascii_title,
    safe_filename,
    to_float_size,
)
from touch_sens.core import Y_COL
from touch_sens.models import FileMeta
from touch_sens.plot_helpers import annotate_boxplot, annotate_points, apply_boxplot_margins, apply_xlim_padding
from touch_sens.stats import aggregate_replicates, build_descriptive_stats, compute_group_stats


SKIP_PREFIXES = ("dashboard_",)


class CancelledError(Exception):
    pass



def write_plot_per_file(out_path: Path, x: np.ndarray, y: np.ndarray, title: str, time_ok: bool, metrics: dict):
    plt.figure(figsize=(12, 4))
    plt.plot(x, y, label=Y_COL, alpha=0.8)
    plt.ylim(0, 1000)
    plt.xlabel("Time (ms, relative)" if time_ok else "Index")
    plt.ylabel(Y_COL)
    plt.title(safe_ascii_title(title))
    plt.grid(True)
    text = (
        f"plateau_mean={metrics.get('plateau_mean', np.nan):.2f}\n"
        f"contact_mean={metrics.get('contact_mean', np.nan):.2f}\n"
        f"contact_p95={metrics.get('contact_p95', np.nan):.2f}\n"
        f"noise_sigma_idle={metrics.get('noise_sigma_idle', np.nan):.2f}"
    )
    plt.gca().text(0.01, 0.98, text, transform=plt.gca().transAxes, va="top", ha="left", fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def _shade_contact(ax, x: np.ndarray, contact_mask: np.ndarray):
    if contact_mask is None or contact_mask.sum() == 0:
        return
    in_run = False
    start = None
    for i, on in enumerate(contact_mask):
        if on and not in_run:
            in_run = True
            start = x[i]
        if in_run and (not on or i == len(contact_mask) - 1):
            end = x[i] if not on else x[i]
            ax.axvspan(start, end, color="orange", alpha=0.12)
            in_run = False


def write_tuning_plot(out_path: Path, x: np.ndarray, y: np.ndarray, title: str, time_ok: bool, metrics: dict, df: pd.DataFrame):
    reading = pd.to_numeric(df.get("Reading_Button0"), errors="coerce").to_numpy(dtype=float) \
        if "Reading_Button0" in df.columns else None
    baseline = pd.to_numeric(df.get("Baseline_Button0"), errors="coerce").to_numpy(dtype=float) \
        if "Baseline_Button0" in df.columns else None
    threshold = pd.to_numeric(df.get("Threshold_Button0"), errors="coerce").to_numpy(dtype=float) \
        if "Threshold_Button0" in df.columns else None
    state = pd.to_numeric(df.get("State_Button0"), errors="coerce").to_numpy(dtype=float) \
        if "State_Button0" in df.columns else None

    contact_mask = (state > 0) if state is not None else metrics.get("contact_mask")
    contact_level = metrics.get("contact_level", np.nan)
    idle_p99 = metrics.get("idle_p99", np.nan)

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12, 9), sharex=True)

    ax0 = axes[0]
    if reading is not None:
        ax0.plot(x, reading, label="Reading", color="tab:blue", linewidth=1.0, alpha=0.8)
    if baseline is not None:
        ax0.plot(x, baseline, label="Baseline", color="tab:gray", linewidth=1.0, alpha=0.8)
    ax0.set_ylabel("Raw/BL")
    ax0.set_title(f"{safe_ascii_title(title)} | Raw vs Baseline")
    ax0.grid(True, alpha=0.3)
    ax0.set_ylim(0, 1000)
    _shade_contact(ax0, x, contact_mask)
    h0, l0 = ax0.get_legend_handles_labels()
    if h0:
        ax0.legend(loc="upper right", fontsize=8)

    ax1 = axes[1]
    ax1.plot(x, y, label="Deviation", color="tab:orange", linewidth=1.0, alpha=0.9)
    if threshold is not None:
        ax1.plot(x, threshold, label="Threshold (csv)", color="tab:red", linewidth=1.0, alpha=0.8)
    if np.isfinite(contact_level):
        ax1.axhline(contact_level, color="black", linestyle="--", linewidth=0.9, alpha=0.7,
                    label="Contact level (calc)")
    if np.isfinite(idle_p99):
        ax1.axhline(idle_p99, color="tab:green", linestyle=":", linewidth=0.9, alpha=0.7,
                    label="Idle p99")
        ax1.axhline(-idle_p99, color="tab:green", linestyle=":", linewidth=0.9, alpha=0.4)
    ax1.set_ylabel("Deviation")
    ax1.set_title("Deviation vs Thresholds")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1000)
    _shade_contact(ax1, x, contact_mask)
    ax1.legend(loc="upper right", fontsize=8)

    ax2 = axes[2]
    if threshold is not None:
        ax2.plot(x, y - threshold, label="Deviation - Threshold", color="tab:purple", linewidth=1.0)
    if np.isfinite(contact_level):
        ax2.plot(x, y - contact_level, label="Deviation - ContactLevel", color="tab:olive", linewidth=1.0)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Margin")
    ax2.set_title("Threshold Margin")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1000)
    _shade_contact(ax2, x, contact_mask)
    h2, l2 = ax2.get_legend_handles_labels()
    if h2:
        ax2.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Time (ms, relative)" if time_ok else "Index")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_idle_contact_hist(out_path: Path, y: np.ndarray, metrics: dict, contact_mask: Optional[np.ndarray]):
    idle_mask = metrics.get("idle_mask")
    if idle_mask is None:
        return
    if contact_mask is None:
        contact_mask = metrics.get("contact_mask")
    if contact_mask is None:
        return

    idle_vals = y[idle_mask]
    contact_vals = y[contact_mask]
    if idle_vals.size == 0 or contact_vals.size == 0:
        return

    plt.figure(figsize=(10, 4))
    bins = 60
    plt.hist(idle_vals, bins=bins, alpha=0.6, label="Idle (baseline)", color="tab:blue", density=True)
    plt.hist(contact_vals, bins=bins, alpha=0.6, label="Contact", color="tab:orange", density=True)

    idle_p99 = metrics.get("idle_p99", np.nan)
    contact_level = metrics.get("contact_level", np.nan)
    if np.isfinite(idle_p99):
        plt.axvline(idle_p99, color="tab:green", linestyle=":", linewidth=1.0, label="Idle p99")
    if np.isfinite(contact_level):
        plt.axvline(contact_level, color="black", linestyle="--", linewidth=1.0, label="Contact level")

    plt.title("Deviation Distribution: Idle vs Contact")
    plt.xlabel("Deviation")
    plt.ylabel("Density")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_idle_contact_hist_arrays(out_path: Path, idle_vals: np.ndarray, contact_vals: np.ndarray, title: str):
    if idle_vals.size == 0 or contact_vals.size == 0:
        return
    plt.figure(figsize=(10, 4))
    bins = 60
    plt.hist(idle_vals, bins=bins, alpha=0.6, label="Idle (baseline)", color="tab:blue", density=True)
    plt.hist(contact_vals, bins=bins, alpha=0.6, label="Contact", color="tab:orange", density=True)
    plt.title(title)
    plt.xlabel("Deviation")
    plt.ylabel("Density")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

def _filtered_groups(values: Iterable[str], use_default_sort: bool = True) -> list[str]:
    groups = [g for g in values if str(g).strip() != ""]
    return sorted(groups, key=group_sort_key if use_default_sort else None)


def _build_boxplot_n_labels(data: list[np.ndarray]) -> list[str]:
    labels = []
    for d in data:
        vals = pd.to_numeric(pd.Series(d), errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            labels.append("")
            continue
        labels.append(f"n={vals.size}")
    return labels


def _build_boxplot_detail_lines(group_labels: list[str], data: list[np.ndarray]) -> list[str]:
    lines = ["Detail (index: min/q1/median/q3/max)"]
    for i, (group, d) in enumerate(zip(group_labels, data), start=1):
        vals = pd.to_numeric(pd.Series(d), errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        dmin = float(np.min(vals))
        dmax = float(np.max(vals))
        g = str(group)
        if len(g) > 18:
            g = g[:17] + "~"
        lines.append(f"{i:>2} {g}: {dmin:.1f}/{q1:.1f}/{med:.1f}/{q3:.1f}/{dmax:.1f}")
    return lines


def _draw_boxplot_detail_box(fig: plt.Figure, lines: list[str]):
    if not lines:
        return
    max_rows = 24
    hidden = max(0, len(lines) - max_rows)
    shown = lines[:max_rows]
    if hidden > 0:
        shown.append(f"... (+{hidden} more)")
    row_count = len(shown)
    if row_count <= 12:
        fs = 7.0
    elif row_count <= 18:
        fs = 6.2
    else:
        fs = 5.6
    panel = fig.add_axes([0.70, 0.12, 0.29, 0.80])
    panel.set_axis_off()
    panel.text(
        0.0,
        1.0,
        "\n".join(shown),
        va="top",
        ha="left",
        fontsize=fs,
        family="DejaVu Sans Mono",
        transform=panel.transAxes,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", alpha=0.92),
        clip_on=True,
    )


def write_boxplot(out_path: Path, df: pd.DataFrame, use_default_sort: bool = True):
    groups = _filtered_groups(df["group_key"].dropna().unique(), use_default_sort=use_default_sort)
    data = [df.loc[df["group_key"] == g, "plateau_mean"].dropna().values for g in groups]
    plt.figure(figsize=(max(7, len(groups) * 0.92), 5.0))
    plt.boxplot(data, tick_labels=groups, showfliers=False, whis=(0, 100))
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.ylabel("plateau_mean")
    plt.ylim(0, 1000)
    plt.title("Plateau Mean by Condition")
    ax = plt.gca()
    labels = _build_boxplot_n_labels(data)
    y_pad = max(10.0, (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.04)
    annotate_boxplot(ax, list(range(1, len(groups) + 1)), data, labels, y_pad)
    ax.text(
        0.01,
        0.02,
        "Label: n only (detail in right-side box)",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7),
    )
    fig = plt.gcf()
    detail_lines = _build_boxplot_detail_lines(groups, data)
    _draw_boxplot_detail_box(fig, detail_lines)
    apply_xlim_padding(ax, len(groups))
    apply_boxplot_margins()
    fig.subplots_adjust(left=0.08, right=0.68, bottom=0.18, top=0.90)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_offset_plot(out_path: Path, df: pd.DataFrame, col: str, title: str, use_default_sort: bool = True):
    if col not in df.columns:
        return
    groups = _filtered_groups(df["group_key"].dropna().unique(), use_default_sort=use_default_sort)
    xs = []
    ys = []
    for i, g in enumerate(groups):
        vals = df.loc[df["group_key"] == g, col].dropna().values
        for v in vals:
            xs.append(i)
            ys.append(v)
    if not xs:
        return
    plt.figure(figsize=(max(6, len(groups) * 0.6), 4))
    plt.scatter(xs, ys, alpha=0.7)
    plt.xticks(range(len(groups)), groups, rotation=45, ha="right", fontsize=8)
    plt.ylabel(col)
    plt.title(title)
    if ys:
        y_min = float(np.nanmin(ys))
        y_max = float(np.nanmax(ys))
        if np.isfinite(y_min) and np.isfinite(y_max):
            pad = max((y_max - y_min) * 0.15, 5.0)
            plt.ylim(y_min - pad, y_max + pad)
    ax = plt.gca()
    means = []
    for g in groups:
        vals = df.loc[df["group_key"] == g, col].dropna().values
        means.append(float(np.mean(vals)) if len(vals) else np.nan)
    cis = []
    for g in groups:
        vals = df.loc[df["group_key"] == g, col].dropna().values
        if len(vals) >= 2:
            sd = float(np.std(vals, ddof=1))
            ci = 1.96 * (sd / math.sqrt(len(vals)))
        else:
            ci = float("nan")
        cis.append(ci)
    y_pad = max((np.nanmax(means) - np.nanmin(means)) * 0.06, 8.0) if len(means) > 0 else 8.0
    labels = []
    for m, ci in zip(means, cis):
        labels.append(f"{m:.2f}+/-{ci:.2f}" if np.isfinite(ci) else f"{m:.2f}")
    annotate_points(ax, list(range(len(groups))), means, labels, y_pad if np.isfinite(y_pad) else 8.0)
    apply_xlim_padding(ax, len(groups))
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_overlay_plots(out_dir: Path, df: pd.DataFrame):
    for group in sorted(df["group_key"].dropna().unique()):
        gdf = df[df["group_key"] == group].copy()
        if gdf.empty:
            continue

        vals = gdf["plateau_mean"].values
        if not np.isfinite(vals).any():
            continue
        median_val = np.nanmedian(vals)
        gdf["median_dist"] = np.abs(gdf["plateau_mean"] - median_val)
        highlight_idx = gdf["median_dist"].idxmin() if gdf["median_dist"].notna().any() else None

        plt.figure(figsize=(10, 4))
        for idx, row in gdf.iterrows():
            signal = row.get("plateau_signal")
            if signal is None or len(signal) == 0:
                continue
            xs = np.arange(len(signal), dtype=float)
            if idx == highlight_idx:
                plt.plot(xs, signal, linewidth=2.0, color="crimson", alpha=0.9, label="median-closest")
            else:
                plt.plot(xs, signal, linewidth=1.0, alpha=0.5, color="steelblue")

        plt.title(f"Plateau Overlay: {group}")
        plt.xlabel("Plateau sample index")
        plt.ylabel("Baseline-normalized signal")
        plt.grid(True)
        plt.ylim(0, 1000)
        plt.gca().text(0.01, 0.98, f"median plateau_mean={median_val:.2f}", transform=plt.gca().transAxes,
                       va="top", ha="left", fontsize=8)
        if highlight_idx is not None:
            plt.legend(loc="best")
        plt.tight_layout()
        out_path = out_dir / f"overlay_{safe_filename(group)}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        plt.close()


def write_overlay_by_key(out_dir: Path, df: pd.DataFrame, key_col: str, title_prefix: str):
    for key in sorted(df[key_col].dropna().unique()):
        gdf = df[df[key_col] == key].copy()
        if gdf.empty:
            continue

        vals = gdf["plateau_mean"].values
        if not np.isfinite(vals).any():
            continue
        median_val = np.nanmedian(vals)
        gdf["median_dist"] = np.abs(gdf["plateau_mean"] - median_val)
        highlight_idx = gdf["median_dist"].idxmin() if gdf["median_dist"].notna().any() else None

        plt.figure(figsize=(10, 4))
        for idx, row in gdf.iterrows():
            signal = row.get("plateau_signal")
            if signal is None or len(signal) == 0:
                continue
            xs = np.arange(len(signal), dtype=float)
            if idx == highlight_idx:
                plt.plot(xs, signal, linewidth=2.0, color="crimson", alpha=0.9, label="median-closest")
            else:
                plt.plot(xs, signal, linewidth=1.0, alpha=0.5, color="steelblue")

        plt.title(f"{title_prefix}: {key}")
        plt.xlabel("Plateau sample index")
        plt.ylabel("Baseline-normalized signal")
        plt.grid(True)
        plt.ylim(0, 1000)
        plt.gca().text(
            0.01,
            0.98,
            f"median plateau_mean={median_val:.2f}",
            transform=plt.gca().transAxes,
            va="top",
            ha="left",
            fontsize=8,
        )
        if highlight_idx is not None:
            plt.legend(loc="best")
        plt.tight_layout()
        out_path = out_dir / f"overlay_{safe_filename(str(key))}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        plt.close()

def _material_option_sort_key(opt: str):
    parts = str(opt).split("_")
    if len(parts) >= 3:
        return group_sort_key(f"{parts[0]}|{parts[1]}|{parts[2]}")
    return (99, 99, str(opt), 99, "")


def write_dispersion_by_key(out_dir: Path, df: pd.DataFrame, key_col: str, title_prefix: str):
    groups = [g for g in df[key_col].dropna().unique() if str(g).strip() != ""]
    groups = sorted(groups, key=group_sort_key)
    if not groups:
        return
    if key_col == "material_option":
        groups = sorted(groups, key=_material_option_sort_key)
    else:
        groups = sorted(groups, key=group_sort_key)
    plt.figure(figsize=(max(6, len(groups) * 0.7), 4.2))
    ax = plt.gca()
    for i, g in enumerate(groups):
        vals = pd.to_numeric(df.loc[df[key_col] == g, "plateau_mean"], errors="coerce").dropna().values
        if len(vals) == 0:
            continue
        xs = np.full_like(vals, i, dtype=float) + (np.random.rand(len(vals)) - 0.5) * 0.2
        ax.scatter(xs, vals, alpha=0.6, s=16)
        ax.plot([i - 0.2, i + 0.2], [np.mean(vals), np.mean(vals)], color="black", linewidth=1.2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("plateau_mean")
    ax.set_title(title_prefix)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "dispersion_plateau_mean.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()



def write_analysis_guide(output_root: Path):
    guide = """# Touch Sensitivity Analysis Guide (GUI)

## Input
- Required columns: `Time`, `Deviation_Button0`
- Optional columns: `Reading_Button0`, `Baseline_Button0`, `Threshold_Button0`, `State_Button0`
- Filename format: `[Serial]_[Material]_[Size]_[Pad].csv`

## Core Logic
- Idle/noise estimation from lower-activity samples
- Contact detection using dynamic threshold and minimum run length
- Optional fallback contact detection (drift-corrected sigma, then quantile threshold)
- Plateau extraction from upper quantile of contact samples
- Replicate QC and aggregation

## Outputs
- `raw_summary_qc.csv`: per-file metrics + QC result
- `raw_summary.csv`: selected raw columns
- `summary.csv`: replicate-aggregated summary
- `group_stats.csv`: group-level mean/std/CI
- `comparison_contact_basis.csv`: side-by-side comparison for `deviation` vs `reading` (when `Contact=both`)
- `plots/`: waveform, tuning, boxplot, overlay, dispersion images
- `analysis.log`: progress/errors
- `contact_mode`: detection mode used per file (`sigma`, `drift_sigma`, `quantile_xx`, ...)

## Filter
- GUI filter supports `Material`, `Size`, `Pad`
- `All data (no filter)` ignores token filters
"""
    out_path = output_root / "analysis_guide_ko.md"
    out_path.write_text(guide, encoding="utf-8")
def write_material_plot(out_path: Path, df: pd.DataFrame):
    f = df.copy()
    f = f[f["pad"].astype(str) == "Na"]
    if f.empty:
        return
    f["size_num"] = f["size"].apply(to_float_size)
    f["size_is_text"] = f["size_num"].isna().astype(int)
    f = f.sort_values(["size_is_text", "size_num", "size", "material"])
    f["label"] = f["material"].astype(str) + "|" + f["size"].astype(str)
    labels = list(dict.fromkeys(f["label"].tolist()))
    data = [f.loc[f["label"] == l, "plateau_mean"].dropna().values for l in labels]

    plt.figure(figsize=(max(7, len(labels) * 0.92), 5.0))
    plt.boxplot(data, tick_labels=labels, showfliers=False, whis=(0, 100))
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.ylabel("plateau_mean")
    plt.title("Material -> Size (Pad=Na)")
    plt.ylim(0, 1000)
    ax = plt.gca()
    labels_text = _build_boxplot_n_labels(data)
    y_pad = max(10.0, (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.04)
    annotate_boxplot(ax, list(range(1, len(labels) + 1)), data, labels_text, y_pad)
    ax.text(
        0.01,
        0.02,
        "Label: n only (detail in right-side box)",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7),
    )
    fig = plt.gcf()
    detail_lines = _build_boxplot_detail_lines(labels, data)
    _draw_boxplot_detail_box(fig, detail_lines)
    apply_xlim_padding(ax, len(labels))
    apply_boxplot_margins()
    fig.subplots_adjust(left=0.08, right=0.68, bottom=0.18, top=0.90)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_pad_plot(out_path: Path, df: pd.DataFrame):
    f = df.copy()
    pad_str = f["pad"].astype(str)
    f = f[pad_str.str.contains("Ag", na=False) | pad_str.str.contains("Ni", na=False)]
    if f.empty:
        return
    f["size_num"] = f["size"].apply(to_float_size)
    f = f[f["size_num"] >= 8]
    f = f.sort_values(["size_num", "size", "pad"])
    f["label"] = f["size"].astype(str) + "|" + f["pad"].astype(str)
    labels = list(dict.fromkeys(f["label"].tolist()))
    data = [f.loc[f["label"] == l, "plateau_mean"].dropna().values for l in labels]

    plt.figure(figsize=(max(7, len(labels) * 0.92), 5.0))
    plt.boxplot(data, tick_labels=labels, showfliers=False, whis=(0, 100))
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.ylabel("plateau_mean")
    plt.title("Pad (Ag/Ni) by Size")
    plt.ylim(0, 1000)
    ax = plt.gca()
    labels_text = _build_boxplot_n_labels(data)
    y_pad = max(10.0, (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.04)
    annotate_boxplot(ax, list(range(1, len(labels) + 1)), data, labels_text, y_pad)
    ax.text(
        0.01,
        0.02,
        "Label: n only (detail in right-side box)",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7),
    )
    fig = plt.gcf()
    detail_lines = _build_boxplot_detail_lines(labels, data)
    _draw_boxplot_detail_box(fig, detail_lines)
    apply_xlim_padding(ax, len(labels))
    apply_boxplot_margins()
    fig.subplots_adjust(left=0.08, right=0.68, bottom=0.18, top=0.90)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def _resolve_contact_bases(contact_basis: str) -> list[str]:
    mode = str(contact_basis or "deviation").strip().lower()
    if mode == "both":
        return ["deviation", "reading"]
    if mode in ("deviation", "reading"):
        return [mode]
    return ["deviation"]


def _reading_contact_mask(
    df: pd.DataFrame,
    valid: np.ndarray,
    contact_fallback_enabled: bool = False,
    contact_fallback_quantile: float = 0.85,
) -> tuple[Optional[np.ndarray], float, str]:
    if "Reading_Button0" not in df.columns:
        return None, float("nan"), "missing_reading"
    reading = pd.to_numeric(df.get("Reading_Button0"), errors="coerce").to_numpy(dtype=float)
    baseline = (
        pd.to_numeric(df.get("Baseline_Button0"), errors="coerce").to_numpy(dtype=float)
        if "Baseline_Button0" in df.columns
        else np.zeros(len(reading), dtype=float)
    )
    signal = reading - baseline
    return build_contact_mask(
        signal,
        valid,
        enable_fallback=contact_fallback_enabled,
        fallback_quantile=contact_fallback_quantile,
    )


def _write_contact_basis_comparison(out_path: Path, df_qc_all: pd.DataFrame):
    if df_qc_all.empty or "contact_basis" not in df_qc_all.columns:
        return
    bases = sorted([b for b in df_qc_all["contact_basis"].dropna().unique() if str(b).strip()])
    if len(bases) < 2:
        return

    key_cols = ["source_file", "serial", "material", "size", "pad", "material_option", "group_key", "rep_id"]
    metric_cols = [
        "plateau_mean",
        "plateau_median",
        "plateau_trimmed_mean",
        "contact_mean",
        "contact_p95",
        "contact_duration_ms",
        "plateau_duration_ms",
        "snr_plateau",
        "contact_mode",
        "qc_valid",
        "qc_reason",
    ]
    use_cols = [c for c in key_cols + ["contact_basis"] + metric_cols if c in df_qc_all.columns]
    base = df_qc_all[use_cols].copy()
    comp = base.pivot_table(
        index=[c for c in key_cols if c in base.columns],
        columns="contact_basis",
        values=[c for c in metric_cols if c in base.columns],
        aggfunc="first",
    )
    if comp.empty:
        return
    comp.columns = [f"{m}_{b}" for (m, b) in comp.columns]
    comp = comp.reset_index()
    if "plateau_mean_deviation" in comp.columns and "plateau_mean_reading" in comp.columns:
        comp["delta_plateau_mean_reading_minus_deviation"] = (
            pd.to_numeric(comp["plateau_mean_reading"], errors="coerce")
            - pd.to_numeric(comp["plateau_mean_deviation"], errors="coerce")
        )
    if "contact_duration_ms_deviation" in comp.columns and "contact_duration_ms_reading" in comp.columns:
        comp["delta_contact_duration_ms_reading_minus_deviation"] = (
            pd.to_numeric(comp["contact_duration_ms_reading"], errors="coerce")
            - pd.to_numeric(comp["contact_duration_ms_deviation"], errors="coerce")
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out_path, index=False, encoding="utf-8-sig")


def analyze_folder(
    data_root: Path,
    output_base: Path,
    log_fp: Optional[Path],
    ignore_name_rule: bool = False,
    group_by: Optional[Iterable[str]] = None,
    replicate_agg: str = "median",
    rep_metric_col: str = "plateau_mean",
    min_plateau_ms: float = 400.0,
    min_snr: float = 20.0,
    min_valid_reps: int = 2,
    cancel_event: Optional["threading.Event"] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    token_filters: Optional[dict[str, set[str]]] = None,
    all_data_mode: bool = False,
    tuning_mode: str = "all",
    waveform_mode: str = "all",
    boxplot_mode: str = "both",
    descriptive_enabled: bool = False,
    descriptive_group_by: str = "material",
    descriptive_scope: str = "selected",
    contact_basis: str = "deviation",
    contact_fallback_enabled: bool = True,
    contact_fallback_quantile: float = 0.85,
):
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = data_root_tag(data_root)
    output_root = output_base / f"{tag}_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    if log_fp is None:
        log_fp = output_root / "analysis.log"

    csv_files = [p for p in data_root.rglob("*.csv") if "output_" not in p.parts]
    if not csv_files:
        log_line(log_fp, f"[NO_CSV] {data_root}", log_cb)
        return output_root

    invalid_names: list[str] = []
    analyzed_files: list[str] = []
    error_files: list[str] = []

    records = []
    idle_contact_accum: dict[str, dict[str, dict[str, list[float]]]] = {}
    basis_modes = _resolve_contact_bases(contact_basis)
    log_line(log_fp, f"[CONTACT_BASIS] {','.join(basis_modes)}", log_cb)

    group_fields = list(group_by) if group_by else ["material", "size", "pad"]
    token_filters = token_filters or {}
    if token_filters and not all_data_mode:
        log_line(
            log_fp,
            f"[FILTER] token_filters={ {k: sorted(list(v)) for k, v in token_filters.items()} }",
            log_cb,
        )

    for i, csv_path in enumerate(sorted(csv_files), start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("User cancelled analysis")
        log_line(log_fp, f"[PROGRESS] {i}/{len(csv_files)} {csv_path.name}", log_cb)
        if csv_path.name.startswith(SKIP_PREFIXES):
            log_line(log_fp, f"[SKIP_PREFIX] {csv_path.name}", log_cb)
            continue
        if ignore_name_rule:
            meta = FileMeta(serial=csv_path.stem, material="", size="", pad="")
        else:
            meta = parse_filename(csv_path, log_fp, log_cb)
            if meta is None:
                invalid_names.append(csv_path.name)
                continue
        option_key = material_option_from_stem(csv_path.stem)
        if token_filters and not all_data_mode:
            tokens = csv_path.stem.split("_")
            material = meta.material if meta.material else (tokens[1] if len(tokens) > 1 else "")
            size = meta.size if meta.size else (tokens[2] if len(tokens) > 2 else "")
            pad = meta.pad if meta.pad else (tokens[3] if len(tokens) > 3 else "")
            ok = True
            if token_filters.get("material") and material not in token_filters["material"]:
                ok = False
            if token_filters.get("size") and size not in token_filters["size"]:
                ok = False
            if token_filters.get("pad") and pad not in token_filters["pad"]:
                ok = False
            if not ok:
                log_line(log_fp, f"[SKIP_FILTER] {csv_path.name}", log_cb)
                continue

        try:
            base_stem, rep_id = extract_replicate_id(csv_path.stem)
            df = pd.read_csv(csv_path)
            x, y, valid, time_ok = safe_parse_time(df)
        except KeyError as e:
            log_line(log_fp, f"[MISSING_COL] {csv_path.name}: {e}", log_cb)
            error_files.append(csv_path.name)
            continue
        except Exception as e:
            log_line(log_fp, f"[FAIL] {csv_path.name}: {e}", log_cb)
            error_files.append(csv_path.name)
            continue

        rel = csv_path.relative_to(data_root)
        reading_mask = None
        reading_level = float("nan")
        reading_mode = "none"
        if "reading" in basis_modes:
            reading_mask, reading_level, reading_mode = _reading_contact_mask(
                df,
                valid,
                contact_fallback_enabled=contact_fallback_enabled,
                contact_fallback_quantile=contact_fallback_quantile,
            )
        for basis in basis_modes:
            contact_mask_override = None
            contact_level_override = None
            contact_mode_override = None
            if basis == "reading":
                if reading_mask is None:
                    log_line(log_fp, f"[READING_SKIP] {csv_path.name}: missing Reading_Button0", log_cb)
                    continue
                contact_mask_override = reading_mask
                contact_level_override = reading_level
                contact_mode_override = reading_mode

            try:
                metrics = analyze_series(
                    x,
                    y,
                    valid,
                    time_ok,
                    contact_mask_override=contact_mask_override,
                    contact_level_override=contact_level_override,
                    contact_mode_override=contact_mode_override,
                    contact_fallback_enabled=contact_fallback_enabled,
                    contact_fallback_quantile=contact_fallback_quantile,
                )
            except Exception as e:
                log_line(log_fp, f"[ANALYZE_FAIL] {csv_path.name} ({basis}): {e}", log_cb)
                continue

            plot_suffix = "" if len(basis_modes) == 1 else f"_{basis}"
            basis_plot_root = output_root / "plots" / (basis if len(basis_modes) > 1 else "")
            if waveform_mode in ("individual", "all"):
                plot_path = basis_plot_root / "waveforms" / rel.parent / f"{csv_path.stem}_waveform{plot_suffix}.png"
                try:
                    write_plot_per_file(plot_path, x, y, csv_path.name, time_ok, metrics)
                except Exception as e:
                    log_line(log_fp, f"[PLOT_FAIL] {csv_path.name} ({basis}): {e}", log_cb)

            if tuning_mode in ("individual", "all"):
                try:
                    tuning_path = basis_plot_root / "tuning" / rel.parent / f"{csv_path.stem}_tuning{plot_suffix}.png"
                    write_tuning_plot(tuning_path, x, y, csv_path.name, time_ok, metrics, df)
                except Exception as e:
                    log_line(log_fp, f"[TUNING_PLOT_FAIL] {csv_path.name} ({basis}): {e}", log_cb)

            if tuning_mode in ("idle_contact_hist", "all"):
                try:
                    state = pd.to_numeric(df.get("State_Button0"), errors="coerce").to_numpy(dtype=float) \
                        if "State_Button0" in df.columns else None
                    contact_mask = (state > 0) if state is not None else metrics.get("contact_mask")
                    hist_path = basis_plot_root / "tuning" / rel.parent / f"{csv_path.stem}_idle_contact_hist{plot_suffix}.png"
                    write_idle_contact_hist(hist_path, y, metrics, contact_mask)
                except Exception as e:
                    log_line(log_fp, f"[TUNING_HIST_FAIL] {csv_path.name} ({basis}): {e}", log_cb)

            if tuning_mode in ("material_accumulated", "all") and option_key:
                try:
                    idle_mask = metrics.get("idle_mask")
                    contact_mask = metrics.get("contact_mask")
                    if idle_mask is not None and contact_mask is not None:
                        by_basis = idle_contact_accum.setdefault(basis, {})
                        bucket = by_basis.setdefault(option_key, {"idle": [], "contact": []})
                        bucket["idle"].extend(y[idle_mask].tolist())
                        bucket["contact"].extend(y[contact_mask].tolist())
                except Exception:
                    pass

            plateau_mask = metrics["plateau_mask"]
            idle_samples = metrics["idle_samples"]
            baseline = float(np.median(idle_samples)) if len(idle_samples) > 0 else 0.0
            plateau_signal = y[plateau_mask] - baseline if plateau_mask is not None else np.array([])

            group_key = meta.group_key(group_fields)
            sample_id = build_sample_id(meta, group_fields, base_stem) + f"|contact_basis={basis}"
            records.append(
                {
                    "serial": meta.serial,
                    "material": meta.material,
                    "size": meta.size,
                    "pad": meta.pad,
                    "material_option": option_key,
                    "group_key": group_key,
                    "sample_id": sample_id,
                    "rep_id": rep_id,
                    "source_file": str(csv_path.name),
                    "contact_basis": basis,
                    "noise_sigma_idle": metrics["noise_sigma_idle"],
                    "idle_p99": metrics["idle_p99"],
                    "contact_mean": metrics["contact_mean"],
                    "contact_p95": metrics["contact_p95"],
                    "plateau_mean": metrics["plateau_mean"],
                    "plateau_median": metrics.get("plateau_median", np.nan),
                    "plateau_trimmed_mean": metrics.get("plateau_trimmed_mean", np.nan),
                    "contact_duration_ms": metrics["contact_duration_ms"],
                    "plateau_duration_ms": metrics["plateau_duration_ms"],
                    "snr_plateau": (metrics["plateau_mean"] / metrics["noise_sigma_idle"])
                    if np.isfinite(metrics["noise_sigma_idle"]) and metrics["noise_sigma_idle"] != 0
                    else np.nan,
                    "threshold_mean": float(pd.to_numeric(df.get("Threshold_Button0"), errors="coerce").mean())
                    if "Threshold_Button0" in df.columns else np.nan,
                    "plateau_signal": plateau_signal,
                    "contact_mode": metrics.get("contact_mode", ""),
                }
            )
            analyzed_files.append(f"{csv_path.name} [{basis}]")

    df = pd.DataFrame(records)
    if df.empty:
        log_line(log_fp, "[NO_VALID_DATA]", log_cb)
        return output_root

    basis_values = sorted([b for b in df["contact_basis"].dropna().unique() if str(b).strip()])
    if not basis_values:
        basis_values = ["deviation"]

    raw_summary_cols = [
        "contact_basis",
        "serial",
        "material",
        "size",
        "pad",
        "material_option",
        "group_key",
        "sample_id",
        "rep_id",
        "source_file",
        "noise_sigma_idle",
        "idle_p99",
        "contact_mean",
        "contact_p95",
        "plateau_mean",
        "plateau_median",
        "plateau_trimmed_mean",
        "contact_duration_ms",
        "plateau_duration_ms",
        "snr_plateau",
        "threshold_mean",
        "contact_mode",
        "qc_valid",
        "qc_reason",
        "plateau_signal",
    ]
    summary_cols = [
        "contact_basis",
        "serial",
        "material",
        "size",
        "pad",
        "material_option",
        "noise_sigma_idle",
        "idle_p99",
        "contact_mean",
        "contact_p95",
        "plateau_mean",
        "contact_duration_ms",
        "plateau_duration_ms",
        "snr_plateau",
        "threshold_mean",
        "n_reps",
        "n_valid_reps",
        "qc_failed",
        "rep_agg",
        "rep_metric_col",
        "plateau_rep",
        "rep_source_files",
    ]
    rep_frames: list[pd.DataFrame] = []
    qc_frames: list[pd.DataFrame] = []
    stats_frames: list[pd.DataFrame] = []
    use_default_sort = group_fields == ["material", "size", "pad"]

    for basis in basis_values:
        df_basis = df[df["contact_basis"] == basis].copy()
        if df_basis.empty:
            continue
        df_rep, df_qc = aggregate_replicates(
            df_basis,
            agg_metric=replicate_agg,
            metric_col=rep_metric_col,
            min_plateau_ms=min_plateau_ms,
            min_snr=min_snr,
            min_valid_reps=min_valid_reps,
        )
        df_rep["contact_basis"] = basis
        df_qc["contact_basis"] = basis
        rep_frames.append(df_rep)
        qc_frames.append(df_qc)

        stats_df = compute_group_stats(df_rep.copy())
        if not stats_df.empty:
            stats_df["contact_basis"] = basis
            stats_frames.append(stats_df)

        if descriptive_enabled:
            desc_src = df_qc.copy()
            if (
                descriptive_scope == "selected"
                and not all_data_mode
                and token_filters
                and token_filters.get(descriptive_group_by)
                and descriptive_group_by in desc_src.columns
            ):
                desc_src = desc_src[desc_src[descriptive_group_by].isin(token_filters[descriptive_group_by])]
            desc_df = build_descriptive_stats(desc_src, descriptive_group_by)
            if not desc_df.empty:
                desc_df["contact_basis"] = basis
                desc_name = f"descriptive_{descriptive_group_by}_{descriptive_scope}_{basis}.csv"
                desc_df.to_csv(output_root / desc_name, index=False, encoding="utf-8-sig")
                log_line(log_fp, f"[DESC_DONE] {desc_name}", log_cb)

        plots_dir = output_root / "plots" / (basis if len(basis_values) > 1 else "")
        if boxplot_mode in ("overall", "both"):
            write_boxplot(plots_dir / "boxplot_plateau_mean.png", df_rep, use_default_sort=use_default_sort)
        if waveform_mode in ("material_accumulated", "all"):
            write_overlay_by_key(
                plots_dir / "overlay_material_options",
                df_qc,
                "material_option",
                "Material Overlay",
            )
            write_overlay_plots(plots_dir / "overlay_groups", df_qc)
        write_material_plot(plots_dir / "material_size_padNa.png", df_rep)
        write_pad_plot(plots_dir / "pad_ag_ni_by_size.png", df_rep)
        if tuning_mode in ("material_accumulated", "all"):
            write_dispersion_by_key(
                plots_dir / "dispersion_material_options",
                df_rep,
                "material_option",
                "Dispersion by Material Option",
            )
            for key, vals in idle_contact_accum.get(basis, {}).items():
                if not vals["idle"] or not vals["contact"]:
                    continue
                out_path = plots_dir / "tuning" / "accumulated" / f"idle_contact_hist_{safe_filename(key)}.png"
                write_idle_contact_hist_arrays(
                    out_path,
                    np.array(vals["idle"], dtype=float),
                    np.array(vals["contact"], dtype=float),
                    f"Idle vs Contact (Accumulated) - {key}",
                )

        mat_root = plots_dir / "materials"
        material_targets = sorted(df_rep["material_option"].dropna().unique())
        for mat in material_targets:
            sub_df = df_rep[df_rep["material_option"].astype(str) == mat]
            if sub_df.empty:
                continue
            mat_dir = mat_root / safe_filename(mat)
            if boxplot_mode in ("materials", "both"):
                write_boxplot(mat_dir / "boxplot_plateau_mean.png", sub_df, use_default_sort=use_default_sort)
            if waveform_mode in ("material_accumulated", "all"):
                write_overlay_by_key(
                    mat_dir / "overlay_material_option",
                    df_qc[df_qc["material_option"] == mat],
                    "material_option",
                    "Material Overlay",
                )
                write_overlay_plots(mat_dir / "overlay_groups", df_qc[df_qc["material_option"] == mat])
            if tuning_mode in ("material_accumulated", "all"):
                write_dispersion_by_key(
                    mat_dir / "dispersion_material_option",
                    sub_df,
                    "material_option",
                    "Dispersion by Material Option",
                )

    if not rep_frames or not qc_frames:
        log_line(log_fp, "[NO_VALID_DATA]", log_cb)
        return output_root

    df_used_all = pd.concat(rep_frames, ignore_index=True)
    df_qc_all = pd.concat(qc_frames, ignore_index=True)
    stats_all = pd.concat(stats_frames, ignore_index=True) if stats_frames else pd.DataFrame()

    df_qc_all.to_csv(output_root / "raw_summary_qc.csv", index=False, encoding="utf-8-sig")
    df_qc_all.reindex(columns=raw_summary_cols).to_csv(output_root / "raw_summary.csv", index=False, encoding="utf-8-sig")
    df_used_all.reindex(columns=summary_cols).to_csv(output_root / "summary.csv", index=False, encoding="utf-8-sig")
    stats_all.to_csv(output_root / "group_stats.csv", index=False, encoding="utf-8-sig")

    if str(contact_basis).strip().lower() == "both" or len(basis_values) > 1:
        for basis in basis_values:
            q = df_qc_all[df_qc_all["contact_basis"] == basis].copy()
            r = df_used_all[df_used_all["contact_basis"] == basis].copy()
            s = stats_all[stats_all["contact_basis"] == basis].copy() if not stats_all.empty else pd.DataFrame()
            q.to_csv(output_root / f"raw_summary_qc_{basis}.csv", index=False, encoding="utf-8-sig")
            q.reindex(columns=raw_summary_cols).to_csv(
                output_root / f"raw_summary_{basis}.csv", index=False, encoding="utf-8-sig"
            )
            r.reindex(columns=summary_cols).to_csv(output_root / f"summary_{basis}.csv", index=False, encoding="utf-8-sig")
            s.to_csv(output_root / f"group_stats_{basis}.csv", index=False, encoding="utf-8-sig")

    _write_contact_basis_comparison(output_root / "comparison_contact_basis.csv", df_qc_all)

    write_analysis_guide(output_root)

    if invalid_names:
        log_line(log_fp, f"[SUMMARY_INVALID] {len(invalid_names)} files", log_cb)
        for n in invalid_names:
            log_line(log_fp, f"  - {n}", log_cb)
    if error_files:
        log_line(log_fp, f"[SUMMARY_ERROR] {len(error_files)} files", log_cb)
        for n in error_files:
            log_line(log_fp, f"  - {n}", log_cb)
    if analyzed_files:
        log_line(log_fp, f"[SUMMARY_ANALYZED] {len(analyzed_files)} files", log_cb)
        for n in analyzed_files:
            log_line(log_fp, f"  - {n}", log_cb)

    log_line(log_fp, f"[DONE] Output: {output_root}", log_cb)
    return output_root


def run_gui():
    if tk is None or ttk is None:
        raise RuntimeError("Tkinter not available in this environment.")

    root = tk.Tk()
    root.title("Touch Sensitivity Data Analysis Tool")
    root.geometry("1000x740")
    root.resizable(False, False)

    input_var = tk.StringVar()
    output_var = tk.StringVar()
    ignore_name_var = tk.BooleanVar(value=False)
    all_data_var = tk.BooleanVar(value=False)
    tuning_idle_hist_var = tk.BooleanVar(value=True)
    tuning_material_disp_var = tk.BooleanVar(value=False)
    tuning_individual_var = tk.BooleanVar(value=True)
    tuning_all_var = tk.BooleanVar(value=False)
    waveform_individual_var = tk.BooleanVar(value=True)
    waveform_material_accum_var = tk.BooleanVar(value=False)
    waveform_all_var = tk.BooleanVar(value=False)
    boxplot_materials_var = tk.BooleanVar(value=True)
    boxplot_overall_var = tk.BooleanVar(value=True)
    descriptive_enabled_var = tk.BooleanVar(value=False)
    descriptive_group_by_var = tk.StringVar(value="material")
    descriptive_scope_var = tk.StringVar(value="selected")
    contact_basis_var = tk.StringVar(value="deviation")
    contact_fallback_var = tk.BooleanVar(value=True)
    contact_fallback_q_var = tk.StringVar(value="0.85")

    detected_material_vars: dict[str, tk.BooleanVar] = {}
    detected_size_vars: dict[str, tk.BooleanVar] = {}
    detected_pad_vars: dict[str, tk.BooleanVar] = {}

    log_q: "queue.Queue[str]" = queue.Queue()
    cancel_event = threading.Event()
    worker = {"thread": None}

    def ui_log(line: str):
        log_q.put(line)

    def set_status(text: str):
        status_var.set(text)

    def pick_input():
        path = filedialog.askdirectory(title="Select input folder")
        if path:
            input_var.set(path)
            load_tokens_from_folder(path)

    def pick_output():
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            output_var.set(path)

    def set_controls_state(running: bool):
        btn_run.config(state=("disabled" if running else "normal"))
        btn_stop.config(state=("normal" if running else "disabled"))
        btn_browse_in.config(state=("disabled" if running else "normal"))
        btn_browse_out.config(state=("disabled" if running else "normal"))

    def poll_log():
        try:
            while True:
                line = log_q.get_nowait()
                log_text.insert("end", line + "\n")
                log_text.see("end")
        except queue.Empty:
            pass
        root.after(100, poll_log)

    def stop_analysis():
        cancel_event.set()
        ui_log("[UI] Cancel requested...")
        set_status("Stopping...")

    def run_analysis_bg():
        try:
            cancel_event.clear()
            if not input_var.get():
                ui_log("[UI] ERROR: Please select input folder.")
                set_status("Error")
                return
            if not output_var.get():
                ui_log("[UI] ERROR: Please select output folder.")
                set_status("Error")
                return
            token_filters: dict[str, set[str]] = {}
            if not all_data_var.get():
                mats = {k for k, v in detected_material_vars.items() if v.get()}
                sizes = {k for k, v in detected_size_vars.items() if v.get()}
                pads = {k for k, v in detected_pad_vars.items() if v.get()}
                if mats:
                    token_filters["material"] = mats
                if sizes:
                    token_filters["size"] = sizes
                if pads:
                    token_filters["pad"] = pads
            try:
                fallback_q = float(contact_fallback_q_var.get())
            except Exception:
                fallback_q = 0.85
            fallback_q = max(0.50, min(0.99, fallback_q))

            out_path = analyze_folder(
                Path(input_var.get()),
                Path(output_var.get()),
                None,
                ignore_name_rule=ignore_name_var.get(),
                group_by=["material", "size", "pad"],
                replicate_agg="median",
                rep_metric_col="plateau_median",
                min_plateau_ms=400.0,
                min_snr=20.0,
                min_valid_reps=2,
                cancel_event=cancel_event,
                log_cb=ui_log,
                token_filters=token_filters,
                all_data_mode=all_data_var.get(),
                tuning_mode=("all" if tuning_all_var.get() else
                             ("idle_contact_hist" if tuning_idle_hist_var.get() and
                              not tuning_material_disp_var.get() and not tuning_individual_var.get()
                              else "material_accumulated" if tuning_material_disp_var.get() and
                              not tuning_idle_hist_var.get() and not tuning_individual_var.get()
                              else "individual" if tuning_individual_var.get() and
                              not tuning_idle_hist_var.get() and not tuning_material_disp_var.get()
                              else "all" if (tuning_idle_hist_var.get() or tuning_material_disp_var.get()
                                             or tuning_individual_var.get()) else "none")),
                waveform_mode=("all" if waveform_all_var.get()
                               else "material_accumulated" if waveform_material_accum_var.get()
                               and not waveform_individual_var.get()
                               else "individual" if waveform_individual_var.get()
                               and not waveform_material_accum_var.get()
                               else "all" if (waveform_individual_var.get() or waveform_material_accum_var.get())
                               else "none"),
                boxplot_mode=("both" if boxplot_materials_var.get() and boxplot_overall_var.get()
                              else "materials" if boxplot_materials_var.get()
                              else "overall" if boxplot_overall_var.get()
                              else "none"),
                descriptive_enabled=descriptive_enabled_var.get(),
                descriptive_group_by=descriptive_group_by_var.get(),
                descriptive_scope=descriptive_scope_var.get(),
                contact_basis=contact_basis_var.get(),
                contact_fallback_enabled=contact_fallback_var.get(),
                contact_fallback_quantile=fallback_q,
            )
            ui_log(f"[UI] DONE: {out_path}")
            set_status("Completed")
        except CancelledError:
            ui_log("[CANCELLED]")
            set_status("Idle")
        except Exception as e:
            ui_log(f"[UI] ERROR: {e}")
            set_status("Error")
        finally:
            root.after(0, lambda: set_controls_state(False))

    def run_analysis():
        if worker["thread"] is not None and worker["thread"].is_alive():
            return
        log_text.delete("1.0", "end")
        ui_log("[UI] Starting analysis...")
        set_status("Running")
        set_controls_state(True)
        t = threading.Thread(target=run_analysis_bg, daemon=True)
        worker["thread"] = t
        t.start()

    def scan_tokens(folder: Path) -> tuple[set[str], set[str], set[str]]:
        mat_set: set[str] = set()
        size_set: set[str] = set()
        pad_set: set[str] = set()
        for p in folder.rglob("*.csv"):
            if "output_" in p.parts:
                continue
            if p.name.startswith(SKIP_PREFIXES):
                continue
            tokens = p.stem.split("_")
            if len(tokens) < 4:
                continue
            mat_set.add(tokens[1])
            size_set.add(tokens[2])
            pad_set.add(tokens[3])
        return mat_set, size_set, pad_set

    def load_tokens_from_folder(path: str):
        try:
            mats, sizes, pads = scan_tokens(Path(path))
        except Exception as e:
            ui_log(f"[UI] ERROR: failed to scan materials: {e}")
            return
        for w in tokens_list_frame.winfo_children():
            w.destroy()
        detected_material_vars.clear()
        detected_size_vars.clear()
        detected_pad_vars.clear()
        if not mats and not sizes and not pads:
            ttk.Label(tokens_list_frame, text="(No tokens detected)").grid(row=0, column=0, sticky="w")
            return
        row = 0
        mat_frame = ttk.LabelFrame(tokens_list_frame, text="Material")
        mat_frame.grid(row=row, column=0, sticky="w", padx=6, pady=4)
        row += 1
        for i, t in enumerate(sorted(mats)):
            var = tk.BooleanVar(value=False)
            detected_material_vars[t] = var
            ttk.Checkbutton(mat_frame, text=t, variable=var).grid(
                row=i // 8, column=i % 8, sticky="w", padx=6, pady=2
            )
        size_frame = ttk.LabelFrame(tokens_list_frame, text="Size")
        size_frame.grid(row=row, column=0, sticky="w", padx=6, pady=4)
        row += 1
        for i, t in enumerate(sorted(sizes)):
            var = tk.BooleanVar(value=False)
            detected_size_vars[t] = var
            ttk.Checkbutton(size_frame, text=t, variable=var).grid(
                row=i // 8, column=i % 8, sticky="w", padx=6, pady=2
            )
        pad_frame = ttk.LabelFrame(tokens_list_frame, text="Pad")
        pad_frame.grid(row=row, column=0, sticky="w", padx=6, pady=4)
        for i, t in enumerate(sorted(pads)):
            var = tk.BooleanVar(value=False)
            detected_pad_vars[t] = var
            ttk.Checkbutton(pad_frame, text=t, variable=var).grid(
                row=i // 8, column=i % 8, sticky="w", padx=6, pady=2
            )

    root.columnconfigure(0, weight=1)
    root.rowconfigure(2, weight=1)

    top_frame = ttk.Frame(root, padding=(8, 6))
    top_frame.grid(row=0, column=0, sticky="ew")
    top_frame.columnconfigure(1, weight=1)

    ttk.Label(top_frame, text="Input Folder").grid(row=0, column=0, sticky="w", padx=8, pady=6)
    entry_in = ttk.Entry(top_frame, textvariable=input_var)
    entry_in.grid(row=0, column=1, sticky="ew", padx=8, pady=6)
    btn_browse_in = ttk.Button(top_frame, text="Browse...", command=pick_input)
    btn_browse_in.grid(row=0, column=2, sticky="w", padx=8, pady=6)

    ttk.Label(top_frame, text="Output Folder").grid(row=1, column=0, sticky="w", padx=8, pady=6)
    entry_out = ttk.Entry(top_frame, textvariable=output_var)
    entry_out.grid(row=1, column=1, sticky="ew", padx=8, pady=6)
    btn_browse_out = ttk.Button(top_frame, text="Browse...", command=pick_output)
    btn_browse_out.grid(row=1, column=2, sticky="w", padx=8, pady=6)

    ttk.Checkbutton(top_frame, text="Ignore filename rule", variable=ignore_name_var).grid(
        row=2, column=2, sticky="w", padx=8, pady=6
    )

    ttk.Label(top_frame, text="Filter (Material/Size/Pad)").grid(row=3, column=0, sticky="w", padx=8, pady=6)
    ttk.Checkbutton(top_frame, text="All data (no filter)", variable=all_data_var).grid(
        row=3, column=2, sticky="w", padx=8, pady=6
    )

    tokens_list_frame = ttk.Frame(top_frame)
    tokens_list_frame.grid(row=4, column=1, sticky="w", padx=8, pady=(0, 6))

    options_frame = ttk.Frame(top_frame)
    options_frame.grid(row=5, column=1, sticky="w", padx=8, pady=(6, 6))

    ttk.Label(options_frame, text="Tuning").pack(side="left")
    ttk.Checkbutton(options_frame, text="idle_contact_hist", variable=tuning_idle_hist_var).pack(side="left", padx=6)
    ttk.Checkbutton(options_frame, text="material_accumulated", variable=tuning_material_disp_var).pack(side="left", padx=6)
    ttk.Checkbutton(options_frame, text="individual", variable=tuning_individual_var).pack(side="left", padx=6)
    ttk.Checkbutton(options_frame, text="all", variable=tuning_all_var).pack(side="left", padx=(6, 12))

    ttk.Label(options_frame, text="Waveform").pack(side="left")
    ttk.Checkbutton(options_frame, text="individual", variable=waveform_individual_var).pack(side="left", padx=6)
    ttk.Checkbutton(options_frame, text="material_accumulated", variable=waveform_material_accum_var).pack(side="left", padx=6)
    ttk.Checkbutton(options_frame, text="all", variable=waveform_all_var).pack(side="left", padx=(6, 12))

    ttk.Label(options_frame, text="BoxPlot").pack(side="left")
    ttk.Checkbutton(options_frame, text="materials", variable=boxplot_materials_var).pack(side="left", padx=6)
    ttk.Checkbutton(options_frame, text="overall", variable=boxplot_overall_var).pack(side="left", padx=6)

    options_frame2 = ttk.Frame(top_frame)
    options_frame2.grid(row=6, column=1, sticky="w", padx=8, pady=(0, 6))

    ttk.Label(options_frame2, text="Descriptive").pack(side="left")
    ttk.Checkbutton(options_frame2, text="enable", variable=descriptive_enabled_var).pack(side="left", padx=6)
    ttk.Label(options_frame2, text="group").pack(side="left")
    desc_group_combo = ttk.Combobox(
        options_frame2,
        textvariable=descriptive_group_by_var,
        values=("material", "size", "pad"),
        width=8,
        state="readonly",
    )
    desc_group_combo.pack(side="left", padx=4)
    ttk.Label(options_frame2, text="scope").pack(side="left")
    desc_scope_combo = ttk.Combobox(
        options_frame2,
        textvariable=descriptive_scope_var,
        values=("selected", "overall"),
        width=8,
        state="readonly",
    )
    desc_scope_combo.pack(side="left", padx=4)

    ttk.Label(options_frame2, text="Contact").pack(side="left", padx=(12, 0))
    contact_basis_combo = ttk.Combobox(
        options_frame2,
        textvariable=contact_basis_var,
        values=("deviation", "reading", "both"),
        width=10,
        state="readonly",
    )
    contact_basis_combo.pack(side="left", padx=4)
    ttk.Checkbutton(options_frame2, text="fallback", variable=contact_fallback_var).pack(side="left", padx=(8, 2))
    ttk.Label(options_frame2, text="q").pack(side="left")
    fallback_q_combo = ttk.Combobox(
        options_frame2,
        textvariable=contact_fallback_q_var,
        values=("0.80", "0.85", "0.90", "0.95"),
        width=5,
        state="readonly",
    )
    fallback_q_combo.pack(side="left", padx=4)

    mid_frame = ttk.Frame(root, padding=(8, 6))
    mid_frame.grid(row=1, column=0, sticky="ew")
    mid_frame.columnconfigure(3, weight=1)

    btn_run = ttk.Button(mid_frame, text="Run", command=run_analysis)
    btn_run.grid(row=0, column=0, padx=8, pady=6, sticky="w")

    btn_stop = ttk.Button(mid_frame, text="Stop", command=stop_analysis, state="disabled")
    btn_stop.grid(row=0, column=1, padx=8, pady=6, sticky="w")

    btn_exit = ttk.Button(mid_frame, text="Exit", command=root.destroy)
    btn_exit.grid(row=0, column=2, padx=8, pady=6, sticky="w")

    status_var = tk.StringVar(value="Idle")
    status_label = ttk.Label(mid_frame, textvariable=status_var, anchor="e")
    status_label.grid(row=0, column=3, padx=8, pady=6, sticky="e")

    bottom_frame = ttk.Frame(root, padding=(8, 6))
    bottom_frame.grid(row=2, column=0, sticky="nsew")
    bottom_frame.columnconfigure(0, weight=1)
    bottom_frame.rowconfigure(1, weight=1)

    ttk.Label(bottom_frame, text="Terminal / Progress Log").grid(row=0, column=0, sticky="w", padx=8, pady=6)

    log_container = ttk.Frame(bottom_frame)
    log_container.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)
    log_container.columnconfigure(0, weight=1)
    log_container.rowconfigure(0, weight=1)

    yscroll = ttk.Scrollbar(log_container, orient="vertical")
    yscroll.grid(row=0, column=1, sticky="ns")

    log_text = tk.Text(log_container, wrap="word", yscrollcommand=yscroll.set)
    log_text.grid(row=0, column=0, sticky="nsew")
    yscroll.config(command=log_text.yview)

    set_controls_state(False)
    poll_log()
    root.mainloop()


def main():
    run_gui()


if __name__ == "__main__":
    main()
