from __future__ import annotations

import numpy as np


def annotate_points(ax, xs, ys, labels, y_pad: float):
    used = []
    y_min, y_max = ax.get_ylim()
    for i, (x, y, label) in enumerate(zip(xs, ys, labels)):
        if not np.isfinite(y):
            continue
        if i % 2 == 0:
            y_text = min(y + y_pad, y_max - y_pad * 0.2)
            va = "bottom"
        else:
            y_text = max(y - y_pad, y_min + y_pad * 0.2)
            va = "top"
        for _ in range(12):
            if all(abs(y_text - uy) > y_pad * 0.7 for uy in used):
                break
            y_text = min(y_text + y_pad * 0.6, y_max - y_pad * 0.2)
        used.append(y_text)
        x_jitter = (-0.18 if i % 2 == 0 else 0.18)
        ax.text(
            x + x_jitter,
            y_text,
            label,
            ha="center",
            va=va,
            fontsize=7,
            rotation=0,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
            clip_on=True,
        )


def annotate_boxplot(ax, xs, data, labels, y_pad: float):
    y_min, y_max = ax.get_ylim()
    used = []

    for i, (x, vals, label) in enumerate(zip(xs, data, labels)):
        if len(vals) == 0:
            continue
        d_min = float(np.min(vals))
        d_max = float(np.max(vals))

        if i % 2 == 0:
            y_text = min(d_max + y_pad, y_max - y_pad * 0.2)
            va = "bottom"
        else:
            y_text = max(d_min - y_pad, y_min + y_pad * 0.2)
            va = "top"

        for _ in range(12):
            if all(abs(y_text - uy) > y_pad * 0.8 for uy in used):
                break
            y_text = min(y_text + y_pad * 0.7, y_max - y_pad * 0.2)
        used.append(y_text)

        x_jitter = (-0.15 if i % 2 == 0 else 0.15)
        ax.text(
            x + x_jitter,
            y_text,
            label,
            ha="center",
            va=va,
            fontsize=6,
            rotation=0,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            clip_on=True,
        )


def apply_xlim_padding(ax, n_groups: int):
    ax.set_xlim(0.1, max(1.0, n_groups) + 0.9)
    ax.margins(x=0.06)


def apply_boxplot_margins():
    return

