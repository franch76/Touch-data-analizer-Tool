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
    # Place labels inside the axes using collision-aware row packing in display space.
    # This avoids clipping (outside axis) and keeps labels readable for dynamic data.
    _ = y_pad  # kept for compatibility with existing call sites
    valid_items = []
    for x, vals, label in zip(xs, data, labels):
        if len(vals) == 0 or not str(label).strip():
            continue
        valid_items.append((float(x), str(label)))
    if not valid_items:
        return

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bbox = ax.get_window_extent(renderer=renderer)
    left_px = axes_bbox.x0 + 4.0
    right_px = axes_bbox.x1 - 4.0
    top_px = axes_bbox.y1 - 6.0
    bottom_px = axes_bbox.y0 + 26.0  # keep clear of bottom note text

    def measure_with_font(fontsize: float):
        items = []
        for x, label in sorted(valid_items, key=lambda t: t[0]):
            tmp = ax.text(
                x,
                0.0,
                label,
                ha="center",
                va="bottom",
                fontsize=fontsize,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
                clip_on=True,
                visible=False,
            )
            bb = tmp.get_window_extent(renderer=renderer)
            tmp.remove()
            x_px, _ = ax.transData.transform((x, 0.0))
            items.append(
                {
                    "x_data": x,
                    "x_px": float(x_px),
                    "label": label,
                    "w": float(bb.width),
                    "h": float(bb.height),
                }
            )
        return items

    def pack_rows(items, row_gap_px: float):
        rows_right = []
        row_members = []
        for it in items:
            l = max(left_px, it["x_px"] - it["w"] * 0.5)
            r = min(right_px, it["x_px"] + it["w"] * 0.5)
            row_idx = None
            for i, rr in enumerate(rows_right):
                if l >= rr + 4.0:
                    row_idx = i
                    break
            if row_idx is None:
                row_idx = len(rows_right)
                rows_right.append(r)
                row_members.append([])
            else:
                rows_right[row_idx] = r
            row_members[row_idx].append((it, l, r))
        max_h = max((it["h"] for it in items), default=10.0)
        required_h = len(row_members) * max_h + max(0, len(row_members) - 1) * row_gap_px
        available_h = max(0.0, top_px - bottom_px)
        return row_members, max_h, (required_h <= available_h)

    fontsize = 7.2
    packed = None
    row_gap_px = 2.0
    while fontsize >= 5.2:
        items = measure_with_font(fontsize)
        row_members, row_h, fits = pack_rows(items, row_gap_px)
        if fits:
            packed = (items, row_members, row_h, fontsize)
            break
        fontsize -= 0.3

    if packed is None:
        # Fallback: minimal font and one label per row (still inside axes)
        fontsize = 5.2
        items = measure_with_font(fontsize)
        row_h = max((it["h"] for it in items), default=10.0)
        row_members = [[(it, max(left_px, it["x_px"] - it["w"] * 0.5), min(right_px, it["x_px"] + it["w"] * 0.5))] for it in items]
    else:
        _, row_members, row_h, fontsize = packed

    inv = ax.transData.inverted()
    for row_idx, members in enumerate(row_members):
        y_px = top_px - (row_idx + 1) * row_h - row_idx * row_gap_px
        y_px = max(bottom_px, y_px)
        for it, _, _ in members:
            x_px = min(max(it["x_px"], left_px + it["w"] * 0.5), right_px - it["w"] * 0.5)
            x_data, y_data = inv.transform((x_px, y_px))
            ax.text(
                x_data,
                y_data,
                it["label"],
                ha="center",
                va="bottom",
                fontsize=fontsize,
                rotation=0,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
                clip_on=True,
            )


def apply_xlim_padding(ax, n_groups: int):
    ax.set_xlim(0.1, max(1.0, n_groups) + 0.9)
    ax.margins(x=0.06)


def apply_boxplot_margins():
    return
