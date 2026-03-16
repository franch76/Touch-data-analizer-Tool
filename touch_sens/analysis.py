from __future__ import annotations

import numpy as np
import pandas as pd

from .core import ABS_MIN, CORE, IDLE_Q, K_SIGMA, MIN_RUN, PLATEAU_Q, TIME_COL, Y_COL


def parse_time_series(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if TIME_COL not in df.columns:
        raise KeyError(f"'{TIME_COL}' column missing.")
    if Y_COL not in df.columns:
        raise KeyError(f"'{Y_COL}' column missing.")

    t_sec = df[TIME_COL].apply(CORE.parse_time_to_seconds)
    t0 = t_sec.dropna().iloc[0]
    t_ms = ((t_sec - t0) * 1000).round().astype("Int64")
    x = t_ms.astype("float").to_numpy()
    y = pd.to_numeric(df[Y_COL], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y)
    return x, y, valid


def safe_parse_time(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    try:
        x, y, valid = parse_time_series(df)
        return x, y, valid, True
    except Exception:
        if Y_COL not in df.columns:
            raise KeyError(f"'{Y_COL}' column missing.")
        y = pd.to_numeric(df[Y_COL], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(y)
        x = np.arange(len(y), dtype=float)
        return x, y, valid, False


def analyze_series(x: np.ndarray, y: np.ndarray, valid: np.ndarray, time_ok: bool) -> dict:
    if valid.sum() < 10:
        raise ValueError(f"Too few valid samples: {valid.sum()}")

    y_all = y[valid]

    abs_y = np.abs(y_all)
    idle_cut = np.quantile(abs_y, IDLE_Q)
    idle_mask = (np.abs(y) <= idle_cut) & valid
    idle_samples = y[idle_mask]
    sigma_idle = float(np.std(idle_samples)) if len(idle_samples) >= 20 else float(np.std(y_all))
    idle_p99 = float(np.percentile(np.abs(idle_samples), 99)) if len(idle_samples) > 0 else float("nan")

    contact_level = max(ABS_MIN, K_SIGMA * sigma_idle)
    contact_mask0 = (y >= contact_level) & valid

    runs = CORE.find_true_runs(contact_mask0.astype(bool))
    contact_mask = np.zeros_like(contact_mask0, dtype=bool)
    for s, e in runs:
        if (e - s + 1) >= MIN_RUN:
            contact_mask[s:e + 1] = True

    contact_samples = y[contact_mask]

    sample_dt_ms = CORE.estimate_sample_dt_ms(x, valid) if time_ok else np.nan
    valid_count = int(valid.sum())
    contact_count = int(contact_mask.sum())
    contact_duration_ms = float(contact_count * sample_dt_ms) if np.isfinite(sample_dt_ms) else np.nan

    if contact_samples.size > 0:
        contact_mean = float(np.mean(contact_samples))
        contact_p95 = float(np.percentile(contact_samples, 95))
    else:
        contact_mean = np.nan
        contact_p95 = np.nan

    if contact_samples.size > 0:
        plateau_level = float(np.percentile(contact_samples, PLATEAU_Q * 100))
        plateau_mask = contact_mask & (y >= plateau_level)
        plateau_samples = y[plateau_mask]
        plateau_mean = float(np.mean(plateau_samples)) if plateau_samples.size > 0 else np.nan
        plateau_median = float(np.median(plateau_samples)) if plateau_samples.size > 0 else np.nan
        if plateau_samples.size >= 10:
            ps = np.sort(plateau_samples)
            k = int(max(1, round(ps.size * 0.10)))
            core = ps[k:-k] if (ps.size - 2 * k) > 0 else ps
            plateau_trimmed_mean = float(np.mean(core)) if core.size > 0 else np.nan
        else:
            plateau_trimmed_mean = float(np.mean(plateau_samples)) if plateau_samples.size > 0 else np.nan

        plateau_count = int(plateau_mask.sum())
        plateau_duration_ms = float(plateau_count * sample_dt_ms) if np.isfinite(sample_dt_ms) else np.nan
    else:
        plateau_mask = np.zeros_like(contact_mask, dtype=bool)
        plateau_mean = np.nan
        plateau_median = np.nan
        plateau_trimmed_mean = np.nan
        plateau_duration_ms = np.nan

    return {
        "noise_sigma_idle": sigma_idle,
        "idle_p99": idle_p99,
        "contact_mean": contact_mean,
        "contact_p95": contact_p95,
        "plateau_mean": plateau_mean,
        "plateau_median": plateau_median,
        "plateau_trimmed_mean": plateau_trimmed_mean,
        "contact_duration_ms": contact_duration_ms,
        "plateau_duration_ms": plateau_duration_ms,
        "plateau_mask": plateau_mask,
        "idle_samples": idle_samples,
        "sample_dt_ms": sample_dt_ms,
        "idle_mask": idle_mask,
        "contact_mask": contact_mask,
        "contact_level": float(contact_level),
    }

