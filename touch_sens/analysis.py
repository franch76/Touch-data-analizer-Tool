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


def _mask_from_threshold(signal: np.ndarray, valid: np.ndarray, level: float) -> np.ndarray:
    contact_mask0 = (signal >= float(level)) & valid
    runs = CORE.find_true_runs(contact_mask0.astype(bool))
    contact_mask = np.zeros_like(contact_mask0, dtype=bool)
    for s, e in runs:
        if (e - s + 1) >= MIN_RUN:
            contact_mask[s:e + 1] = True
    return contact_mask


def build_contact_mask(
    signal: np.ndarray,
    valid: np.ndarray,
    enable_fallback: bool = False,
    fallback_quantile: float = 0.85,
    fallback_window: int = 61,
) -> tuple[np.ndarray, float, str]:
    finite = np.isfinite(signal)
    work_valid = valid & finite
    if work_valid.sum() < 10:
        return np.zeros_like(valid, dtype=bool), float("nan"), "insufficient_valid"

    sig = signal[work_valid]
    abs_sig = np.abs(sig)
    idle_cut = np.quantile(abs_sig, IDLE_Q)
    idle_samples = sig[np.abs(sig) <= idle_cut]
    sigma_idle = float(np.std(idle_samples)) if len(idle_samples) >= 20 else float(np.std(sig))
    contact_level = max(ABS_MIN, K_SIGMA * sigma_idle)
    contact_mask = _mask_from_threshold(signal, work_valid, contact_level)
    if (not enable_fallback) or contact_mask.sum() > 0:
        return contact_mask, float(contact_level), "sigma"

    p99 = float(np.percentile(sig, 99))
    if np.isfinite(contact_level) and np.isfinite(p99) and contact_level > p99:
        s = pd.Series(signal, dtype="float64")
        w = int(max(7, fallback_window))
        if w % 2 == 0:
            w += 1
        trend = s.rolling(window=w, center=True, min_periods=max(3, w // 5)).median().to_numpy(dtype=float)
        trend_fill = float(np.nanmedian(sig)) if np.isfinite(np.nanmedian(sig)) else 0.0
        trend = np.where(np.isfinite(trend), trend, trend_fill)
        drift = signal - trend
        drift_valid = work_valid & np.isfinite(drift)
        if drift_valid.sum() >= 10:
            drift_sig = drift[drift_valid]
            drift_abs = np.abs(drift_sig)
            drift_idle_cut = np.quantile(drift_abs, IDLE_Q)
            drift_idle_samples = drift_sig[np.abs(drift_sig) <= drift_idle_cut]
            drift_sigma = (
                float(np.std(drift_idle_samples))
                if len(drift_idle_samples) >= 20
                else float(np.std(drift_sig))
            )
            drift_level = max(ABS_MIN, K_SIGMA * drift_sigma)
            drift_mask = _mask_from_threshold(drift, drift_valid, drift_level)
            if drift_mask.sum() > 0:
                return drift_mask, float(drift_level), "drift_sigma"

    q = float(np.clip(fallback_quantile, 0.50, 0.99))
    q_level = float(np.percentile(sig, q * 100.0))
    q_mask = _mask_from_threshold(signal, work_valid, q_level)
    if q_mask.sum() > 0:
        return q_mask, q_level, f"quantile_{q:.2f}"

    return contact_mask, float(contact_level), "sigma_no_contact"


def analyze_series(
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    time_ok: bool,
    contact_mask_override: np.ndarray | None = None,
    contact_level_override: float | None = None,
    contact_mode_override: str | None = None,
    contact_fallback_enabled: bool = False,
    contact_fallback_quantile: float = 0.85,
) -> dict:
    if valid.sum() < 10:
        raise ValueError(f"Too few valid samples: {valid.sum()}")

    y_all = y[valid]

    abs_y = np.abs(y_all)
    idle_cut = np.quantile(abs_y, IDLE_Q)
    idle_mask = (np.abs(y) <= idle_cut) & valid
    idle_samples = y[idle_mask]
    sigma_idle = float(np.std(idle_samples)) if len(idle_samples) >= 20 else float(np.std(y_all))
    idle_p99 = float(np.percentile(np.abs(idle_samples), 99)) if len(idle_samples) > 0 else float("nan")

    if contact_mask_override is None:
        contact_mask, contact_level, contact_mode = build_contact_mask(
            y,
            valid,
            enable_fallback=contact_fallback_enabled,
            fallback_quantile=contact_fallback_quantile,
        )
    else:
        contact_mask = np.asarray(contact_mask_override, dtype=bool) & valid
        base_contact_level = max(ABS_MIN, K_SIGMA * sigma_idle)
        contact_level = (
            float(contact_level_override)
            if contact_level_override is not None and np.isfinite(contact_level_override)
            else float(base_contact_level)
        )
        contact_mode = str(contact_mode_override or "override")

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
        "contact_mode": contact_mode,
    }

