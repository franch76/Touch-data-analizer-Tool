from __future__ import annotations

import math

import numpy as np
import pandas as pd


def build_descriptive_stats(
    df: pd.DataFrame,
    group_col: str,
    metric_cols: list[str] | None = None,
) -> pd.DataFrame:
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    default_metrics = [
        "plateau_mean",
        "plateau_median",
        "plateau_trimmed_mean",
        "contact_mean",
        "contact_p95",
        "noise_sigma_idle",
        "snr_plateau",
        "contact_duration_ms",
        "plateau_duration_ms",
    ]
    metrics = metric_cols or default_metrics

    rows = []
    grouped = df.groupby(group_col, dropna=False)
    for group_value, g in grouped:
        group_label = str(group_value)
        for metric in metrics:
            if metric not in g.columns:
                continue
            s = pd.to_numeric(g[metric], errors="coerce").dropna()
            if s.empty:
                continue
            rows.append(
                {
                    "group_by": group_col,
                    "group_value": group_label,
                    "metric": metric,
                    "count": int(s.size),
                    "mean": float(s.mean()),
                    "std": float(s.std(ddof=1)) if s.size >= 2 else np.nan,
                    "min": float(s.min()),
                    "q25": float(s.quantile(0.25)),
                    "median": float(s.median()),
                    "q75": float(s.quantile(0.75)),
                    "max": float(s.max()),
                }
            )
    return pd.DataFrame(rows)


def aggregate_replicates(
    df_raw: pd.DataFrame,
    agg_metric: str = "median",
    metric_col: str = "plateau_mean",
    min_plateau_ms: float = 400.0,
    min_snr: float = 20.0,
    min_valid_reps: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df_raw.empty:
        return df_raw.copy(), df_raw.copy()

    df = df_raw.copy()

    reasons = []
    valid_flags = []
    for _, r in df.iterrows():
        rs = []
        pdur = r.get("plateau_duration_ms", np.nan)
        snr = r.get("snr_plateau", np.nan)
        if not np.isfinite(pdur) or pdur < float(min_plateau_ms):
            rs.append(f"plateau_duration<{min_plateau_ms}ms")
        if not np.isfinite(snr) or snr < float(min_snr):
            rs.append(f"snr<{min_snr}")
        ok = (len(rs) == 0) and np.isfinite(r.get(metric_col, np.nan))
        valid_flags.append(bool(ok))
        reasons.append(";".join(rs) if rs else "")
    df["qc_valid"] = valid_flags
    df["qc_reason"] = reasons

    def rep_stat(x: pd.Series) -> float:
        x = pd.to_numeric(x, errors="coerce").dropna()
        if x.empty:
            return np.nan
        if agg_metric == "mean":
            return float(np.mean(x))
        if agg_metric == "trimmed":
            xs = np.sort(x.to_numpy(dtype=float))
            if xs.size >= 10:
                k = int(max(1, round(xs.size * 0.10)))
                core = xs[k:-k] if (xs.size - 2 * k) > 0 else xs
                return float(np.mean(core)) if core.size else float(np.mean(xs))
            return float(np.mean(xs))
        return float(np.median(x))

    keep_cols = [
        "serial", "material", "size", "pad", "material_option", "group_key", "sample_id",
        "noise_sigma_idle", "idle_p99", "contact_mean", "contact_p95",
        "plateau_mean", "plateau_median", "plateau_trimmed_mean",
        "contact_duration_ms", "plateau_duration_ms", "snr_plateau", "threshold_mean",
        "source_file", "rep_id",
    ]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = np.nan

    rows = []
    for sid, g in df.groupby("sample_id", dropna=False):
        g_ok = g[g["qc_valid"]].copy()
        n_all = int(len(g))
        n_ok = int(len(g_ok))

        qc_failed = False
        if n_ok >= min_valid_reps:
            src = g_ok
        elif n_ok > 0:
            src = g_ok
            qc_failed = True
        else:
            src = g
            qc_failed = True

        rep_val = rep_stat(src[metric_col])

        base = g.iloc[0].to_dict()
        out = {k: base.get(k, np.nan) for k in keep_cols}
        out.update(
            {
                "n_reps": n_all,
                "n_valid_reps": n_ok,
                "qc_failed": qc_failed,
                "rep_agg": agg_metric,
                "rep_metric_col": metric_col,
                "plateau_rep": rep_val,
                "rep_source_files": ",".join([str(x) for x in g["source_file"].dropna().astype(str).tolist()]),
            }
        )
        rows.append(out)

    df_rep = pd.DataFrame(rows)
    df_rep["plateau_mean"] = df_rep["plateau_rep"]

    return df_rep, df


def compute_group_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in sorted(df["group_key"].dropna().unique()):
        vals = df.loc[df["group_key"] == group, "plateau_mean"].dropna().values
        n = len(vals)
        if n == 0:
            continue
        mean = float(np.mean(vals))
        if n >= 2:
            sd = float(np.std(vals, ddof=1))
            ci = 1.96 * (sd / math.sqrt(n))
        else:
            sd = float("nan")
            ci = float("nan")
        rows.append(
            {
                "group_key": group,
                "n": n,
                "mean": mean,
                "std": sd,
                "ci95": ci,
                "ci95_low": mean - ci if np.isfinite(ci) else np.nan,
                "ci95_high": mean + ci if np.isfinite(ci) else np.nan,
            }
        )
    return pd.DataFrame(rows)
