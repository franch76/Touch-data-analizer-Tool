# run.py
# 목적:
# 1) Time -> 상대시간 Time_ms(ms) 생성 후 out_csv에 저장
# 2) idle(0부근 노이즈) vs contact(접촉 반응) 자동 분리
# 3) contact_mean + contact_p95 + plateau_mean(+plateau 음영) 그래프 생성 (Y축 -100~1000 고정)
# 4) summary.csv + spec_text.txt(사양 문장 템플릿) 생성

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 설정 (필요 시 수정)
# =========================
INPUT_DIR = Path("logs")
OUT_CSV_DIR = Path("out_csv")
OUT_PLOT_DIR = Path("out_plot")

TIME_COL = "Time"

# ✅ 비교 대상 컬럼 선택: "Reading_Button0" 또는 "Deviation_Button0"
Y_COL = "Deviation_Button0"

# contact(접촉) 검출 파라미터
IDLE_Q = 0.30       # |y| 하위 30%를 idle 후보로 사용해 노이즈(σ) 추정
K_SIGMA = 6.0       # contact 기준 = K * σ_idle
ABS_MIN = 30.0      # contact 기준 최저 하한(노이즈 과소추정 방지)
MIN_RUN = 8         # contact 연속 유지 최소 포인트(스파이크 제거)

# plateau(유지구간) 정의: contact 내부에서 상위 구간만 평균(시간 영향 최소화)
PLATEAU_Q = 0.80    # contact 샘플의 80 분위수 이상을 plateau로 정의 (상위 20%)

# Y축 고정 범위
YMIN, YMAX = -100, 1000


# =========================
# 유틸: Time 파싱
# =========================
def parse_time_to_seconds(x) -> float:
    if pd.isna(x):
        return float("nan")
    s = str(x).strip()
    parts = s.split(":")
    if len(parts) == 2:
        mm = int(parts[0])
        sec = float(parts[1])
        return mm * 60 + sec
    if len(parts) == 3:
        hh = int(parts[0])
        mm = int(parts[1])
        sec = float(parts[2])
        return hh * 3600 + mm * 60 + sec
    if re.match(r"^\d+(\.\d+)?$", s):  # seconds only
        return float(s)
    raise ValueError(f"지원하지 않는 Time 형식: {s}")


def ensure_dirs():
    OUT_CSV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PLOT_DIR.mkdir(parents=True, exist_ok=True)


def find_true_runs(mask: np.ndarray):
    """mask(True/False)의 True 연속구간을 (start, end) 리스트로 반환. end 포함."""
    runs = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            s = i
            while i < n and mask[i]:
                i += 1
            e = i - 1
            runs.append((s, e))
        else:
            i += 1
    return runs


def estimate_sample_dt_ms(x_ms: np.ndarray, valid_mask: np.ndarray) -> float:
    x_valid = x_ms[valid_mask]
    dx = np.diff(x_valid)
    dx = dx[np.isfinite(dx) & (dx > 0)]
    if dx.size == 0:
        return float("nan")
    return float(np.median(dx))


def process_one_csv(csv_path: Path):
    df = pd.read_csv(csv_path)

    if TIME_COL not in df.columns:
        raise KeyError(f"[{csv_path.name}] '{TIME_COL}' 컬럼이 없습니다. 현재 컬럼: {list(df.columns)}")
    if Y_COL not in df.columns:
        raise KeyError(f"[{csv_path.name}] '{Y_COL}' 컬럼이 없습니다. 현재 컬럼: {list(df.columns)}")

    # ---- Time -> 상대 ms
    t_sec = df[TIME_COL].apply(parse_time_to_seconds)
    t0 = t_sec.dropna().iloc[0]
    df["Time_ms"] = ((t_sec - t0) * 1000).round().astype("Int64")

    x = df["Time_ms"].astype("float").to_numpy()
    y = pd.to_numeric(df[Y_COL], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y)

    if valid.sum() < 10:
        raise ValueError(f"[{csv_path.name}] 유효 데이터가 너무 적습니다(valid={valid.sum()}).")

    y_all = y[valid]

    # =========================
    # (1) idle 노이즈 σ_idle 추정
    # =========================
    abs_y = np.abs(y_all)
    idle_cut = np.quantile(abs_y, IDLE_Q)
    idle_samples = y_all[np.abs(y_all) <= idle_cut]
    sigma_idle = float(np.std(idle_samples)) if len(idle_samples) >= 20 else float(np.std(y_all))

    # =========================
    # (2) contact 기준(level) 산출 & 마스킹
    # =========================
    contact_level = max(ABS_MIN, K_SIGMA * sigma_idle)

    # "위로 올라간 값이 접촉" 전제: y >= contact_level
    contact_mask0 = (y >= contact_level) & valid

    # =========================
    # (3) 연속 구간 필터: MIN_RUN 이상만 contact 인정
    # =========================
    runs = find_true_runs(contact_mask0.astype(bool))
    contact_mask = np.zeros_like(contact_mask0, dtype=bool)
    for s, e in runs:
        if (e - s + 1) >= MIN_RUN:
            contact_mask[s:e+1] = True

    contact_samples = y[contact_mask]

    # 샘플 간격 추정(ms)
    sample_dt_ms = estimate_sample_dt_ms(x, valid)

    valid_count = int(valid.sum())
    contact_count = int(contact_mask.sum())
    contact_fraction = (contact_count / valid_count) if valid_count > 0 else np.nan
    contact_duration_ms = float(contact_count * sample_dt_ms) if np.isfinite(sample_dt_ms) else np.nan

    # =========================
    # (4) contact 통계
    # =========================
    if contact_samples.size > 0:
        contact_mean = float(np.mean(contact_samples))
        contact_p95 = float(np.percentile(contact_samples, 95))
        contact_max = float(np.max(contact_samples))
    else:
        contact_mean = np.nan
        contact_p95 = np.nan
        contact_max = np.nan

    # =========================
    # (5) plateau_mean 계산 (시간 영향 최소화)
    # plateau = contact 내부 상위 구간(>= 80 분위수)
    # =========================
    if contact_samples.size > 0:
        plateau_level = float(np.percentile(contact_samples, PLATEAU_Q * 100))
        plateau_mask = contact_mask & (y >= plateau_level)
        plateau_samples = y[plateau_mask]
        plateau_mean = float(np.mean(plateau_samples)) if plateau_samples.size > 0 else np.nan

        plateau_count = int(plateau_mask.sum())
        plateau_duration_ms = float(plateau_count * sample_dt_ms) if np.isfinite(sample_dt_ms) else np.nan
    else:
        plateau_level = np.nan
        plateau_mask = np.zeros_like(contact_mask, dtype=bool)
        plateau_mean = np.nan
        plateau_duration_ms = np.nan

    # =========================
    # (6) 결과 CSV 저장 (Time_ms 포함)
    # =========================
    out_csv = OUT_CSV_DIR / f"{csv_path.stem}_ms.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # =========================
    # (7) 그래프 저장: plateau 음영 + 평균선들 + 기준선
    # =========================
    plt.figure(figsize=(12, 4))
    plt.plot(x, y, label=Y_COL, alpha=0.8)

    # plateau 구간 음영 표시 (연속 구간별로 fill_between)
    # plateau_mask가 True인 구간을 찾아서 그 부분만 음영
    plateau_runs = find_true_runs(plateau_mask.astype(bool))
    for (s, e) in plateau_runs:
        # x 범위 fill (ymin~ymax)로 음영
        xs = x[s:e+1]
        if xs.size > 0:
            plt.fill_between(xs, YMIN, YMAX, alpha=0.10, label="_plateau_shade")

    # 기준선들
    plt.axhline(contact_level, linestyle=":", linewidth=1.2,
                label=f"Contact level = {contact_level:.1f}")
    if np.isfinite(contact_mean):
        plt.axhline(contact_mean, linestyle="--", linewidth=2.0,
                    label=f"Contact mean = {contact_mean:.1f}")
    if np.isfinite(contact_p95):
        plt.axhline(contact_p95, linestyle="--", linewidth=1.2,
                    label=f"Contact p95 = {contact_p95:.1f}")
    if np.isfinite(plateau_mean):
        plt.axhline(plateau_mean, linestyle="-.", linewidth=2.0,
                    label=f"Plateau mean = {plateau_mean:.1f}")

    # plateau_level도 참고로 표시(얇게)
    if np.isfinite(plateau_level):
        plt.axhline(plateau_level, linestyle=":", linewidth=0.9,
                    label=f"Plateau level(p{int(PLATEAU_Q*100)}) = {plateau_level:.1f}")

    plt.ylim(YMIN, YMAX)
    plt.xlabel("Time (ms, relative)")
    plt.ylabel(Y_COL)
    plt.title(csv_path.name)
    plt.grid(True)

    # legend 중복(label="_plateau_shade") 제거를 위해, handle/label 재구성
    handles, labels = plt.gca().get_legend_handles_labels()
    uniq = []
    seen = set()
    for h, l in zip(handles, labels):
        if l == "_plateau_shade":
            continue
        if l not in seen:
            uniq.append((h, l))
            seen.add(l)
    if uniq:
        plt.legend([u[0] for u in uniq], [u[1] for u in uniq], loc="best")

    out_png = OUT_PLOT_DIR / f"{csv_path.stem}_{Y_COL}.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

    # =========================
    # (8) summary row
    # =========================
    summary = {
        "file": csv_path.name,
        "metric_col": Y_COL,

        "noise_sigma_idle": sigma_idle,
        "contact_level": contact_level,
        "sample_dt_ms_est": sample_dt_ms,

        "valid_count": valid_count,
        "contact_count": contact_count,
        "contact_fraction": contact_fraction,
        "contact_duration_ms": contact_duration_ms,

        "contact_mean": contact_mean,
        "contact_p95": contact_p95,
        "contact_max": contact_max,

        "plateau_q": PLATEAU_Q,
        "plateau_level": plateau_level,
        "plateau_mean": plateau_mean,
        "plateau_duration_ms": plateau_duration_ms,
    }

    return out_csv, out_png, summary


def write_spec_text(summary_df: pd.DataFrame, out_path: Path):
    """
    사양 문장 템플릿 생성:
    - plateau_mean (강도 중심, 시간 영향 최소)
    - contact_duration_ms (접촉 유지 특성)
    - noise_sigma_idle (노이즈/환경 영향)
    """
    lines = []
    lines.append("=== Spec / Requirement Wording Templates (Draft) ===\n")
    lines.append("아래 문장은 summary.csv 지표를 기반으로 사양/요구조건 문서에 그대로 사용할 수 있는 템플릿입니다.\n")

    lines.append("1) 접촉 강도(대표값) 사양\n")
    lines.append(" - 정의: Plateau mean = contact 구간 상위 20% (>= p80)의 평균\n")
    lines.append(" - 권고 문장 예시:\n")
    lines.append("   • [Sensitivity] 대상(예: Human finger, Brass rod ØX) 접촉 시 Plateau mean은 ≥ {목표값} 을 만족해야 한다.\n")
    lines.append("   • [Stability] 대상 접촉 시 Contact p95는 ≥ {목표값} 을 만족해야 한다.\n")

    lines.append("\n2) 접촉 유지(시간) 사양\n")
    lines.append(" - 정의: contact_duration_ms = 접촉으로 판정된 샘플 수 × 샘플간격(ms)\n")
    lines.append(" - 권고 문장 예시:\n")
    lines.append("   • [Contact duration] 지정 조건에서 접촉 유지 시간(contact_duration_ms)은 ≥ {목표값_ms} 이어야 한다.\n")
    lines.append("   • [Plateau duration] plateau_duration_ms는 ≥ {목표값_ms} 이어야 한다.\n")

    lines.append("\n3) 노이즈(Idle) 사양\n")
    lines.append(" - 정의: noise_sigma_idle = idle 구간(|y| 하위 30%) 표준편차\n")
    lines.append(" - 권고 문장 예시:\n")
    lines.append("   • [Noise] 무접촉 상태에서 noise_sigma_idle은 ≤ {허용값} 이어야 한다.\n")

    lines.append("\n4) 비교 시험(사람손 vs 황동봉) 보고서 문장 예시\n")
    lines.append(" - 권고 문장 예시:\n")
    lines.append("   • 사람손 대비 황동봉 ØX의 Plateau mean 증가는 {증가율%}로 확인되었으며, 이는 유효 결합 면적 증가에 따른 반응으로 해석된다.\n")
    lines.append("   • 동일 조건에서 contact_duration_ms가 짧은 경우는 ‘강도’가 아니라 ‘접촉 유지’가 부족한 것이므로 plateau_mean과 분리하여 평가한다.\n")

    # 간단한 자동 요약(가능한 범위)
    lines.append("\n=== Quick Summary (auto) ===\n")
    if len(summary_df) > 0:
        cols = ["contact_mean", "contact_p95", "plateau_mean", "contact_duration_ms", "noise_sigma_idle"]
        for c in cols:
            if c in summary_df.columns:
                s = summary_df[c].dropna()
                if len(s) > 0:
                    lines.append(f"- {c}: mean={s.mean():.2f}, min={s.min():.2f}, max={s.max():.2f}\n")

    out_path.write_text("".join(lines), encoding="utf-8")


def main():
    ensure_dirs()
    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        print(f"'{INPUT_DIR}' 폴더에 CSV가 없습니다.")
        return

    summaries = []
    print(f"총 {len(csv_files)}개 처리 시작... (Y_COL={Y_COL})")

    for p in csv_files:
        try:
            out_csv, out_png, summary = process_one_csv(p)
            summaries.append(summary)
            print(f"[OK] {p.name} -> {out_csv.name}, {out_png.name}")
        except Exception as e:
            print(f"[FAIL] {p.name}: {e}")

    # summary.csv 저장
    if summaries:
        sum_df = pd.DataFrame(summaries)
        summary_path = OUT_CSV_DIR / "summary.csv"
        sum_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"[OK] 요약 저장: {summary_path}")

        # 사양 문장 템플릿 파일 생성
        spec_path = OUT_CSV_DIR / "spec_text.txt"
        write_spec_text(sum_df, spec_path)
        print(f"[OK] 사양 문장 템플릿 저장: {spec_path}")

    print("완료!")


if __name__ == "__main__":
    main()
