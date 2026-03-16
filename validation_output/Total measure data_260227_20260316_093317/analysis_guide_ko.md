# Touch Sensitivity Analysis Guide (GUI)

## Input
- Required columns: `Time`, `Deviation_Button0`
- Optional columns: `Reading_Button0`, `Baseline_Button0`, `Threshold_Button0`, `State_Button0`
- Filename format: `[Serial]_[Material]_[Size]_[Pad].csv`

## Core Logic
- Idle/noise estimation from lower-activity samples
- Contact detection using dynamic threshold and minimum run length
- Plateau extraction from upper quantile of contact samples
- Replicate QC and aggregation

## Outputs
- `raw_summary_qc.csv`: per-file metrics + QC result
- `raw_summary.csv`: selected raw columns
- `summary.csv`: replicate-aggregated summary
- `group_stats.csv`: group-level mean/std/CI
- `plots/`: waveform, tuning, boxplot, overlay, dispersion images
- `analysis.log`: progress/errors

## Filter
- GUI filter supports `Material`, `Size`, `Pad`
- `All data (no filter)` ignores token filters
