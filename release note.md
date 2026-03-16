2026-02-27 08:22:25
- Filter scan now strictly uses filename position rules: material=token[1], size=token[2], pad=token[3].
- Hu/HuD/Hu_Th references are added to material list only when filename does not have 4 tokens.

2026-02-27 08:48:16
- Human references now map into material/size/pad (Hu/HuD + Index/Th + Na) for filtering and plots.
- Group keys include human data so boxplots/material_size_padNa/dispersion include fingers when selected.
- Material option for human data uses structured tokens instead of raw names.

2026-02-27 08:54:59
- Filtering/scanning now strictly uses filename positions [serial]_[material]_[size]_[pad] only.
- Human references are no longer injected into material filters; only token positions define filters.

2026-02-27 08:58:07
- Terminal summary now lists invalid-name files, analyzed files, and error files at end of run.

2026-03-16 10:04:05
- Refactored monolithic script into modules under `touch_sens/` (`core`, `models`, `common`, `analysis`, `stats`, `plot_helpers`) while keeping `TouchSensAnalysisTool.py` as the main GUI entry point.
- Removed `human_type`-specific logic and `offset_vs_Hu` flow from parsing, summaries, and analysis outputs.
- Added descriptive statistics feature: GUI options (`enable`, `group`, `scope`) and CSV export `descriptive_<groupby>_<scope>.csv`.
- Added grouped descriptive stats calculation (count/mean/std/min/q25/median/q75/max) by selected key (`material`, `size`, `pad`).
- Updated analysis guide output content to match current non-human-type workflow.
