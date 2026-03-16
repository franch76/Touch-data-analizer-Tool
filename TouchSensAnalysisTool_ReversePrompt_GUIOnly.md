# Reverse Engineering Prompt – Build `TouchSensAnalysisTool.py` (GUI-Only, Layout-Specified)

You are to implement a **single-file Python program** named:

- `TouchSensAnalysisTool.py`

This version is **GUI-only** (no CLI mode). The program must provide a Tkinter GUI that:
- lets the user select **input folder** and **output folder** via buttons
- has **Run / Stop / Exit** buttons
- includes a **terminal-like log window** that shows progress in real time
- auto-sizes (or sets geometry) so **all widgets are visible without scrolling**
- supports background execution with graceful cancellation

The tool analyzes touch sensitivity CSV logs and produces CSV summaries + PNG plots.
Core plateau algorithm must be reused from `source/excel_dataVisualizer.py`.

---

## 1) Non-negotiable constraints

1. **Core algorithm reuse via dynamic import**
   - Load `source/excel_dataVisualizer.py` (relative path) using `importlib.util.spec_from_file_location`.
   - Reuse constants directly from the module:
     - `IDLE_Q, K_SIGMA, ABS_MIN, MIN_RUN, PLATEAU_Q`
   - Reuse functions directly from the module:
     - `parse_time_to_seconds()`
     - `find_true_runs()`
     - `estimate_sample_dt_ms()`
2. Do NOT change plateau extraction/segmentation logic.
3. Analysis-only tool:
   - no product pass/fail judgment
   - no external DB/system integration
   - no report generation
4. Outputs are:
   - CSV summaries
   - PNG plots
   - a log file

---

## 2) Dependencies / Runtime

- Python 3.10+
- Packages: numpy, pandas, matplotlib
- GUI: Tkinter
- Use `matplotlib.use("Agg")` unconditionally (GUI uses saved PNG files; no interactive plotting).

---

## 3) Input CSV requirements

Required columns:
- `Time`
- `Deviation_Button0`

Optional columns for tuning plots:
- `Reading_Button0`, `Baseline_Button0`, `Threshold_Button0`, `State_Button0`

Time parsing uses `CORE.parse_time_to_seconds()`.
If Time parsing fails → fallback to index-based x-axis.

---

## 4) File discovery rules

- User selects a root folder (input).
- Recursively scan `*.csv` using `Path.rglob("*.csv")`.
- Skip files under folders that contain `"output_"` in path parts.
- Skip files whose name starts with prefixes:
  - `("dashboard_",)`

---

## 5) Filename parsing rules

### 5.1 General
- `[Serial]_[Material]_[Size]_[Pad].csv` (exactly 4 tokens separated by `_`)
- Invalid → log `[INVALID_NAME] <filename>` and skip (unless GUI “Ignore filename rule” is enabled)

### 5.2 Human detection (substring match; bypass strict token rule)
- contains `"HuD_Index"` → human_type = `"HuD"`
- contains `"Hu_Index"` → human_type = `"Normal"`
- thumb variants: `"Hu_Th"` / `"Hu_Thumb"` / `"HuTh"` → human_type = `"Thumb"`

---

## 6) GUI Design Requirements (Layout is mandatory)

### 6.1 Window sizing (must)
- The window must be large enough so all widgets are visible without scrolling.
- Use one of the following approaches (choose one and implement fully):
  1) **Fixed geometry** (recommended): `root.geometry("1100x760")` and `root.resizable(False, False)`
  2) **Responsive geometry**: allow resizing but set minimum size: `root.minsize(1100, 760)` and use grid weights

If approach (2) is used, all frames must expand correctly.

### 6.2 Layout structure (must)
Use **3 vertical zones** with `ttk.Frame` + `grid()`:

1) **Top Controls Frame** (fixed)
2) **Middle Action Frame** (buttons + status)
3) **Bottom Log Frame** (terminal log, expands)

Use consistent padding: `padx=8, pady=6`.

#### Zone 1: Top Controls Frame
- Row A: Input folder
  - Label: “Input Folder”
  - Entry showing selected path
  - Button: “Browse…” → `filedialog.askdirectory()`
- Row B: Output folder
  - Label: “Output Folder”
  - Entry showing selected path
  - Button: “Browse…” → `filedialog.askdirectory()`
- Row C (recommended):
  - Reference selection radio: `Hu`, `HuD`, `Both`
  - Checkbox: “Ignore filename rule”

#### Zone 2: Middle Action Frame
- Buttons left-to-right:
  - **Run**
  - **Stop**
  - **Exit**
- Stop disabled until Run starts.
- Status label on the right:
  - “Idle / Running / Stopping… / Completed / Error”

#### Zone 3: Bottom Log Frame
- Label: “Terminal / Progress Log”
- Text widget + vertical scrollbar
- Auto-scroll to newest line
- Must stream logs during analysis

### 6.3 UI state rules (must)
- Run requires input/output paths selected; else log error and do nothing.
- While running:
  - Run disabled
  - Browse buttons disabled
  - Stop enabled
- After completion/cancel:
  - Stop disabled
  - Run enabled
  - Browse enabled

Optional:
- “Open Output” button (disabled until run complete) using `os.startfile()` on Windows.

---

## 7) Threading / Cancellation (must)

- Analysis runs in a background thread (`threading.Thread(daemon=True)`).
- Use `threading.Event()` as `cancel_event`.
- Stop sets `cancel_event` and logs: `[UI] Cancel requested...`
- Worker checks `cancel_event.is_set()` between files and stops gracefully.
- On cancel, write final log line: `[CANCELLED]` and keep partial outputs consistent.

Log streaming:
- Use `queue.Queue()` (worker → UI)
- UI polls every 100ms with `root.after(100, poll_queue)` and appends to Text.

---

## 8) Analysis logic (must match existing code behavior)

Per-file analysis uses:
- `Time` and `Deviation_Button0`
- idle/contact/plateau logic from CORE constants and helpers

Per-file metrics:
- `noise_sigma_idle`, `idle_p99`, `contact_mean`, `contact_p95`, `plateau_mean`
- `plateau_median`, `plateau_trimmed_mean`
- `contact_duration_ms`, `plateau_duration_ms`
- plus masks for plotting

Also compute:
- `snr_plateau = plateau_mean / noise_sigma_idle` (safe division)

Replicate aggregation + QC gating:
- detect replicate suffixes
- apply min_plateau_ms and min_snr gating
- aggregate with median by default

Defaults (GUI-only constants):
- `min_plateau_ms = 400.0`
- `min_snr = 20.0`
- `min_valid_reps = 2`

Reference handling:
- collect Hu (Normal) and HuD plateau_mean lists
- compute offsets for target files

---

## 9) Outputs (must)

Create output folder under chosen output base:
- `<input_folder_name>_<YYYYMMDD_HHMMSS>/`

Write:
- `analysis.log`
- `raw_summary.csv`
- `raw_summary_qc.csv`
- `summary.csv`
- `group_stats.csv`
- `analysis_guide_ko.md`

Plots:
- `plots/` (waveforms, tuning, overlays, group plots)
- PNG, y-axis fixed 0..1000, ASCII-safe titles.

---

## 10) Deliverable

Produce complete `TouchSensAnalysisTool.py` implementing **only GUI mode** as specified.
Running the script must open the GUI (no CLI required).
