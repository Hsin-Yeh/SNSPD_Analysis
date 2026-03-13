# SNSPD Analysis Report Architecture (Consolidated Version)

## System Overview

The SNSPD analysis pipeline generates multi-level HTML reports for TCSPC (Time-Correlated Single-Photon Counting) characterization of superconducting nanowire single-photon detectors (SNSPDs).

### Three-Tier Navigation Structure

```
┌─────────────────────────────────────────┐
│   Main Summary Page (All Biases)        │
│   power_sweep_summary.html              │
│   └─ Power Sweep Analysis (Combined)    │
│   └─ Bias Voltage Comparison            │
└──────┬──────────────────┬────────────────┘
       │                  │
       ▼                  ▼
    ┌──────────┐      ┌──────────┐
    │  70mV   │      │  73mV    │
    ├─────────┤      ├──────────┤
    │analysis │      │analysis  │
    │_report  │      │_report   │
    │.html    │      │.html     │
    │ ▼ ▼ ▼  │      │ ▼ ▼ ▼   │
    │P B D   │      │P B D    │
    └────┬────┘      └────┬─────┘
         │                │
         ▼                ▼
    ┌─────────┐       ┌─────────┐
    │peak_    │       │peak_    │
    │fits_    │       │fits_    │
    │75p7/    │       │75p7/    │
    │fitting_ │       │fitting_ │
    │results_ │       │results_ │
    │report   │       │report   │
    │.html    │       │.html    │
    └─────────┘       └─────────┘

Legend:
P = Photon Peak Fitting
B = Photon Peaks (individual block plots)
D = Dark/Power Analysis
```

## File Structure

### Input Data
```
power_sweep/
├── 70mV/
│   ├── peak_fits_75p7/
│   │   ├── fit_results_summary.json        (Gaussian fit results)
│   │   ├── individual_blocks/              (Per-block fitting plots)
│   │   └── ...
│   ├── [11 power analysis plots]           (Count rate, dark, histograms)
│   └── ...
├── 73mV/
│   └── ... (same structure)
├── 74mV/
│   └── ... (same structure)
├── 78mV/
│   └── ... (same structure)
└── combined/
    ├── [8 comparison plots]                (Bias/power comparisons)
    └── ...
```

### Output Structure (Generated)
```
power_sweep/
├── 70mV/
│   ├── analysis_report.html                ⭐ PRIMARY: Consolidated bias report
│   ├── peak_fits_75p7/
│   │   ├── fitting_results_report.html     (Individual block details)
│   │   └── [6 photon peak fitting plots]
│   └── [11 power analysis plots]
├── 73mV/
│   └── ... (same structure)
├── 74mV/
│   └── ... (same structure)
├── 78mV/
│   └── ... (same structure)
├── combined/
│   ├── [8 comparison plots]
│   └── ...
└── power_sweep_summary.html                ⭐ ENTRY POINT: Master summary page
```

## Report Generators

### 1. `generate_main_summary.py`
- **Purpose**: Generate master summary page showing all bias voltages
- **Inputs**: 
  - Existing combined comparison plots (8 plots)
  - Bias voltage summaries from each folder
- **Outputs**: `power_sweep_summary.html` at root level
- **Features**:
  - Quick navigation to all bias reports
  - Summary statistics table for each bias
  - Power sweep analysis across all biases
  - NO photon number plots (removed in consolidation)

### 2. `generate_bias_report.py` ⭐ NEW
- **Purpose**: Generate comprehensive report for single bias voltage
- **Inputs**:
  - Photon peak fitting results: `peak_fits_75p7/fit_results_summary.json`
  - Peak fit plots from `peak_fits_75p7/` (7 plots)
  - Power analysis plots in bias folder (8-11 plots)
- **Outputs**: `{bias_label}/analysis_report.html`
- **Features**:
  - Section 1: Photon Peak Fitting (4-Gaussian analysis)
    - Peak widths vs power
    - Peak positions vs power
    - Peak amplitudes vs power
    - Fit quality (R²) vs power
    - Peak width evolution
    - Normalized amplitudes
    - Estimated photon number vs power
  - Section 2: Power Sweep Analysis
    - Count rate analysis
    - Dark count comparison
    - Histograms
    - Peak ratios
  - Links to detailed fitting results for individual blocks

### 3. `generate_combined_plots.py` (SIMPLIFIED)
- **Purpose**: List and verify combined analysis plots
- **Inputs**: Files in `power_sweep/combined/` directory
- **Outputs**: Console summary (no new plots)
- **Features**:
  - Replaced entire plot generation with listing script
  - Checks for 8 key combined plots
  - NO longer generates photon number plots
  - Validates file existence

### 4. `generate_fitting_results_report.py`
- **Purpose**: Generate detailed report for individual measurement blocks
- **Inputs**: Per-block fitting results from `peak_fits_75p7/individual_blocks/`
- **Outputs**: `peak_fits_75p7/fitting_results_report.html`
- **Features**:
  - Table of all blocks with fit parameters
  - Individual block fit plots
  - R² statistics
  - Peak parameter trends

### 5. `regenerate_all_reports.py` ⭐ NEW
- **Purpose**: Batch regeneration of all reports
- **Runs in sequence**:
  1. `generate_combined_plots.py` (list plots)
  2. `generate_bias_report.py` for each bias (70mV, 73mV, 74mV, 78mV)
  3. `generate_main_summary.py` (master page)
- **Error handling**: Logs failures for each step
- **Usage**: Single command to regenerate entire structure

## Analysis Layers

### Layer 1: Master View (Main Summary)
- **Audience**: Quick overview seekers
- **Content**: Cross-bias comparisons
- **Key Plots**: Power sweep, bias comparisons
- **Limitations**: No bias-specific detail

### Layer 2: Bias View (Analysis Report) ⭐ PRIMARY INTERFACE
- **Audience**: Detailed analysis users
- **Content**: All analysis for one bias voltage
- **Subsections**:
  - Photon peak fitting (7 plots showing peak parameters vs power)
  - Power sweep analysis (11 plots showing count rates, dark counts, etc.)
- **Navigation**: Back to main, forward to block details

### Layer 3: Block View (Fitting Results)
- **Audience**: Parameter verification/debugging
- **Content**: Individual measurement block results
- **Details**: Per-block Gaussian fit parameters, residuals
- **Format**: Table + individual fit plots

## Data Analysis Pipeline

### 4-Gaussian Peak Fitting
```
Raw TCSPC histogram
  ↓
Tail region detection (75.7 ns adaptive cut)
  ↓
4-Gaussian fitting on n=1,2,3,4 photon peaks
  ├─ Mean tolerance: ±0.1% (±75 ps)
  ├─ Sigma tolerance: ±10%
  └─ Amplitude: free parameter
  ↓
Fit quality metrics (R², chi-square)
  ↓
Store: peak_fits_75p7/fit_results_summary.json
  ↓
Generate visualization plots
  ├─ Peak widths vs power
  ├─ Peak positions vs power
  ├─ Peak amplitudes vs power
  ├─ R² vs power
  ├─ Normalized amplitudes
  └─ Estimated photon number μ
```

### Photon Number Estimation
```
Normalized peak amplitudes (A_n / A_1)
  ↓
Assume Poisson statistics: P(n) = μⁿ exp(-μ) / n!
  ↓
Chi-square minimization on amplitude ratios
  ↓
Extract mean photon number μ
  ↓
Fit: μ ∝ P^α (power law)
```

## Key Changes in Consolidation

### What Was Removed
1. **Photon Number Combined Plots** (from `generate_combined_plots.py`)
   - Old: 6 plots aggregating photon data across all bias voltages
   - Reason: Redundant with per-bias photon analysis in `analysis_report.html`
   - Plots removed:
     - `photon_number_vs_power_all_bias.png`
     - `photon_number_vs_power_loglog.png`
     - `fit_quality_vs_power_all_bias.png`
     - `normalized_amplitudes_all_peaks.png`
     - `peak_widths_vs_power_all_bias.png`
     - `peak_positions_spread_all_bias.png`

2. **Separate Bias Analysis Pages** (from `generate_bias_analysis_html.py`)
   - Old: `power_analysis.html` (11 power sweep plots)
   - Old: `fitting_results_report.html` in root (photon peak plots)
   - New: Combined `analysis_report.html` (photon + power in one page)

3. **Main Summary Photon Section** (from `generate_main_summary.py`)
   - Old: "Photon Number Analysis (Combined)" showing 6 plots
   - New: Only "Power Sweep Analysis (Combined)" showing 8 plots
   - Reason: Photon analysis is per-bias now, not cross-bias

### What Was Added
1. **`generate_bias_report.py`**: New unified report generator
2. **`regenerate_all_reports.py`**: Batch regeneration script
3. **Documentation files**: `CONSOLIDATION_SUMMARY.md`, `CLEANUP_CHECKLIST.md`

## Navigation Flow

### User Journey: "I want to analyze 70mV bias"
```
1. Open power_sweep_summary.html
   ↓
2. Find "70mV" in bias table
   ↓
3. Click link to 70mV/analysis_report.html
   ↓
4. View consolidated analysis:
   - Section 1: Photon peak fitting (7 plots)
   - Section 2: Power sweep analysis (8-11 plots)
   ↓
5. Optionally click "View individual block details"
   ↓
6. View peak_fits_75p7/fitting_results_report.html
```

### User Journey: "Compare all bias voltages"
```
1. Open power_sweep_summary.html
   ↓
2. View cross-bias summary table
   ↓
3. View "Power Sweep Analysis (Combined)" plots
   ↓
4. For specific bias, click to analysis_report.html
```

## Performance Characteristics

| Metric | Value |
|--------|-------|
| Good Fits per Bias | ~150 blocks (R² > 0.95) |
| Power Range | 0.5 - 10 µW |
| HTML Report Size | ~2-5 MB (including images) |
| Generation Time | <5 min for all reports |
| Plot Count per Bias | 15+ plots |
| Total Plots Generated | ~60+ across all biases |

## Dependencies and Requirements

### Python Libraries
- `numpy`: Numerical computations
- `matplotlib`: Plot generation
- `json`: Results file I/O
- `pathlib`: Path handling
- `argparse`: Command-line arguments

### Folder Structure Requirements
```
/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3/power_sweep/
├── {bias}/peak_fits_75p7/fit_results_summary.json  (Required)
├── {bias}/*.png files                             (Input plots)
└── combined/*.png files                           (Input plots)
```

### Output Locations
```
/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3/power_sweep/
├── {bias}/analysis_report.html                    (Generated)
├── {bias}/peak_fits_75p7/fitting_results_report.html (Generated)
└── power_sweep_summary.html                       (Generated in root)
```

## Troubleshooting

### Missing Plots in Reports
- Check that plot PNG files exist in expected locations
- Verify image paths in HTML are relative and correct
- Check file permissions and accessibility

### HTML Not Displaying
- Open in modern browser (Chrome, Firefox, Safari)
- Check browser console for JavaScript errors
- Verify all CSS is embedded in HTML

### Regeneration Failures
- Check all bias folders exist (70mV, 73mV, 74mV, 78mV)
- Verify `fit_results_summary.json` exists in each `peak_fits_75p7/`
- Check Python version compatibility (3.6+)

