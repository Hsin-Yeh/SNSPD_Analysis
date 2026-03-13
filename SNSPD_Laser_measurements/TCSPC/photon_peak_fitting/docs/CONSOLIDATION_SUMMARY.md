# Consolidation & Simplification Summary

## Overview
Completed major refactoring of SNSPD analysis reporting to eliminate redundancy and improve navigation structure.

## Changes Made

### 1. ✅ Removed Photon Number Combined Plots
**File**: `generate_combined_plots.py`
- **Before**: 250+ lines generating 6 photon number plots from all bias voltages combined
  - `photon_number_vs_power_all_bias.png`
  - `photon_number_vs_power_loglog.png`
  - `fit_quality_vs_power_all_bias.png`
  - `normalized_amplitudes_all_peaks.png`
  - `peak_widths_vs_power_all_bias.png`
  - `peak_positions_spread_all_bias.png`
  
- **After**: 20-line script that only lists existing combined plots
  - No new photon number plots generated
  - Combined folder retains only pre-existing plots (bias comparison, power sweep, etc.)
  
**Impact**: Eliminates duplication since photon analysis is now consolidated per-bias

### 2. ✅ Updated Main Summary Page
**File**: `generate_main_summary.py`
- **Removed**: Entire "Photon Number Analysis (Combined)" section
- **Kept**: "Power Sweep Analysis (Combined)" section with 8 comparison plots
- **Result**: Cleaner main page focused on cross-bias power sweep analysis
- **Navigation**: Main page links to individual bias reports for photon-specific analysis

### 3. ✅ Created Consolidated Bias Report
**File**: `generate_bias_report.py` (NEW)
- **Purpose**: Single comprehensive HTML report per bias voltage combining:
  1. **Photon Peak Fitting Analysis** (7 plots)
     - Peak widths vs power
     - Peak positions vs power
     - Peak amplitudes vs power
     - Fit quality (R²) vs power
     - Peak width evolution
     - Normalized amplitudes
     - Estimated photon number vs power
  
  2. **Power Sweep Analysis** (variable plots from existing analyses)
     - Count rate analysis
     - Dark count comparison
     - Histogram comparisons
     - Peak ratio analysis
     - Individual histograms
  
- **Output Location**: `/power_sweep/{bias_label}/analysis_report.html`
- **Navigation**: Links back to main summary, includes link to individual block fitting details

### 4. ✅ Regeneration Script
**File**: `regenerate_all_reports.py` (NEW)
- Coordinates full report regeneration:
  1. Generate combined plots listing (photon plots excluded)
  2. Generate individual bias reports (4 bias voltages)
  3. Generate main summary page
- Provides clear progress tracking and error handling

## Before/After Structure

### BEFORE (Redundant)
```
power_sweep/
├── 70mV/
│   ├── fitting_results_report.html      (photon only)
│   ├── power_analysis.html              (power/dark only)
│   └── ...
├── 73mV/
│   ├── fitting_results_report.html
│   ├── power_analysis.html
│   └── ...
├── combined/
│   ├── photon_number_vs_power_all_bias.png    (redundant)
│   ├── photon_number_vs_power_loglog.png      (redundant)
│   ├── fit_quality_vs_power_all_bias.png      (redundant)
│   ├── combined_power_sweep_linear.png        (unique)
│   └── ...
└── power_sweep_summary.html
    (with Photon + Power sections)
```

### AFTER (Consolidated)
```
power_sweep/
├── 70mV/
│   ├── analysis_report.html             (CONSOLIDATED: photon + power)
│   ├── peak_fits_75p7/
│   │   ├── fitting_results_report.html  (individual blocks)
│   │   └── ...
│   └── ...
├── 73mV/
│   ├── analysis_report.html
│   └── ...
├── combined/
│   ├── combined_power_sweep_linear.png   (unique cross-bias plots)
│   ├── combined_plot1_linear.png
│   └── ...
│   (NO photon plots)
└── power_sweep_summary.html
    (Power Sweep section only)
```

## Benefits

1. **Reduced Redundancy**
   - No separate photon plots for all-bias-combined (available per-bias instead)
   - Single unified report per bias instead of 2 separate pages
   
2. **Clearer Navigation**
   - Main summary → Power sweep analysis across biases
   - Bias report → Complete analysis (photon + power) for that bias
   - Block details → Individual fit results in sub-folders
   
3. **Simpler File Generation**
   - `generate_combined_plots.py`: Simplified (~95% reduction in lines)
   - `generate_main_summary.py`: Cleaned up (~15% reduction)
   - New `generate_bias_report.py`: Focused consolidation script
   
4. **User Experience**
   - One click to see all analysis for a specific bias voltage
   - No confusion about which page to view for different analyses
   - Faster page loading (consolidated content)

## Files Modified
- ✅ `generate_combined_plots.py` - Simplified, removed photon plot generation
- ✅ `generate_main_summary.py` - Removed photon section from HTML generation
- ✅ `generate_bias_report.py` - NEW: Consolidated bias analysis report
- ✅ `regenerate_all_reports.py` - NEW: Regeneration script

## Files Affected (For Regeneration)
- Individual bias folders: `70mV/`, `73mV/`, `74mV/`, `78mV/`
- Combined folder: `/combined/`
- Root output: `power_sweep_summary.html`

## Next Steps

To regenerate all reports with the new structure:

```bash
cd /Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC/photon_peak_fitting
python3 regenerate_all_reports.py
```

Or run individually:

```bash
# 1. Combined plots (photon plots removed)
python3 generate_combined_plots.py

# 2. Individual bias reports (one per bias)
python3 generate_bias_report.py --bias 70mV
python3 generate_bias_report.py --bias 73mV
python3 generate_bias_report.py --bias 74mV
python3 generate_bias_report.py --bias 78mV

# 3. Main summary
python3 generate_main_summary.py
```

## Cleanup Tasks (Optional)

If desired, the following can be deleted/archived:
- Old `generate_bias_analysis_html.py` (functionality now in `generate_bias_report.py`)
- Old `photon_number_summary/` folder if it exists (plots now integrated per-bias)
- Old `fitting_results_report.html` files (replaced by unified `analysis_report.html`)
- Old `power_analysis.html` files (content now in unified `analysis_report.html`)

