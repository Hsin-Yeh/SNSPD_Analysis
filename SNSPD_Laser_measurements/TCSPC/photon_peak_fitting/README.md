# Photon Number-Resolved Analysis

This folder contains scripts for extracting photon number information from TCSPC (Time-Correlated Single Photon Counting) histograms using 4-Gaussian peak fitting and Poisson statistics.

## Overview

The analysis pipeline fits photon arrival time histograms with a multi-Gaussian model to resolve individual photon number peaks (n=1, 2, 3, 4). The relative amplitudes of these peaks are then used to estimate the mean photon number μ at each laser power level using Poisson statistics.

## Analysis Method

### 4-Gaussian Peak Fitting

Each TCSPC histogram is fitted with 4 Gaussian peaks representing 1, 2, 3, and 4 photon detection events:

- **Fixed Mean Positions**: Peak centers are fixed based on a high-SNR reference block (block 10 at 73mV)
- **Mean Tolerance**: ±0.1% (±75 ps at 75 ns) to account for minor timing variations
- **Sigma Tolerance**: ±10% from reference block values
- **Adaptive Tail Cut**: 75.7 ns for blocks ≤160, 75.75 ns for blocks >160 (to handle late arrival events)

### Poisson Statistics

The mean photon number μ is estimated from the normalized peak amplitudes using the Poisson distribution:

```
P(n|μ) = (μ^n × e^(-μ)) / n!
```

Where:
- n = photon number (1, 2, 3, 4)
- μ = mean photon number (to be estimated)
- P(n|μ) = probability of detecting n photons given mean μ

The estimation uses chi-square minimization to find the μ value that best fits the observed normalized amplitudes.

## Scripts

### Main Analysis Pipeline

1. **`fit_all_blocks_75p7.py`** - Main fitting script
   - Performs 4-Gaussian fitting on all blocks for a specified bias voltage
   - Usage: `python3 fit_all_blocks_75p7.py --bias <voltage>`
   - Examples: `--bias 70mV`, `--bias 73mV`, `--bias 74mV`, `--bias 78mV`
   - Output: Individual fit plots in `fitting_histograms/` subfolder, `fit_results_summary.json`

2. **`generate_html_report.py`** - Individual bias voltage report generator
   - Creates comprehensive HTML report with 6 analysis plots
   - Usage: `python3 generate_html_report.py --bias <voltage>`
   - Output: `fitting_results_report.html` and summary plots

3. **`generate_power_sweep_summary.py`** - Multi-bias summary generator
   - Aggregates results from all bias voltages
   - Creates comparative plots across bias voltages
   - Usage: `python3 generate_power_sweep_summary.py`
   - Output: `power_sweep_summary.html` in `photon_number_summary/` folder

4. **`run_full_photon_analysis.sh`** - Complete pipeline script
   - Runs fitting, generates reports, and creates summary for all bias voltages
   - Usage: `./run_full_photon_analysis.sh`

## Output Structure

```
/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3/power_sweep/
├── 70mV/
│   └── peak_fits_75p7/
│       ├── fitting_histograms/          # Individual block fit plots
│       │   ├── block_105_fit_75p7.png
│       │   ├── block_110_fit_75p7.png
│       │   └── ...
│       ├── fit_results_summary.json     # Raw fitting data
│       ├── fitting_results_report.html  # Main report
│       └── [6 summary plots].png
├── 73mV/
│   └── peak_fits_75p7/
│       └── ... (same structure)
├── 74mV/
│   └── peak_fits_75p7/
│       └── ... (same structure)
├── 78mV/
│   └── peak_fits_75p7/
│       └── ... (same structure)
└── photon_number_summary/
    ├── power_sweep_summary.html         # Comprehensive summary
    ├── photon_number_vs_power_all_bias.png
    ├── photon_number_vs_power_loglog.png
    ├── fit_quality_vs_power_all_bias.png
    └── normalized_amplitudes_all_peaks.png
```

## Key Analysis Parameters

### Fitting Parameters (in `fit_all_blocks_75p7.py`)

```python
# Reference peak positions from block 10 @ 73mV
FIXED_MEANS = [75.2356, 75.3386, 75.4688, 75.5880]  # ns

# Fitting window
T_MIN_NS = 75.0
T_MAX_NS = 79.0

# Tail cuts (adaptive based on block number)
cut_time_ns = 76.2  # Upper cut for fitting
tail_cut_ns = 75.7 (or 75.75 for blocks >160)  # Lower cut for Poisson estimation

# Tolerances
mean_tolerance = 0.001  # 0.1%
sigma_tolerance = 0.10  # 10%
```

### Quality Filters

- **R² Threshold**: Fits with R² > 0.95 are considered "good quality"
- **Block Filter**: Only blocks ≤166 are included in final reports (blocks >166 show degraded fit quality)

## Plot Descriptions

### Individual Bias Voltage Reports

1. **Plot 1: Peak Widths vs Power** - Evolution of Gaussian widths (σ) for each photon number
2. **Plot 2: Peak Positions vs Power** - Stability of peak centers over power range
3. **Plot 3: Peak Amplitudes vs Power** - Raw amplitudes showing power dependence
4. **Plot 4: Fit Quality vs Power** - R² values indicating fit reliability
5. **Plot 5: Normalized Amplitudes vs Power** - Relative peak heights (Poisson probabilities)
6. **Plot 6: Estimated Photon Number vs Power** - Main result: μ vs P relationship with error bars

### Power Sweep Summary

1. **Photon Number vs Power (All Biases)** - Comparative plot with error bars
2. **Log-Log Plot with Power Law Fits** - μ ∝ P^slope analysis
3. **Fit Quality Comparison** - R² vs power for all biases
4. **Normalized Amplitudes (All Peaks)** - Individual peak evolution across biases

## Example Usage

### Quick Start - Run Full Pipeline

```bash
cd /Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC/photon_peak_fitting
./run_full_photon_analysis.sh
```

### Run Individual Steps

```bash
# 1. Fit one bias voltage
python3 fit_all_blocks_75p7.py --bias 73mV

# 2. Generate report for that bias
python3 generate_html_report.py --bias 73mV

# 3. After running all bias voltages, create summary
python3 generate_power_sweep_summary.py
```

## Interpreting Results

### Mean Photon Number vs Power

The relationship between mean photon number μ and laser power P should be approximately linear:

```
μ ≈ η × P × τ
```

Where:
- η = system detection efficiency
- P = laser power
- τ = measurement time window

### Poisson Distribution

At low powers (μ < 1):
- n=1 peak dominates
- Multi-photon events rare

At moderate powers (μ ≈ 1-3):
- Multiple peaks visible
- Poisson statistics clearly observable

At high powers (μ > 4):
- Peaks begin to overlap
- 4-Gaussian model may become insufficient

### Error Analysis

Error bars on photon number estimates come from:
1. Chi-square goodness-of-fit (Poisson model quality)
2. Gaussian fit uncertainties (propagated through normalization)

## Troubleshooting

### Poor Fit Quality (Low R²)

- Check if peaks are well-separated (sufficient timing resolution)
- Verify tail cut is appropriate (view individual block plots)
- Consider if >4 photon peaks are contaminating the signal

### Non-Physical Photon Numbers

- μ should increase monotonically with power
- If μ < 1 at high powers, check for detector saturation
- Discontinuities may indicate incorrect peak identification

### Missing Data

- Some blocks may fail quality filters (R² < 0.95, block >166)
- Check individual fit plots in `fitting_histograms/` to diagnose
- PHU file loading errors indicate missing raw data

## References

### Key Files
- `/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC/photon_peak_fitting/` - Analysis scripts
- `/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3/power_sweep/` - Output results

### Dependencies
- `read_phu` - PicoQuant PHU file parser (custom module)
- `scipy.optimize.curve_fit` - Gaussian fitting
- `scipy.optimize.minimize_scalar` - Poisson chi-square minimization
- `matplotlib` - Plotting
- `numpy` - Numerical operations

## Author & Version

- **Created**: February 2025
- **Device**: SMSPD_3
- **Analysis Version**: 75p7 (75.7 ns tail cut with adaptive extension)
- **Bias Voltages Analyzed**: 70mV, 73mV, 74mV, 78mV
