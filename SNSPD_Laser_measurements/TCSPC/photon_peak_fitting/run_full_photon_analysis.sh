#!/bin/bash
# Complete photon number analysis pipeline for all bias voltages
# This script runs 4-Gaussian peak fitting and generates comprehensive reports

set -e  # Exit on error

SCRIPT_DIR="/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC/photon_peak_fitting"

echo "================================================================================"
echo "SNSPD PHOTON NUMBER ANALYSIS PIPELINE"
echo "================================================================================"
echo ""
echo "This pipeline will:"
echo "  1. Fit all blocks with 4-Gaussian model for each bias voltage"
echo "  2. Estimate mean photon number using Poisson statistics"
echo "  3. Generate individual photon peak fitting reports"
echo "  4. Generate individual power analysis reports"
echo "  5. Generate combined plots (all bias voltages)"
echo "  6. Generate main power sweep summary"
echo ""

# Array of bias voltages
BIAS_VOLTAGES=("70mV" "73mV" "74mV" "78mV")

# Step 1: Run fitting for all bias voltages
echo "================================================================================"
echo "STEP 1: FITTING ALL BLOCKS (4-Gaussian Model)"
echo "================================================================================"
echo ""

for BIAS in "${BIAS_VOLTAGES[@]}"; do
    echo "Processing ${BIAS}..."
    cd "$SCRIPT_DIR"
    python3 fit_all_blocks_75p7.py --bias "$BIAS"
    echo ""
done

echo "✓ All fits complete!"
echo ""

# Step 2: Generate individual photon peak fitting reports
echo "================================================================================"
echo "STEP 2: GENERATING PHOTON PEAK FITTING REPORTS"
echo "================================================================================"
echo ""

for BIAS in "${BIAS_VOLTAGES[@]}"; do
    echo "Generating photon peak report for ${BIAS}..."
    cd "$SCRIPT_DIR"
    python3 generate_html_report.py --bias "$BIAS"
    echo ""
done

echo "✓ All photon peak fitting reports generated!"
echo ""

# Step 3: Generate individual power analysis reports
echo "================================================================================"
echo "STEP 3: GENERATING POWER ANALYSIS REPORTS"
echo "================================================================================"
echo ""

for BIAS in "${BIAS_VOLTAGES[@]}"; do
    echo "Generating power analysis page for ${BIAS}..."
    cd "$SCRIPT_DIR"
    python3 generate_bias_analysis_html.py --bias "$BIAS"
    echo ""
done

echo "✓ All power analysis pages generated!"
echo ""

# Step 4: Generate combined plots
echo "================================================================================"
echo "STEP 4: GENERATING COMBINED PLOTS (ALL BIAS VOLTAGES)"
echo "================================================================================"
echo ""

cd "$SCRIPT_DIR"
python3 generate_combined_plots.py

echo "✓ Combined plots generated!"
echo ""

# Step 5: Generate main summary
echo "================================================================================"
echo "STEP 5: GENERATING MAIN POWER SWEEP SUMMARY"
echo "================================================================================"
echo ""

cd "$SCRIPT_DIR"
python3 generate_main_summary.py

echo ""
echo "================================================================================"
echo "✓ PHOTON NUMBER ANALYSIS COMPLETE!"
echo "================================================================================"
echo ""
echo "Output Structure:"
echo "  power_sweep/"
echo "    ├── power_sweep_summary.html          ← MAIN SUMMARY (START HERE)"
echo "    ├── combined/                         ← All combined plots"
echo "    │   ├── photon_number_*.png"
echo "    │   ├── combined_power_sweep_*.png"
echo "    │   └── ..."
echo ""
for BIAS in "${BIAS_VOLTAGES[@]}"; do
    echo "    ├── ${BIAS}/"
    echo "    │   ├── power_analysis.html        ← Power sweep analysis plots"
    echo "    │   └── peak_fits_75p7/"
    echo "    │       └── fitting_results_report.html  ← Photon peak fitting"
echo ""
done
echo "Main entry point:"
echo "  /Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3/power_sweep/power_sweep_summary.html"
echo ""
echo "Open the main summary HTML in your browser to explore all results!"
echo ""
