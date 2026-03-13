#!/bin/bash
set -euo pipefail

cd /Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC

if [[ $# -gt 0 ]]; then
	python3 run_channel_analysis.py --channel "$1"
else
	python3 run_channel_analysis.py
fi