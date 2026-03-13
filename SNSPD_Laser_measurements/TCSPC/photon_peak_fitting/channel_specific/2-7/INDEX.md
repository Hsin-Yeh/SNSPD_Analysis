# Channel 2-7 Specific Items

These scripts were moved here from the parent `photon_peak_fitting/` directory because they contain hardcoded `2-7` raw-data paths and are channel-specific exploratory utilities:

- `analyze_n1_spectrum.py`
- `fit_all_blocks_constrained.py`
- `fit_all_blocks_mean_constrained.py`
- `fit_template_plus_3gaussians.py`
- `fit_all_blocks_75p7_limits.py`

Migration status:

1. ✅ Scripts moved into this folder.
2. ✅ Lightweight wrapper scripts left at original paths for backward compatibility.
3. ✅ Hardcoded paths parameterized via CLI flags (`--phu-file`, `--analysis-summary`, `--output-dir`, and `--template-file` where applicable).
