# Consolidation Cleanup Checklist

## Required Items (Already Completed ✅)
- [x] Remove photon number plot generation from `generate_combined_plots.py`
- [x] Remove photon number section from `generate_main_summary.py`
- [x] Create consolidated `generate_bias_report.py` combining photon + power analysis
- [x] Create `regenerate_all_reports.py` for batch regeneration
- [x] Update main summary to only show power sweep analysis section

## Optional Cleanup Items (Can be deleted/archived)

### 1. Old Scripts
- [ ] Delete `generate_bias_analysis_html.py`
  - Reason: Functionality replaced by `generate_bias_report.py`
  - Dependency check: Verify no other scripts call this
  - Safe to delete: Yes, this was the separate power_analysis page generator

- [ ] Delete old `generate_html_report.py` (if separate photon version exists)
  - Current status: Check if this still generates fitting_results_report.html separately
  - Safe to delete: Only if functionality is covered by new `generate_bias_report.py`

### 2. Old Output Files/Folders

- [ ] Archive old `photon_number_summary/` folder
  - Location: Check if `/Users/ya/SNSPD_analyzed_output/` has this folder
  - Contains: Old photon analysis from previous generation approach
  - Safe to delete: Yes, all plots now integrated per-bias

- [ ] Delete old `power_analysis.html` files
  - Location: Each bias folder: `70mV/`, `73mV/`, `74mV/`, `78mV/`
  - Filename: `power_analysis.html`
  - Safe to delete: Yes, content now in `analysis_report.html`

- [ ] Delete old `fitting_results_report.html` files (if separate from new structure)
  - Location: Same bias folders
  - Safe to delete: Only if new `analysis_report.html` replaces them completely

### 3. Configuration/Documentation

- [ ] Review and update README files if they reference old structure:
  - [ ] `/SNSPD_Laser_measurements/TCSPC/README.md` - Update analysis flow documentation
  - [ ] `/power_sweep/README.md` - Update file structure documentation

### 4. Verification Tasks

- [ ] Test `regenerate_all_reports.py` completes without errors
- [ ] Verify all 4 bias reports generate correctly:
  - [ ] 70mV analysis_report.html loads in browser
  - [ ] 73mV analysis_report.html loads in browser
  - [ ] 74mV analysis_report.html loads in browser
  - [ ] 78mV analysis_report.html loads in browser
- [ ] Verify main summary page displays correctly
- [ ] Verify all image links in HTML reports are working
- [ ] Verify navigation links between pages work

## Recommended Deletion Order (if proceeding with cleanup)

1. First, run full regeneration with new scripts to confirm they work
2. Delete old `generate_bias_analysis_html.py`
3. Archive/delete old `power_analysis.html` files from each bias folder
4. Archive old `photon_number_summary/` folder
5. Review and update documentation
6. Keep backups of old scripts until confident in new structure

## Notes

- All changes are backward compatible - old files can remain if desired
- New structure doesn't depend on old scripts, so they're safe to remove
- Consider keeping one copy of old scripts for reference/rollback if needed
- New `generate_combined_plots.py` is much simpler, so rollback is straightforward

