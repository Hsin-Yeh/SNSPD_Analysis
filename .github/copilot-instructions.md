# Copilot Working Rules for SNSPD_Analysis

Apply these rules on every request unless the user explicitly says otherwise.

## Always-do Checklist

1. **Run-through before finishing**
   - Execute the relevant analysis pipeline/scripts after code changes.
   - Confirm outputs regenerate successfully.

2. **Refresh plots and reports**
   - Always refresh plots after any analysis or plotting script changes.
   - Rebuild any affected plots/HTML reports when analysis logic changes.
   - Verify key output files are updated.

3. **Validate code changes**
   - Run a syntax check (`py_compile`) or targeted script test for edited Python files.
   - Surface real warnings/errors to the user.

4. **Keep changes scoped**
   - Edit only files required for the request.
   - Avoid unrelated refactors.

5. **Commit hygiene (when committing is requested)**
   - If the user asks for a commit, create it in the same turn after validation/regeneration.
   - Commit **scripts/config/docs only**.
   - **Do not commit generated output files** (plots, html outputs, JSON outputs, temporary logs, derived artifacts).
   - Use `git add` with explicit paths and avoid broad globs.

6. **Clear handoff**
   - Summarize: what changed, where, what was run, and what was regenerated.

## Output files to avoid committing

Examples (non-exhaustive):
- Generated figures (`*.png`, `*.pdf`, `*.svg`)
- Generated reports (`analysis_report.html`, summary HTML pages)
- Generated analysis outputs (`analysis_summary.json`, fit result JSON, derived CSV)
- Runtime/debug logs (`*.log`)
- Temporary/intermediate files

## Preferred workflow

1. Implement code/config changes.
2. Run syntax/targeted checks.
3. Run channel/script pipeline to refresh outputs.
4. Verify regenerated outputs exist and look sane.
5. Prepare script-only commit set if/when user asks to commit.