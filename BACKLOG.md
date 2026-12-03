# Pipeline backlog

## Completed in this pass

- Implement circadian activity bins, rest bouts and a fixed-period rhythm estimate.
- Implement rotarod detection-loss candidates and rolling position stability.
- Implement a weighted anxiety composite with explicit reference statistics.
- Expose callable imports and examples in the reference-script registry.
- Add known-answer regression checks for all three analyses.
- Fix Windows process-liveness checks in the toolkit and workflow runner.

## Remaining

- Exercise the workflow and toolkit correction editors on a real recording through save, reopen and downstream regeneration.
- Validate the optional Optuna and pyspi paths with their dependencies installed, including directed matrix orientation and library-version compatibility.
- Validate coupling measures against annotated following events and appropriate time-shift controls.
- Review tracking quality on the completed recordings, including identity swaps and duplicate tracks.
- Reconcile remaining configuration-template differences with built-in defaults.
- In the linking tuner, preserve the actual current configuration as the baseline when its values fall outside the search bounds. The current implementation clips that trial into the search range.

Scientific interpretation and suitable reference cohorts require experiment-specific review.

## Validation on 2026-12-03

The full suite completed with 891 passed and four skipped after the process-check fix.
The focused reference and process-check run completed with 35 passed, including the
new Windows regression check added during the full run. Optional-dependency and
platform skips remain explicit in pytest output.
