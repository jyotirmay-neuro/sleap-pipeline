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

- Validate coupling measures against annotated following events and appropriate time-shift controls.
- Review tracking quality on the completed recordings, including identity swaps and duplicate tracks.



Scientific interpretation and suitable reference cohorts require experiment-specific review.

## Validation on 2026-12-03

The full suite completed with 891 passed and four skipped after the process-check fix.
The focused reference and process-check run completed with 35 passed, including the
new Windows regression check added during the full run. Optional-dependency and
platform skips remain explicit in pytest output.

## Completed on 2026-12-04

- Preserve the actual current configuration as tuner baseline, including settings outside search bounds and single-trial runs.
- Reconcile the shipped configuration template with built-in defaults and add an equality regression test.
- Validate Optuna 5.1.0 and pyspi 3.0.1 in an isolated environment.
- Verify pyspi matrix direction using a generated one-way VAR signal.
- Verify native coupling against time-shift controls on generated trajectories.
- Recognize pyspi 3 conditional Granger identifiers in the directed-statistic summary.
- Require pyspi 3 or newer for the optional coupling extra.

The optional-library suite passed 14 tests. Two additional direction and time-shift tests passed.
Generated-signal validation complements the remaining annotated-recording review.
