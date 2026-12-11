# Pipeline backlog

## Completed in this pass

- Implement circadian activity bins, rest bouts and a fixed-period rhythm estimate.
- Implement rotarod detection-loss candidates and rolling position stability.
- Implement a weighted anxiety composite with explicit reference statistics.
- Expose callable imports and examples in the reference-script registry.
- Add known-answer regression checks for all three analyses.
- Fix Windows process-liveness checks in the toolkit and workflow runner.

## Remaining

- Exercise full DIPLOMAT interact re-tracking and correction on long recordings. The default toolkit tweak workflow passed the real-recording round trip below.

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

## Correction GUI validation completed on 2026-12-10

Tested the installed toolkit on the SSH machine using a copy of 240 shortened
frames from the existing 11214 recording, covering 328 original frames.

- Opened the actual tweak editor and saved an unchanged file.
- Moved the A4 head point with simulated mouse input and confirmed the save dialog.
- Reopened the editor and checked that the edited coordinates were retained.
- Regenerated full-length tracks, metrics, ten figures and the per-video notebook.
- Verified that shortened frame 20 maps to original frame 27 and retains the edit.
- Repeated regeneration and verified identical metric output.
- Used a temporary virtual display because the desktop session was locked.
- Fixed a frame-count mismatch exposed by this test. New SLP files record the
  track timeline length, and legacy shortened files use the frame remap.
- The SSH regression suite passed 791 tests with two skipped.

This exercised the default tweak editor on a short real-data excerpt.
Full interact re-tracking and whole-session GUI performance remain open.
Screenshots and the machine-readable acceptance report are retained locally in
artifacts/validation/20261210-correction-gui and on the SSH machine in
~/pipeline-validation/correction-gui-20261210.
