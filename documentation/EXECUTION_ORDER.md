# Execution order

The cleaned notebook preserves all 56 original research
code cells in their original order.

SOURCE_CELL_MANIFEST.csv provides the exact notebook
index, source hash, and corresponding source export.

## Important

The notebook is an archival research implementation,
not yet a fully refactored one-command pipeline.

Do not use Run All without reviewing the following
historical correction sequences.

## Data preparation

Cells 1-9 prepare the research directory, raw survey
files, codebooks, harmonized variables, and cohorts.

The ZIP-extension repair is a historical setup utility.
Run it only when duplicate ZIP extensions exist.

The original raw NHANES files must be available in
the expected project directory.

Cell 7A.1 repairs the codebook extraction.

## Model development and calibration

Cells 10-19 conduct exploratory analysis, assess
temporal shift, develop models, evaluate survey
weighting, and perform probability calibration.

## Uncertainty quantification

Cells 20-22 conduct conformal prediction, selective
prediction, matched comparisons, and decision analysis.

## SHAP correction sequence

The notebook includes historical SHAP implementation,
diagnostic, and native-precision correction cells.

The original and corrected SHAP source snapshots
are preserved under analysis/source_snapshots/.

The original Cell 23 can fail at its numerical
precision validation. Later correction cells may
depend on variables or source artifacts produced
during the earlier execution.

The corrected implementation should be reviewed
before attempting a fresh execution.

## Protocol lock

Cell 26 and Cell 26B establish the research protocol
and temporal-test authorization.

Do not modify frozen artifacts or refit models,
calibrators, or conformal thresholds using temporal
test data.

## Temporal survey-weight verification

The original Cell 27A is followed by:

- Cell 27A.1: independent verification of near-zero
  survey-weight values.
- Cell 27A.2: final survey-weight correction and
  temporal cohort authorization.

These corrections are retained in their original order.

## Temporal evaluation and inference

Cells 27B-27L include frozen predictions, temporal
evaluation, conformal prediction, clinical utility,
fairness, SHAP, survey-adjusted statistical inference,
results consolidation, and independent bootstrap audits.

The survey bootstrap is computationally intensive.

## Matched clinical decision analysis

Cell 28 includes historical numerical-bound validation
issues. Cell 28A and the subsequent corrected final
validation cell are preserved.

These cells may depend on the state created by Cell 28.

## Extended demographic equity analysis

Cell 29 contains the extended equity analysis.

Proposed Cells 29A and 30 were not identified in the
original research notebook. Their absence must be
reconciled with the final manuscript before claiming
complete computational reproducibility.

## Publication packaging

Cell 31 and Cell 32A are preserved separately when
identified in the audited notebook.

They are not required scientific analysis stages.

## Execution status

Repository preparation does not rerun the scientific
workflow or establish successful clean-environment
execution.
