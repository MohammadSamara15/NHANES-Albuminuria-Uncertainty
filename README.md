# NHANES Albuminuria Uncertainty

Research code accompanying the manuscript:

**Coverage targets implicitly set clinical referral thresholds in uncertainty-aware albuminuria screening**

Repository version: 1.0.0

## Overview

This repository contains the original research source
code for an uncertainty-aware machine learning study
of albuminuria screening using NHANES data.

The research workflow includes:

- Data extraction, merging, and harmonization.
- Missing-data and selection-bias assessment.
- Temporal distribution-shift analysis.
- Machine learning model development.
- Probability calibration.
- Marginal and class-conditional conformal prediction.
- Selective prediction and risk-coverage analysis.
- Clinical decision curve analysis.
- SHAP explainability.
- Demographic subgroup and equity analyses.
- Independent temporal validation.
- Complex survey-adjusted statistical inference.
- Matched clinical decision analysis.

## Data availability

Original NHANES data are available from the National
Center for Health Statistics, Centers for Disease
Control and Prevention:

https://wwwn.cdc.gov/nchs/nhanes/

The study uses the following survey periods:

- 2015-2016.
- 2017-March 2020 pre-pandemic.
- 2021-2023.

The associated analytical data repository has the
reserved Zenodo DOI:

https://doi.org/10.5281/zenodo.24984551

Public availability of the DOI has not been verified
during repository preparation.

## Study population

- Harmonized adults: 22,760.
- Analytical cohort: 19,576.
- Independent temporal test cohort: 5,910.
- Common weighted temporal sample: 5,680.

Albuminuria is defined as urinary albumin-to-creatinine
ratio (UACR) >= 30 mg/g.

This cross-sectional outcome should not be interpreted
as a confirmed diagnosis of chronic kidney disease.

## Repository structure

- notebooks/: Cleaned original research notebook.
- analysis/: Individual source-cell exports.
- analysis/source_snapshots/: Original and revised
  SHAP source snapshots.
- environment/: Historical software environment records
  and dependency reconciliation.
- documentation/: Source manifests, execution notes,
  and reproducibility documentation.

The individual cell exports use the .txt extension
because some cells contain Google Colab or IPython
specific syntax. They are not independent executable
Python modules.

## Execution platform

The original research was conducted using Google Colab
and Google Drive.

The original project directory is:

    /content/drive/MyDrive/NHANES_Research

The source code retains this directory structure to
preserve the original implementation.

For execution, use a separate working copy of the
research directory. Some cells create, replace, or
modify intermediate research artifacts.

Do not run the notebook against an irreplaceable copy
of the original research results.

## Dependencies

See requirements.txt and the environment directory.

The requirements file is provisional. Historical
software versions are preserved where available.
A complete original environment lockfile has not
been independently verified.

## Execution instructions

Read documentation/EXECUTION_ORDER.md before running
the notebook.

The notebook contains historical diagnostics and
corrective cells. It should not be executed blindly
using Run All.

The source code is provided in its original research
order. Corrective stages have not been silently
merged into earlier source cells.

## Reproducibility status

Scientific source integrity and repository packaging
have been verified against the saved source audit.

Notebook container changes caused by autosave are
distinguished from changes to scientific source code.

Full end-to-end execution in a clean environment has
not been performed during repository packaging.

Some stages depend on intermediate artifacts, raw
NHANES files, fitted models, and saved checkpoints.
Not all of these artifacts are included in this
code-only repository.

## Intended use

This software is intended for research and methodological
evaluation, not direct clinical diagnosis or clinical
decision-making.

## License

See LICENSE_PENDING.txt.

Public release and final software licensing require
author and institutional approval where applicable.

## Citation

The associated manuscript and dataset DOI should be
cited when using these materials.

Citation metadata should be updated after publication.
