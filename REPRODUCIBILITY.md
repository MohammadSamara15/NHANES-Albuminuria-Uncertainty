# Reproducibility statement

## Verified during packaging

- Original research source cells preserved.
- Research source hashes checked against Cell 32A.
- Notebook outputs removed.
- Original execution order retained.
- SHAP source snapshots preserved.
- Historical software environment records preserved.
- Dataset archive SHA-256 verified.
- Repository file checksums generated.

## Source integrity and notebook autosave

The notebook container may change when Google Colab
automatically saves execution outputs or metadata.

Scientific source integrity is therefore verified
using the original source text and SHA-256 hash of
each research cell at its original notebook position.

A changed scientific source hash causes packaging
to terminate.

Research source fingerprint:

24902ebf443b51ab20ff03e2f5f7724bcc231e11e845cacb06ab008950d630b8

## Not verified during packaging

- Full clean-environment execution.
- Exact original training environment for every stage.
- Availability of all intermediate artifacts to
  external researchers.
- Independent reproduction of all manuscript results.
- Final public release and licensing approval.

## Dataset

Reserved Zenodo DOI: 10.5281/zenodo.24984551

Dataset archive SHA-256:

583b977d8bbc67b9c83f4f74dda84a05f8bcadefdfbe9c9a35643d73ac6b1d42

The dataset archive is distributed separately and is
not included in this code repository.

## Research source integrity

The scientific source code has not been rewritten
during repository packaging.

The cleaned notebook differs from the original
notebook in its introductory documentation,
metadata, removed outputs, and exclusion of
publication-support cells.

Individual source exports preserve the original
research code text.

## Historical corrections

Historical diagnostic and correction cells are
retained to preserve the research implementation.

This repository should not be described as a
validated one-command reproducibility pipeline
until the complete execution sequence has been
independently tested.
