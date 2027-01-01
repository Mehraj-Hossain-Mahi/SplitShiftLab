# Changelog

All notable changes to SplitShiftLab are documented here.

## [0.2.0] - Local build, unpublished

- Retain the tested 0.2.0rc1 algorithm and update package version metadata.
- Add optional real-data verification, including input hashes, certificate checks, solver comparisons and the HAR MMD study.
- Keep benchmarks and raw data outside the distribution.

## [0.2.0rc1] - Development history

- Screen class totals and distinct group counts after input caps and before row DP. A class confined to one indivisible group cannot have positive support on both sides.
- Report affected class keys and group counts. Existing callers should accept the new blocker INSUFFICIENT_CLASS_GROUPS and the change in reason priority for simultaneous contradictions.
- Add 12 test cases and update the former single-group fixtures. A triangle of incompatible pairs now tests bounded versus complete enumeration.
- Include a Windows validation runner and a scaling study with the same 46 configurations as dev0. The updated stress checks require zero enumeration.
- Use SPDX license metadata and setuptools >=77.0.3. The RFF implementation is unchanged.

## [0.2.0.dev0] - Unreleased

- Distinguish invalid input from mathematical infeasibility; preserve insufficient total rows as a contradiction.
- Perform actual bounded enumeration, tracking DP witness checks, logical prefix, physical batch candidates and termination.
- Audit exact validation-group cardinality; preserve distinct serialized class keys and reject ambiguous group IDs.
- Add versioned preflight report and certificate reconstruction API/CLI with fresh constraint audit and count checks.
- Add regression tests, independent synthetic oracle, examples and mathematical documentation.
- Historical v0.1.x evidence is unchanged; real-dataset benchmarks have not been rerun on this candidate.

## [0.1.1] - 2026-10-22

### Added

- Reproducibility documentation covering installation, dataset preparation, experiment execution, and expected results.
- Independent exhaustive feasibility verification for UCI HAR and MHEALTH.
- Archived machine-readable scientific evidence and dataset provenance metadata.
- Previous-versus-optimized solver benchmark reports from the original and fresh Python environments.
- Reproducible scikit-learn GroupShuffleSplit and StratifiedGroupKFold baseline experiments.
- Documentation-based functional comparison with DataSAIL.
- Research environment metadata and dataset source attribution.

### Improved

- Installation and reproducibility instructions in the main README.
- Worked examples and research experiment documentation.
- Portable benchmark reports using repository-relative source paths.
- Verification scripts referencing archived reproducibility evidence.

### Validation

- 52 automated tests passed in the tested environments.
- Independent UCI HAR audit confirmed maximum feasible minimum class support of 322 across 54,264 group allocations.
- Independent MHEALTH audit confirmed maximum feasible minimum class support of 3,174 across 120 group allocations.
- Original and fresh-environment paired benchmarks confirmed solver-result agreement.
- Research evidence integrity and consistency checks passed.

### Notes

- This release focuses on reproducibility and research documentation.
- No general superiority over other splitting software is claimed.
- Raw benchmark datasets are not bundled with the software.
- Experimental environment records retain the software version used during the original evaluations.


## [0.1.0] - 2026-10-22

### Added

- Python API and command-line interface.
- Random, group, temporal, and group-temporal splitting.
- Partition auditing and constraint validation.
- Group-disjoint feasibility preflight with certificates.
- Minimum row-count and per-class support constraints.
- Feasible, infeasible, and undetermined preflight outcomes.
- Development-set distribution-shift diagnostics.
- Reproducible JSON reports and dataset fingerprints.
- UCI HAR and MHEALTH research examples.
- Automated tests and GitHub Actions CI.
- Python wheel and source distribution packaging.
- Software citation metadata using CITATION.cff.

### Validation

- 52 automated tests passed on GitHub Actions.
- Independent feasibility boundary checks on UCI HAR.
- Additional feasibility checks on MHEALTH.
- Wheel installation verified in a separate environment.
- Package metadata and source distribution contents checked.

### Limitations

- Research prototype, not a production-ready platform.
- Feasibility preflight currently supports group mode.
- Shift-stress diagnostics are exploratory and development-only.
- No comprehensive semantic leakage detection.
- No guaranteed improvement in predictive performance.
- No graphical user interface in this release.
- Additional datasets and independent evaluations are needed.
