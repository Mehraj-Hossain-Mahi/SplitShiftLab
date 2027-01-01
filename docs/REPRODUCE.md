# Development-data validation

## Inputs and provenance

The studies use the original UCI Human Activity Recognition Using Smartphones (HAR) training partition and the prepared MHEALTH dataset with background label 0 retained. See [dataset sources](../reproducibility/DATASETS.md) and [recorded hashes](../reproducibility/dataset_provenance.json). Do not pass a final test set. No classifier is trained during validation. The hashes identify file bytes including line endings and CSV formatting.

To generate the original training export, download the [official HAR archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip). From the project root, run the following in a prepared environment. Use a new output path.

```bash
python examples/prepare_har_train_only.py /path/to/har.zip . uci_har_official_train.csv
```

The helper opens only X_train, y_train and subject_train in the nested archive and checks their hashes before using the project's transformation. MHEALTH uses the original prepared export. The historical preparation example is examples/prepare_mhealth.py. Retain the background rows and the same row order and column names. Exact CSV reconstruction can depend on pandas, numeric formatting and line endings. The study runner stops on a digest mismatch.

## Six decision checks

| Data | Validation groups | Minimum per class | Setting | Expected result |
|---|---:|---:|---|---|
| HAR | 6 of 21 | 322 | One enumerated allocation | Undetermined |
| HAR | 6 of 21 | 322 | Default | Feasible |
| HAR | 6 of 21 | 323 | Default | Infeasible |
| MHEALTH | 3 of 10 | 3,174 | Default row cap | Undetermined |
| MHEALTH | 3 of 10 | 3,174 | Row cap 1,300,000 | Feasible |
| MHEALTH | 3 of 10 | 3,175 | Row cap 1,300,000 | Infeasible |

The boundary script reads the full CSV. It reconstructs each feasible report, checks all row indices, verifies subject separation and recomputes class counts. The oracle enumerates 54,264 and 120 candidate allocations respectively. The validation protocol fixes group count, with two or more rows on each side. MHEALTH has 1,215,745 rows, exceeding the default row cap.

## Comparative timing

The comparison independently enumerates admissible allocations from group-by-class counts. It compares SplitShiftLab, SciPy MILP with HiGHS, and OR-Tools CP-SAT at both boundaries. Each solver has one warmup and five measured calls per setting, in seeded order. Only subject and label are loaded into the timed workflow. Reading CSVs, interpreter startup, computing the exhaustive reference and externally verifying witnesses are outside pipeline time. Preflight includes its internal audit and fingerprinting. The external solver pipelines include model construction and solving. Compare these as end-to-end workflows, not isolated algorithm timings. The repetitions describe timing variability on fixed inputs.

## MMD

The separate HAR study uses all 561 standardized features and a support minimum of 20 per class per side. It evaluates all 54,264 subject allocations using biased squared RBF MMD, including self-pairs, with gamma 1/1122. Random Fourier features use 64, 256 and 1,024 components, each at seeds 42, 101, 202, 303 and 404. All standardization is restricted to the development pool for this descriptive diagnostic. The public API check uses eight sampled candidates. The full ranking experiment uses a fixed exhaustive pool, so its top-1 hit rate describes the approximation on that pool only.
