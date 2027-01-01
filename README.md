# SplitShiftLab 0.2.0

SplitShiftLab checks whether a development dataset can be divided into training and validation sets with disjoint groups, fixed validation group count, minimum row counts and optional support for every observed class on each side. A feasible result contains a reconstructible witness. An infeasible result reports a necessary-condition contradiction or an exact exclusion. An undetermined result leaves the question open. Invalid inputs and unsupported modes have separate statuses.

This local build has no new DOI or public release. The license is MIT. The package requires Python 3.10 or later. The example Windows commands use Python 3.14. Run from a new directory containing this README and pyproject.toml.

## Try the software

Install the project from source in a virtual environment.

```bash
python -m pip install -e ".[test]"
python -m splitshiftlab --version
python examples/demo_v020_preflight.py
```

The demo writes a synthetic CSV, reports at four budgets, a verified split and an infeasibility example to out/v020_demo. In PowerShell, replace python with the path to your environment's python.exe if needed.

```python
import pandas as pd
from splitshiftlab import ProtocolSpec, preflight_group_protocol, split_from_certificate

df = pd.DataFrame({"subject": [0,0,1,1,2,2,3,3], "label": [0,1]*4})
protocol = ProtocolSpec(target="label", group_col="subject", test_size=0.5,
                        min_class_support=2)
report = preflight_group_protocol(df, protocol)
print(report["status"], report["search"]["termination_reason"])
if report["status"] == "feasible":
    split = split_from_certificate(df, protocol, report)
    train, validation = df.iloc[split.train_idx], df.iloc[split.test_idx]
    assert set(train.subject).isdisjoint(validation.subject)
```

The group fraction determines the ceiling of the number of validation groups. Row proportions can differ. Resource limits default to 60 groups, 200,000 rows and 250,000 enumerated combinations. The separate row-DP witness check does not consume this budget. The limits do not bound wall time or memory. The procedure audits the declared constraints only.

## One-command verification on Windows

The standard runner creates a local .venv, installs dependencies using pip, and saves a timestamped ZIP under out/. Use an empty extraction folder. A network connection to the Python package index is needed for installation. No study data is uploaded. The short check uses 100 artificial cases and four scaling configurations.

```powershell
py -3.14 .\\verify_v020.py --quick
```

For full software tests, the 10,000-case oracle, 46 scaling configurations and the synthetic MMD check, omit --quick. To also run all real-data checks with the two prepared development files, use the following command.

```powershell
py -3.14 .\\verify_v020.py --real
```

By default the runner looks under the user's Downloads folder in SplitShiftLab_v0.1.0_Prototype/splitshiftlab_mvp/out for uci_har/uci_har_official_train.csv and mhealth/mhealth_all_subjects.csv. You can specify both locations explicitly.

```bash
python verify_v020.py --real --har /path/to/uci_har_official_train.csv --mh /path/to/mhealth_all_subjects.csv
```

Use --current-env to skip installation in an environment with the project dependencies, pytest, pytest-cov, psutil and, for the real-data comparison, SciPy and ortools==9.15.6755. This mode runs the source in src and reports installed distributions separately. The normal runner installs the project in editable mode. Real-data verification requires the exact original CSV hashes in reproducibility/dataset_provenance.json. See docs/REPRODUCE.md. Review generated evidence before sharing. It includes split indices, group identifiers and recorded environment details.

## Documentation

- [Python and CLI workflows, report fields and implementation](docs/V020_DEVELOPMENT.md)
- [Necessary conditions, proofs, complexity and equivalent finite-domain models](docs/MATHEMATICAL_FOUNDATIONS.md)
- [Dataset preparation and comparison design](docs/REPRODUCE.md)
- [Version history](CHANGELOG.md)

Earlier files in reproducibility/evidence and the historical runbook belong to v0.1.x. Use the outputs of the present runner for version-specific measurements. The release archive excludes study data. Keep the official HAR test records separate. The optional MMD analysis searches for high distribution shift on development data and does not measure model accuracy.
