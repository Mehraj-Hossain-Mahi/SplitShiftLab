# Local build 0.2.0

Version 0.2.0 is a local build. The current runner and new data checks are described in the README. Historical v0.1.x timings belong to the earlier release.

## Install locally

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m splitshiftlab --version
python examples/validate_v020_correctness.py
python examples/demo_v020_preflight.py
```

## Python API

```python
import pandas as pd
from splitshiftlab import ProtocolSpec, preflight_group_protocol, split_from_certificate

df = pd.DataFrame([(f'P{i}', label) for i in range(6)
                   for label in ([0]*5 if i < 3 else [1]*5)],
                  columns=['subject', 'label'])
spec = ProtocolSpec(target='label', group_col='subject', test_size=.5,
                    min_class_support=2)
report = preflight_group_protocol(df, spec, max_class_allocations=2)
if report['status'] == 'feasible':
    split = split_from_certificate(df, spec, report)
    assert split.audit['valid']
    train = df.iloc[split.train_idx]
    validation = df.iloc[split.test_idx]
```

`split_from_certificate` requires a feasible schema 2.0 report and the same dataset and specification. It reconstructs row positions, verifies the fingerprint and protocol, runs the hard-constraint audit, and recomputes recorded counts. It does not authenticate the report author or guarantee protection against malicious alteration. Fingerprints use pandas row hashing, not a cryptographic signature of a canonical serialization. They are not anonymization and may depend on pandas version and dtype inference. Keep the same data loading procedure. The preflight checker is not a general leakage detector; never optimize a protected final test split.

## CLI end-to-end synthetic example

`python examples/demo_v020_preflight.py` produces a synthetic development CSV and full JSON reports in `out/v020_demo/`.

```bash
python -m splitshiftlab preflight --csv out/v020_demo/development.csv --target label --group subject --test-size 0.5 --minimum-class-support 2 --max-class-allocations 1 --output out/limited.json
python -m splitshiftlab preflight --csv out/v020_demo/development.csv --target label --group subject --test-size 0.5 --minimum-class-support 2 --max-class-allocations 2 --output out/feasible.json
python -m splitshiftlab materialize --csv out/v020_demo/development.csv --report out/feasible.json --output out/split.json
```

The example deliberately uses six groups and twenty combinations. With budget 1, the first enumerated allocation fails and the verdict is undetermined; budget 2 reaches a valid witness. The DP witness check is separate. `invalid_input` reports are saved by the CLI, then exit code 2 is returned. Infeasible and undetermined are valid scientific outcomes, not CLI errors.

## Report contract and migration

- `software_version`, `schema_version`, `specification`, `dataset_sha256` (null for invalid/unsupported cases), `status`, `evidence_type`, `certificate`, and `search` identify the decision.
- `search.max_groups`, `max_rows`, `max_class_allocations`: configured caps. `possible_group_allocations` is reported after resource and basic validity checks.
- `search.dp_witness_checks`: class-support checks of the row-DP witness (0 or 1), not DP transitions.
- `search.enumeration_candidates_examined`: logical ordered prefix through the first hit, or all examined candidates if none.
- `search.physical_batch_candidates`: candidates actually included in NumPy batches, including those after an earlier hit in the same batch. Never exceeds the enumeration budget.
- `search.enumeration_complete`: whether every candidate was physically included in a batch. It may be true even on a feasible result; it is not a count of feasible solutions.
- `search.termination_reason`: verified witness, resource cap, budget exhaustion, specific contradiction or invalid/unsupported state.
- With a positive minimum, `class_group_counts` gives the number of distinct groups containing each class after the input caps. A global total below twice the minimum takes priority. Otherwise `INSUFFICIENT_CLASS_GROUPS` identifies classes in `classes_with_insufficient_groups` and ends the search before row DP. Both class screens precede row DP, so the first reason can change when several constraints fail.
- `class_identities`: maps class keys to display text, Python type and representation. Legacy string keys are retained when unambiguous; on collisions use distinct `class:i` keys. Equality follows pandas, so e.g. integer 1 and string '1' are distinct; values pandas considers equal are not separate classes.
- The legacy `class_support_allocations_examined` field is retained for old consumers; it reports the logical enumeration prefix, or 1 if only the DP witness was checked. Use the new `search` fields instead for precise interpretation.
- `invalid_input` replaces the old infeasible misclassification for malformed data. Insufficient total rows remains genuine infeasibility. Invalid API arguments raise exceptions.
- Exact group cardinality is audited for group mode only, not group-temporal mode. Ambiguous serialized group IDs are rejected rather than silently merged.
- Old v0.1.x reports cannot be materialized with the new API. Re-run preflight on the original development data to produce schema 2.0 evidence.

## Modules
`core.py` holds the protocol, four split generators, partition audit, fingerprint and RFF-MMD diagnostic; `protocol_compiler.py` holds preflight and witness reconstruction; `robust_shift.py` implements experimental multi-bandwidth diagnostics; `cli.py` provides demo, run, preflight and materialize; `__init__.py` exposes public entry points. Model-training imports remain lazy.

## Reproducibility
Run the full local study as described in the project README. Keep evidence from 0.1.x, dev0 and rc1 separate. See the mathematical foundations for proofs and resource limits.
