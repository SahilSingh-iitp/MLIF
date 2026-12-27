# MLIF Phase 3 scientific audit

**Decision: suitable for software experiments. Evidence is insufficient for clinical prediction, transportability or claims of four-modality superiority.** The saved model performs actual learned inference. Predictions and reported synthetic performance are reproducible. The label mechanism, sparse test support and calibration limitations prevent stronger conclusions.

## Results at a glance

All experiments used 240 simulated people split into 144 training, 48 calibration and 48 test participants. The original model and two separately trained corrected models are retained. The same test identities were used throughout. The corrected historical run isolates the protocol changes from the generator changes.

| Experiment | Weighted F1 | Conversion AUROC | Sensitivity | Specificity | Set coverage | Mean classes per set |
|---|---:|---:|---:|---:|---:|---:|
| Phase 2 rerun | .830 | .913 | 6/10 | 20/23 | 48/48 | 1.354 |
| Phase 3 on original simulation | .837 | .870 | 4/10 | 22/23 | 48/48 | 1.438 |
| Phase 3 on bounded simulation | .871 | .870 | 6/10 | 21/23 | 47/48 | 1.438 |

The bounded run missed four converters and gave 20 participants multi-class sets. Its independently trained behavior model achieved .904 conversion AUROC but only .440 weighted F1. Removing imaging increased fusion F1 to .914. There is no basis to recommend a winning model from these experiments alone.

## Findings by severity

| Severity | Finding | Disposition |
|---|---|---|
| Critical | Synthetic stratum drives both outcomes and predictors. ID encodes group and event schedule. | IDs excluded from model features. Structural simulation dependence remains. No external validation. |
| Critical | Stable is a current CDR state. Converter is a future observed CDR event among MCI visits. No independent diagnosis is available. | Documented mixed target. Preserve existing label semantics pending endpoint review. |
| Critical | Tree outputs fed to fusion were in-sample, allowing training-label memorization across repeated genotypes. | Corrected by participant-grouped cross-fitting, with a final training-only inference tree. |
| Moderate | Training normalization included 149 post-event rows. | Corrected to unique observed training-prefix rows. No evidence of test normalization leakage. |
| Moderate | Historical generator violated score, proportion and combined allele-count limits. | New bounded default. Historical benchmark explicitly retained. Bounds alone do not establish realism. |
| Moderate | Extra right padding broke the mask after LSTM unpacking. | Fixed length restoration and added regression coverage. |
| Moderate | Different random masks confounded ablations. Clinical eligibility, missingness and time treatment differ across branches. | Paired test draws. Remaining support and irregular-time limitations documented. |
| Moderate | High top-class confidence, head-only stochasticity, small calibration set and unvalidated abstention threshold. | Report coverage, set sizes, ECE and acceptance separately. External assessment remains necessary. |
| Moderate | Only ten test converters. Repeated test inspection and one training seed. | Report counts and seed sensitivity. Use new locked validation before selection. |
| Minor | ID whitespace and substitution of a later visit for a censored landmark could affect cohort membership. | Trim IDs, reject blanks and require the first scheduled landmark. |
| Minor | Nested diagnostic fields could affect the baseline results table. | Restrict the existing display to its four original scalar columns. No UI redesign. |

## Evidence and implementation

- [Architecture audit](audit/ARCHITECTURE.md) covers the 86 input channels, 128 + 32 + 64 + 48 fusion, recurrent history probes, masking, scan limitations and behavioral streams.
- [Data leakage audit](audit/LEAKAGE.md) covers label generation, timing, participant splits, normalization and grouped tree fitting.
- [Evaluation report](audit/EVALUATION.md) includes class-wise AUROC, confusion matrices, reliability diagrams, calibration, all modality combinations and standalone baselines.
- [Original reproduction](audit/reproduction.json), [corrected historical run](models/audited/report.json), [bounded run](models/bounded/report.json) and [software versions and checks](audit/bounded/diagnostics.json).
- [Test output](audit/tests.txt). All 22 pre-existing tests were retained. Eleven additional tests cover partition integrity, grouped cross-fitting, future changes, missing versus measured zero, encoder widths and extra padding, drift and irregular intervals, active 50-draw dropout, finite-sample conformal rank, landmark censoring, blank IDs and generator bounds.

No neural layer, parameter dimension, feature order or checkpoint format was changed. The original models/demo checkpoint remains the default. Existing stored research results were not migrated. Training changes are in run.py, data_pipeline loader and validation, trajectory_encoder unpacking and evaluation utilities. scientific_audit.py regenerates the diagnostics for both corrected checkpoints. Models/audited reuses the original data generator. Models/bounded uses the new default generator. Both are synthetic.

## Reproduction from the project root

Use the installed environment. The training commands overwrite only the named Phase 3 artifact folders. The last two commands suffice for verifying the bundled checkpoints.

```powershell
.venv/Scripts/python.exe run.py --legacy-simulation --compare --out models/audited
.venv/Scripts/python.exe run.py --compare --out models/bounded
.venv/Scripts/python.exe scientific_audit.py
.venv/Scripts/python.exe -m pytest -q
```

To reproduce Phase 2 itself, run the archived Phase 2 code in a separate directory with run.py --compare --out models/reproduction. The legacy simulation switch on Phase 3 restores only the historical data generator. It does not reintroduce the original training defects.

Before any clinical investigation, define a consistent prospective endpoint, verify visit and feature availability at the decision date, audit duplicate participants across sites, prespecify comparators and selection rules, and reserve separate real calibration and test cohorts. Evaluate subgroup uncertainty, censoring, missingness and abstention before interpreting model performance.
