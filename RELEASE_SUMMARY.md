# MLIF Research Prototype v1.0

## Release scope

This release extends the existing Desktop project in place. Git history remains at e954ae4. All three checkpoints, their manifests and original metrics remain unchanged. The release ZIP excludes the local Git database, private records, environments, working files and caches. The project directory on Desktop retains the existing repository. The packaged CSV datasets are the three historical simulations and aggregate audit tables only.

## Launch and verify

From PowerShell on the configured workstation:

~~~powershell
Set-Location "$HOME\Desktop\MLIF"
.venv/Scripts/python.exe -m streamlit run app/main.py --server.address 127.0.0.1
~~~

Alternatively double-click Launch MLIF.cmd. The local release server was checked on port 8531. A fresh manual launch normally uses port 8501. Use the address printed in the terminal.

~~~powershell
.venv/Scripts/python.exe -m pytest -v --tb=short
.venv/Scripts/python.exe lab.py
~~~

For a new installation see README.md. Top-level dependency versions match the installed environment. A fresh installation on another machine was not tested.

## Integration

The welcome screen provides four entry points. The research workspace preserves six-step intake, visit editing, missing-data review, explicit inference, local persistence, the original results views and downloads. Research Reports exports observations with units and dates, missing inputs, four drift streams, checkpoint identity, current and conditional estimates, joint uncertainty and removal sensitivity. The separate laboratory displays aggregate synthetic results only. The sidebar exposes checkpoint details, experiments and information pages. A model change invalidates current estimates and keeps saved research observations.

The 128-channel imaging projection and optional 3D ResNet-18, 32-channel XGBoost-assisted genomic encoder, 64-channel temporal clinical module and 48-channel behavioral convolution feed the same 272-dimensional BiLSTM with attention. The independent batch yielded 146 × 3 × 86 inputs, 146 × 3 × 272 fused representations and 146 × 96 pooled features. No network redesign or replacement predictions. Fifty dropout draws and the saved conformal threshold drive joint uncertainty.

## Files

Added lab.py, app/laboratory.py, src/evaluation/laboratory.py, src/reporting.py, adni_align.py, tests/test_release.py and aggregate experiments/{demo,audited,bounded}.json. Added PHASE4.md, EXPERIMENTAL_VALIDATION.md, SCIENTIFIC_LIMITATIONS.md, this summary and the test record.

Updated app/main.py, app/workspace.py, app/intake.py, app/pages/06_Explain.py, src/records.py, .gitignore, requirements.txt, Launch MLIF.cmd, README.md, GUIDE.md, DATA_INTEGRATION.md, MODEL_GOVERNANCE.md and PREDICTION_TARGETS.md.

## Findings and limits

The original 48 tests were retained. Five release tests exercise generation, perturbations, comparisons, upload restrictions, source alignment and the end-to-end Streamlit workflow. The latter saves three irregular visits in a temporary database, selects bounded, runs inference, inspects the generated report, reopens the record and runs a separate synthetic validation. Streamlit AppTest covers widgets and report construction. It does not verify a browser's native file-save dialog.

The three frozen checkpoints scored .532, .478 and .536 weighted F1 on the independent synthetic design in demo, audited and bounded order. Bounded identified 14 of 49 converters. Its 83.6% set coverage fell below the nominal 95% target. These results do not establish real-world performance. See [the lab report](EXPERIMENTAL_VALIDATION.md) and [limitations](SCIENTIFIC_LIMITATIONS.md).

Further work requires authorized data access, study-specific mapping review, validated temporal alignment, adjudicated conversion labels, calibration and external evaluation on independent participants. The ADNI utility supports exact date joins of approved CSV fields. It does not resolve undocumented identifiers, units or unmatched dates automatically. No actual ADNI participant records were accessed. Local SQLite is unencrypted. Loopback binding and Git exclusions are prototype safeguards only.

Installed verification completed with 53 passed, zero failures in 76.65 seconds. See [full test output](TEST_REPORT.txt).
