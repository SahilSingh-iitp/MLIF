# MLIF checkpoint governance

## Selection

Open the sidebar **Checkpoint** control before entering a participant. The default remains **demo**. Choose **bounded** for demonstrations of the corrected synthetic pipeline. Switching invalidates active estimates and clears the synthetic workspace. Save any draft first. Saved participants remain in SQLite. Open the record again and explicitly run analysis. A saved result is hidden if its artifact fingerprint or recorded manifest no longer matches. The selected name, architecture and source designation appear above the workspace. Expand **Checkpoint metadata** to inspect training configuration, evaluation and provenance. The selected synthetic folder supplies its own demo CSV.

| Checkpoint | Training source | Training participants | Protocol | Weighted F1 | Sensitivity | Date estimate UTC |
|---|---|---:|---|---:|---:|---|
| demo | Original synthetic generator | 144 | Original tree stacking | .8298 | .60 | 2026-12-27 |
| audited | Same original simulation | 144 | Grouped cross-fitting and eligible-row normalization | .8370 | .40 | 2026-12-27 |
| bounded | Range-corrected simulation | 144 | Grouped cross-fitting and eligible-row normalization | .8707 | .60 | 2026-12-27 |

All three used MLIF-272-BiLSTM-v1, 12 epochs and 48 calibration and 48 test participants. These are historical joint-task metrics on simulations. The recommendation follows the corrected generation and training protocol. It does not establish clinical validity or superiority on a target population. The historical files lacked recorded training timestamps. Their dates are UTC file modification estimates only. Historical configuration was recovered from code and Phase 3 audit evidence. Original weights, trees, normalization, CSV and evaluation files are unchanged.

## Identity and compatibility

Each checkpoint folder has a manifest.json. It includes a schema version, feature order, explicit endpoint, architecture, source, configuration, training date and basis, participant count, test metrics, provenance and SHA-256 file digests. Startup checks the manifest checksum, identity, report consistency, feature order and files. An invalid selection stops inference. There is no automatic fallback. Historical analyses without a manifest identity retain the Phase 2 artifact comparison.

The checksum detects accidental changes. It is not a digital signature. Restrict write access and maintain a trusted copy of the manifest outside the model directory. Only load authorized local artifacts. Do not publish real-data checkpoints or manifests without review. Even hashed IDs and aggregate results can be sensitive.

To select another registered checkpoint, set MLIF_MODEL to its folder before launch. This explicit setting becomes the startup selection and the three built-ins stay selectable. The folder basename must match the manifest identity. Use a new directory per run. Existing nonempty paths are refused. To restore the normal default, remove the environment setting.

```powershell
$env:MLIF_MODEL = "models/run-001"
.venv/Scripts/python.exe -m streamlit run app/main.py --server.address 127.0.0.1
```

## Release policy

Record a dataset release, approved use, endpoint definition, split and thresholds before evaluating. Review source mappings and missingness. Save the full manifest, logs, calibration report and environment with the weights. Review transportability, limitations and subgroup results before promoting a candidate. A real-data designation describes provenance only. No clinical approval is implied.

[Prediction targets](PREDICTION_TARGETS.md) · [Data integration](DATA_INTEGRATION.md) · [Reproduction](REPRODUCIBILITY.md)

