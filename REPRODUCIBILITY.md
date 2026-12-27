# Reproducing Phase 4

Use the project root and the existing Windows virtual environment. Model registration is independent of the Streamlit workspace. Historical runs retain their original reports. Use separate output directories for all new runs.

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe run.py --compare --out models/repeat-001
.venv/Scripts/python.exe run.py --compare --out models/repeat-002
Get-FileHash models/repeat-001/report.json,models/repeat-002/report.json
```

Use --legacy-simulation with a new --out for the historical unbounded generator and corrected training. That option does not restore the original Phase 2 stacking bug. To verify the Phase 3 checkpoints and figures use .venv/Scripts/python.exe scientific_audit.py. Historical benchmark commands that overwrite existing checkpoint directories are superseded by the new directory requirement.

## Fixed settings

Training protocol configuration 4.0 retains the Phase 3 architecture. The synthetic generator seed is 19. Participant splitting, epoch permutation and neural initialization use 7. GroupKFold uses five deterministic participant folds, the tree uses seed 3, optional standalone baselines use 80–83, paired ablations and frozen evaluation use 707, and interactive inference uses 77. The calibration draws use the seeded training RNG after optimization. Preserve training row order, participant namespace, endpoint, raw bytes, mapping, preprocessing, release, device and dependency versions.

New runs write the following artifacts.

- model.pt, tree.json, stats.npz and report.json hold the model, training-only preprocessing and evaluation.
- training.jsonl records mean optimization loss per epoch of fusion training. The optional standalone baseline scores are reported separately.
- manifest.json stores training start and completion UTC, configuration, feature order, software versions, source-code fingerprints, canonical dataset and split fingerprints, model file hashes, dataset type, evaluation metrics and provenance. Mapped inputs also record the raw and processed file hashes and release mapping. Participant digests for development exclusion are sensitive. Synthetic runs include demo.csv.
- report.json includes the calibration and test counts, historical joint scores, target_calibration, target_test and modality ablations. Calibration-set results are descriptive and cannot serve as independent validation.

The code accepts a managed CSV plus its provenance, or a declared unmanaged CSV. Keep the raw and processed copies read-only under appropriate controls. The model manifest stores fingerprints and does not recreate a missing input. To reproduce a managed training run use the same input bytes and mapping, flags, epochs and code in a new output folder. Match the dataset, split and evaluation reports before comparing checkpoints. Do not compare whole manifests byte-for-byte because names, timestamps and some artifact serialization can differ.

## Verification performed

Two one-epoch CPU smoke runs using the bounded simulator produced identical evaluation report hashes and identical training log hashes. These are software checks only.

| File | SHA-256 for both runs |
|---|---|
| report.json | 2BBC42410BFF7A949937C64F769A65B9DBA95D0C6340EF41364C7C9955B9920F |
| training.jsonl | 49598C79F4A31A915A8CAC6706BF0949105CD5A6612660AA57A7F2D4ED1884F7 |

This does not guarantee bitwise identity across platforms, BLAS libraries, thread configurations, package versions or hardware. Historical manifests are retrospective. Missing historical timestamps and historical per-epoch logs were not reconstructed. No authorized external cohort was evaluated.
