# Architecture and inference audit

**Scope.** The Phase 2 Desktop sources, tests, model files and demo CSV matched the working copy. The audit traced the training CLI, event and PRS preparation, intake, record storage, analysis, exports, six results pages and tests. No participant database was needed. Audit probes used only generated records. No layer, width, learned parameter format or feature order was changed.

## Tabular contract

The feature order comes from src/utils/config.py. The preprocessor selects the 35 named fields explicitly. It standardizes with training statistics and clips finite standardized feature values to ±8. Observed indicators distinguish a measured training mean from a missing value filled with zero for tensor operations. There is no trained imputation model. The final scalar is elapsed months.

| Branch | Inputs and processing | Encoded width |
|---|---|---:|
| Imaging | Six regional fields (hippocampus, thickness, DMN, FDG, amyloid and tau PET), six annualized changes between successive observed values and twelve masks. A linear projection handles summaries. | 24 → 128 |
| Genomics | ε4 and ε2 counts, standardized PRS and rare burden, four masks and three XGBoost class probabilities. Two linear layers with GELU. | 11 → 32 |
| Clinical | Twelve fields including age, four plasma markers, MMSE, MoCA, ADAS, HbA1c, both pressures and BMI. Twelve masks, four-head rotary attention using month, layer normalization and feed-forward residual. | 24 → 64 |
| Behavior | Thirteen signed deviations and masks, kernel-3 and kernel-1 temporal convolutions. | 26 → 48 |

The actual synthetic landmark batch had shape **48 × 3 × 86**. Concatenation produced **48 × 3 × 272**. The bidirectional LSTM has 48 units per direction. Learned softmax attention pools valid visits into **48 × 96**. The linear classifier gives three logits per draw. The test suite checks masks, padding, history dependence and output dimensions. The audit reloaded model.pt, tree.json and stats.npz and matched the test metrics exactly. This is learned inference.

All four branches accept appropriately harmonized numeric features. The checkpoints here depend entirely on simulations. No cross-site unit transformation, ancestry adjustment beyond supplied PRS standardization, speech transcription, raw actigraphy extraction or real cohort validation was demonstrated. The input utility aggregates already segmented events. A supplied reference panel is required for PRS generation. Carrier-only annotations, absolute cadence, generic fragmentation and brain volume have no matching trained input column.

The optional compact 3D ResNet-18 uses two channels, a registered array and its difference from the first available scan. Its output adds to imaging features. Existing tests check 32³ tensors and gradients. No training volumes were supplied, so the stored volume weights have no demonstrated predictive use. Summary feature inference bypasses that backbone. No raw MRI validity follows from its shape tests.

## Missing data and time

A branch with no valid fields at a visit is multiplied by zero after projection. This suppresses biases and all-missing tree probabilities. Explicit modality exclusion zeros the complete branch. A missing field within a present branch is still visible through its mask. Temporal processing can learn associations with missingness or visit frequency. A fully empty timestep inside a history can affect recurrent state. A zero vector therefore does not establish invariance to deleting the visit.

The app excludes unsupported cutoffs and omits predictions for earlier unsupported prefixes. The evaluation CLI uses all fixed landmarks, including ablations with no observations in a retained branch. Such rows can yield bias-only output. Stress-test scores should not be interpreted as supported individual predictions. Age alone does not qualify a clinical modality in the UI. Once selected, the trained encoder can still consume age on visits with no other clinical data.

The pipeline sorts visits and constructs each prefix before bidirectional attention, convolution and recurrence. Interior positions can see later observations within that prefix. Only the pooled final prefix output is used. A single full-history pass cannot safely provide historical predictions. Training and application code generate separate prefixes. In the historical Phase 3 checkpoint, zeroing the six initial imaging values and their velocities changed pooled state by more than 1e-6 for 31/48 examples. Increasing the second month by two in the encoded input changed 48/48. This tests sensitivity to inputs, not a causal effect or useful temporal discrimination. Month enters clinical rotary attention and imaging velocity. The LSTM and behavior convolution otherwise use order, not elapsed time. The padding fix specifies total_length when unpacking so extra right-padding cannot break attention.

## Drift audit

Gait uses speed, step CV, cadence CV and asymmetry. Sleep uses WASO, efficiency and REM exits. Speech uses pause ratio, articulation and lexical diversity. Digital uses response latency, symbol-digit and trail times. Each feature requires both first scheduled visits and a subsequent finite value. No skipping ahead to backfill baseline. Baseline SD is population SD with ddof 0. Zero variance and missing pairs give no z-score. A zero mean prevents percentage change. The descriptive view uses the raw z-score. The neural path floors positive SD at 10% of training SD before clipping. This difference is intentional for checkpoint compatibility. With two observations, scale estimates are unstable. Drift is a standardized level change, not an interval-adjusted rate. Irregular visits do not trigger interpolation.

## Interpretation limits

Feature deletion repeats preprocessing and can alter both measurements and missingness. Modality removal uses paired stochastic masks. Attention, deletion sensitivity and model outputs have no causal interpretation. The saved demo remains the original model. New checkpoints are isolated in separate directories.
