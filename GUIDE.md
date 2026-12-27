# MLIF research prototype

For the participant workflow see [Phase 2 reference](PHASE2.md). Start a new participant, continue a saved analysis or explicitly open the synthetic demonstration. Choose **Check modalities** and then **Run MLIF Analysis** to calculate predictions. The research CSV template is under **Participants**. It uses dated visits for one participant. The CLI training format below uses elapsed months and multiple participants.

Double-click **Launch MLIF.cmd** on Windows. The launcher uses the project environment or the existing Desktop MLIF environment. The dashboard runs locally. Stop it with Ctrl+C in the launcher window.

For a fresh installation use Python 3.11 with the commands below from the project directory.

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q

.venv/Scripts/python.exe -m streamlit run app/main.py --server.address 127.0.0.1
```

The included demo checkpoint was trained with 240 simulated participants. Use the sidebar to choose a visit, edit the latest measurements or remove modalities. The simulation deliberately links feature distributions to outcome groups. Demo participants include training subjects. Only the Evaluation page reports held-out performance. This software has no clinical validation and must not guide diagnosis or treatment.

## Authorized cohort workflow

Use only approved de-identified data on an authorized machine. Keep input tables and research outputs outside source control. Exported reports can reveal small subgroups. Review them before sharing. The app has no user authentication or deployment safeguards. Do not expose it publicly.

Use models/demo/demo.csv for column names. Supply globally unique pseudonymous id, nonnegative month from baseline and cdr (0, 0.5, 1, 2 or 3) for training. One row per participant and month. Include cohort, sex, education in years and setting for evaluation. The dashboard can infer without cdr. Missing features are blank. Use consistent units across sites and repeat static genotype values at applicable visits.

| Inputs | Meaning |
| --- | --- |
| hippocampus, thickness, dmn, fdg, amyloid_pet, tau_pet | Volume in mm³, thickness in mm, connectivity and regional uptake measures |
| e4, e2, prs, rare | APOE allele counts, standardized risk score and rare variant burden |
| ptau217, ab42_40, nfl, gfap | Plasma measures and amyloid ratio |
| mmse, moca, adas, hba1c, sbp, dbp, bmi, age | Cognitive tests, HbA1c percent, blood pressure, BMI and age in years |
| gait_speed, step_cv, cadence_cv, asymmetry | Speed and step, cadence and symmetry measures |
| waso, efficiency, rem_frag | Minutes awake after sleep onset, efficiency percent and REM exits |
| pause_ratio, articulation, lexical, latency, symbol, trail | Pause fraction, syllables per second, type-token ratio, response latency and task times |

Optional feature preparation reads event rows keyed by id and month. Keep rows chronological. Use step_length, cadence, left_stride, right_stride, gait_speed, 30-second stage labels (W, REM or other sleep), pause_s, syllables and word from a 60-second task, latency, symbol and trail. The input requires prior signal segmentation. Raw accelerometry, audio transcription, sleep staging and image registration require separate preprocessing.

For PRS, supply a variant,beta table and two dosage matrices with variant names as columns. Include id in the participant matrix. Harmonize builds, variants, effect alleles and ancestry before use. The utility standardizes the weighted sum against the supplied reference. No IndiGen panel or GWAS data is bundled.

```powershell
.venv/Scripts/python.exe prepare_visits.py visits.csv ready.csv --events events.csv --genotypes dosages.csv --reference panel.csv --weights effects.csv
.venv/Scripts/python.exe run.py --csv ready.csv --dataset-type real --holdout TLSA --compare --out models/research
$env:MLIF_MODEL="models/research"
.venv/Scripts/python.exe -m streamlit run app/main.py --server.address 127.0.0.1
```

Omit unused preparation options. The holdout argument must match a cohort value exactly. Without it the split is random by participant. For training with volumes add --scans followed by a directory and supply a scan column of relative .npy paths. Set MLIF_SCANS to the same root for inference. Use co-registered, intensity-normalized, same-shape 3D arrays. Use small downsampled tensors for this prototype because evaluation loads the selected sample in memory. The demo uses imaging summaries only. Its 3D backbone is untrained. Functional and PET information enters through summary columns.

## Interpretation

Training uses all eligible visit prefixes. CDR 0 is labeled stable at the visit. CDR 0.5 is labeled converter when CDR reaches 1 or higher within 24 months, otherwise MCI if follow-up suffices. Histories stop before the first CDR ≥ 1. These are proxy outcomes. Confirmed AD diagnoses are unavailable. The bidirectional LSTM sees only each observed prefix. The genomic tree is fitted before fusion and frozen. Input masks preserve missingness. The behavior encoder requires two baseline observations and a later valid observation per feature.

Calibration and testing use the first eligible visit from month 12 for each participant. The 50 stochastic draws vary only the classification head. The displayed empirical quantiles describe model variation. Split conformal classification uses the finite-sample 95% quantile of one minus true class probability. Its coverage target concerns class membership under exchangeability. It does not establish probability interval coverage or guarantee performance across cohorts. The 35-point abstention threshold is a design choice. Evaluation scores use argmax before abstention. Conversion metrics, Kaplan–Meier curves and concordance use MCI index visits. Subgroup estimates may be unstable.

The proposal's named-cohort benchmarks, reference-panel adaptation, prospective evaluation, ethics approvals and challenge submission remain outstanding. No external data or submission is included.

## v1.0 workspace

No training step is needed to launch the packaged checkpoints. Choose bounded for the corrected synthetic demonstration. Start with Explore Demonstration Dataset, select an ID, then choose Check modalities and Run MLIF Analysis. Use Research Reports to download the detailed participant report. The separate Experimental Validation Lab opens a saved synthetic report and can run the experiment again. The release includes no authorized external results.

Changing checkpoint clears active predictions and synthetic observations. Saved research visits persist. Select the original checkpoint and reopen the participant to recover compatible saved results. The default database is under %LOCALAPPDATA%\MLIF. Restrict access using the local operating system account. SQLite is not encrypted. The launcher binds only to loopback. Do not expose this instance or share exports with external services. Research imports are limited to 5 MB and 500 visits. Imaging uploads accept one numeric row up to 100 KB.

