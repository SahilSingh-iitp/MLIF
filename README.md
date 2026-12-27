# MLIF Research Prototype v1.0

**Multimodal Longitudinal Intelligence Framework**  
AI Challenge for Healthy Brain Aging 2026 · Centre for Brain Research, IISc

Cognitive assessments are irregular and imaging or biomarker measurements may be missing. MLIF studies how repeated observations change estimates of cognitive state and subsequent progression. This release is for research demonstrations only. No real-cohort validation or clinical diagnosis is claimed.

## Run locally

Use Python 3.11 from this directory. The release includes three synthetic checkpoints. Training is optional.

~~~powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app/main.py --server.address 127.0.0.1
~~~

On the configured Windows machine double-click **Launch MLIF.cmd**. Choose a checkpoint explicitly. The default demo preserves the original experiment. Bounded is the candidate for corrected synthetic demonstrations.

## Research workflow

Start an intake or open a saved coded record. Save the baseline and dated follow-ups. Compare visits, inspect drift, check supported modalities and click **Run MLIF Analysis**. Research Reports exports a participant-only report. Explore Demonstration Dataset opens isolated synthetic observations. Experimental Validation Lab evaluates frozen checkpoints independently of participant records.

- Imaging maps six extracted regional features and velocities to 128 channels. The optional 3D ResNet-18 path requires registered volumes and compatible training. The included weights have no trained volume path.
- Genomics combines APOE, PRS and rare burden with XGBoost into 32 channels.
- Clinical rotary attention encodes twelve masked measurements and visit times into 64 channels.
- Behavioral convolution uses 13 within-person gait, sleep, speech and digital deviations from the first two visits. Missing or constant baselines remain unavailable. This produces 48 channels.

The 272-channel representation enters a bidirectional LSTM and attention pooling over observed prefixes. Fifty classifier-head dropout draws estimate variability. Split conformal sets describe joint outcome uncertainty. The current state and conditional 24-month progression proxy are reported separately. No bundled model predicts adjudicated AD.

## Verification

~~~powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe lab.py
~~~

The independent synthetic challenge gave bounded weighted F1 of .536 and joint set coverage of .836. Distribution shift, small samples and the simulated outcome mechanism limit interpretation. SQLite records and exports are unencrypted. Keep them on an approved restricted workstation.

[Guide](GUIDE.md) · [Architecture](audit/ARCHITECTURE.md) · [Lab](EXPERIMENTAL_VALIDATION.md) · [Limitations](SCIENTIFIC_LIMITATIONS.md) · [Data](DATA_INTEGRATION.md) · [Governance](MODEL_GOVERNANCE.md) · [Targets](PREDICTION_TARGETS.md) · [Reproducibility](REPRODUCIBILITY.md)

## Team

| Name | Role | Responsibility |
|---|---|---|
| Sahil Singh Yadav | Lead Developer | Architecture and integration |
| Prem Sagar | Data Engineer | Data processing and preprocessing |
