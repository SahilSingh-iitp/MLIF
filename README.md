# MLIF
## Multimodal Longitudinal Intelligence Framework

**AI Challenge for Healthy Brain Aging 2026**  
Centre for Brain Research (CBR), IISc · ADDI · Microsoft Research India

### 1. Overview

MLIF (Multimodal Longitudinal Intelligence Framework) is a research-oriented AI framework designed to model cognitive decline trajectories associated with Alzheimer's Disease (AD) and Mild Cognitive Impairment (MCI).

Unlike conventional approaches that rely on isolated clinical assessments or individual data modalities, MLIF aims to integrate multiple sources of longitudinal patient information to identify patterns associated with cognitive changes over time.

The framework combines four complementary modalities:

1. Neuroimaging
2. Genomics
3. Clinical biomarkers
4. Behavioral drift analytics

These modalities are integrated through a temporal trajectory modelling architecture to generate probabilistic cognitive trajectory predictions with quantified uncertainty.

**Primary objective:** Move from static cognitive classification towards longitudinal, uncertainty-aware cognitive trajectory modelling.

### 2. Problem Statement

Existing AI approaches to Alzheimer's disease research face several limitations:

- **Single-modality dependence:** Many approaches rely heavily on MRI or individual clinical biomarkers.
- **Cross-sectional analysis:** Static assessments fail to capture the rate and direction of cognitive changes.
- **Missing data:** Real-world longitudinal records frequently contain incomplete observations.
- **Prediction uncertainty:** Models can generate overconfident predictions without adequate uncertainty estimation.
- **Behavioral information gaps:** Changes in gait, sleep, speech and digital task performance are often underutilized.

MLIF addresses these challenges through multimodal integration, longitudinal modelling and behavioral drift analytics.

### 3. Proposed Solution

MLIF consists of four independent analytical modules and a central trajectory fusion engine.

#### Module 1: Neuroimaging Analysis

Processes structural and functional neuroimaging features.

Input:
- T1-weighted MRI features
- Hippocampal volume
- Cortical thickness
- Functional connectivity features, where available

Proposed architecture: 3D ResNet-18 with longitudinal difference encoding.

Output: 128-dimensional neuroimaging embedding and regional atrophy velocity features.

#### Module 2: Genomics Analysis

Evaluates genetic risk-related features associated with Alzheimer's disease.

Input:
- APOE genotype
- Alzheimer's polygenic risk score
- Rare variant burden

Proposed architecture: XGBoost with learned genetic feature embeddings.

Output: 32-dimensional genomic risk embedding.

#### Module 3: Clinical Biomarker Analysis

Models longitudinal clinical and cognitive measurements.

Input:
- MMSE
- MoCA
- ADAS-Cog
- Plasma pTau-217
- Aβ42/40 ratio
- NfL and GFAP
- HbA1c, blood pressure and BMI

Proposed architecture: Temporal Transformer with missing-data masking and irregular visit-time encoding.

Output: 64-dimensional clinical trajectory embedding.

#### Module 4: Behavioral Drift Analytics

The primary innovative component of MLIF.

Behavioral drift represents longitudinal deviations from an individual's own baseline behavioral patterns.

Four behavioral streams are considered:

- Gait drift: cadence variability, stride asymmetry and step-length variation.
- Sleep drift: sleep efficiency, WASO and sleep fragmentation.
- Speech drift: pause ratio, articulation rate and lexical diversity.
- Digital drift: response latency and task completion time.

Behavioral drift is quantified using baseline-relative normalized measurements.

Proposed architecture: 1D Convolutional Temporal Network.

Output: 48-dimensional behavioral drift embedding.

### 4. Trajectory Fusion and Prediction

The four modality embeddings are combined:

- Neuroimaging: 128 dimensions
- Genomics: 32 dimensions
- Clinical biomarkers: 64 dimensions
- Behavioral drift: 48 dimensions

**Total: 272-dimensional fused representation.**

The fused representation is processed by a Temporal Trajectory Encoder using a bidirectional LSTM with attention.

The framework aims to classify cognitive trajectories into:

1. Stable: No significant cognitive deterioration.
2. Prodromal/MCI: Measurable cognitive decline without established functional impairment.
3. Converter: MCI-to-AD conversion within the specified prediction horizon.

### 5. Uncertainty Quantification

MLIF incorporates uncertainty estimation to avoid presenting uncertain predictions as definitive conclusions.

Proposed techniques:

- Monte Carlo Dropout with 50 inference passes.
- Predictive uncertainty estimation.
- Conformal prediction calibration.
- Insufficient-evidence flagging for uncertain predictions.

The objective is to provide uncertainty-aware research outputs rather than unsupported categorical conclusions.

### 6. Technical Architecture

| Component | Technology |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Temporal modelling | LSTM, Transformer |
| Neuroimaging | PyTorch-based imaging pipeline |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Evaluation | Scikit-learn |

### 7. Project Structure

```text
MLIF/
├── app/
├── data/
├── src/
│   ├── data_pipeline/
│   ├── modules/
│   ├── fusion/
│   ├── uncertainty/
│   ├── evaluation/
│   └── utils/
├── models/
├── notebooks/
├── tests/
├── README.md
├── requirements.txt
└── run.py
```

### 8. Data Strategy

The proposed framework is designed for alignment with the following datasets:

- ADNI: Primary development and benchmark dataset.
- ADDI Open Data: Cross-cohort validation.
- CBR-SANSCOG: Indian rural cohort validation.
- CBR-TLSA: Indian urban cohort generalization.
- NACC: Potential large-scale clinical pretraining.

All datasets will be accessed subject to their respective permissions, data-use agreements and ethical requirements.

For the initial implementation, synthetic longitudinal data may be used to demonstrate the pipeline. Synthetic results will not be represented as clinical validation or actual cohort findings.

### 9. Evaluation Strategy

The framework will be evaluated using:

- Weighted F1-score.
- Class-wise AUROC.
- Sensitivity and specificity.
- Expected Calibration Error.
- Conformal prediction coverage.
- Missing-modality ablation studies.
- Behavioral drift standalone predictive performance.

The performance targets described in the research proposal are intended as objectives, not established results.

### 10. Responsible AI and Limitations

MLIF is a research decision-support framework, not a clinical diagnostic device.

Key considerations:

- Patient privacy and data security.
- Informed consent for behavioral monitoring.
- Population-specific model evaluation.
- Fairness across age, sex, education and urban/rural groups.
- Transparent uncertainty reporting.
- Expert interpretation of model outputs.

### 11. Development Roadmap

**Phase 1 — Foundation**
- Project architecture.
- Data loading and preprocessing.
- Synthetic longitudinal dataset generation.

**Phase 2 — Modality Modules**
- Neuroimaging feature processing.
- Genomic feature processing.
- Clinical biomarker modelling.
- Behavioral drift computation.

**Phase 3 — Multimodal Integration**
- Feature fusion.
- Temporal trajectory modelling.
- Missing-modality handling.

**Phase 4 — Uncertainty and Evaluation**
- Monte Carlo Dropout.
- Conformal calibration.
- Model evaluation and ablation.

**Phase 5 — Interactive Demonstration**
- Research dashboard.
- Participant-level analysis.
- Trajectory visualization.
- Research report generation.

### 12. Team Members

| Sahil Singh Yadav | Lead Developer |Architecture and integration |
|---|---|---|
| Prem Sagar | Data Engineer | Data processing and preprocessing |


### 13. Expected Outcome

The intended outcome is an integrated, modular research prototype capable of processing longitudinal multimodal information, estimating cognitive trajectory patterns and communicating prediction uncertainty through an interactive interface.

**MLIF — From isolated cognitive assessments to uncertainty-guided trajectory intelligence.**