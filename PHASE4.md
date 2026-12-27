# Governance and v1.0 integration

Phase 4 registered the three checkpoints, added explicit selection, separated state from conditional conversion estimates, introduced versioned cohort mappings and prepared frozen external validation. All historical model weights and reports are preserved. The packaged synthetic lab is a separate v1.0 evaluation path. It cannot certify cohort readiness or change checkpoint selection.

The dashboard calls src/records.py for validation and persistence, src/analysis.py for eligibility and inference, src/reporting.py for participant reports and src/evaluation/laboratory.py for aggregate simulations. Training stays in run.py. Authorized external evaluation stays in external_validation.py. See MODEL_GOVERNANCE.md, PREDICTION_TARGETS.md, DATA_INTEGRATION.md and REPRODUCIBILITY.md.
