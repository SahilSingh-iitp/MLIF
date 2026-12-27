# Current state and conditional 24-month conversion

## Time origin and labels

The index time t is the selected observation date. The observation window is the recorded history from baseline through t inclusive. The model receives only that prefix. Training uses multiple eligible prefixes. Evaluation uses one landmark per participant, the first observed visit on or after the 12-month anniversary. The month-only path uses elapsed month ≥ 12. A censored landmark is excluded rather than replaced with a later visit.

**A. Current state.** Classify stable cognition versus MCI at t. Stable here means the state recorded at t. There is no claim about future stability. A current MCI participant belongs to the MCI class whether or not conversion occurs later.

**B. Future conversion.** For participants with MCI at t, estimate the first documented event in (t, t + 24 months]. Dated data use calendar anniversaries, including the boundary. Numeric histories use elapsed months. An event-free MCI record requires observation through the horizon. Shorter follow-up with no observed event is censored. An event first documented after the horizon counts as no documented event by the horizon. This convention is sensitive to sparse visits. Histories stop before the first documented endpoint. Stable observations have no conversion label.

| Endpoint | Stable | Current MCI | Event |
|---|---|---|---|
| CDR-progression-v1 | CDR 0 | CDR 0.5 | First observed CDR ≥1 |
| adjudicated-AD-v1 | Harmonized stable classification | Harmonized MCI classification | First documented adjudicated AD |

All three existing checkpoints use the CDR proxy. A CDR progression signal does not establish AD. No adjudicated AD checkpoint is included. The authorized mapping must encode independently adjudicated states before training an AD model. The harmonized numeric cdr column in that case is an internal status code, not a measured CDR score. The endpoint is stored separately. Ambiguous diagnoses and competing events must be adjudicated before mapping.

## Why the existing three outputs are retained

For the labeled population the joint sample space partitions into stable now (a), MCI now without documented conversion by 24 months (b), and MCI now with conversion by 24 months (c). The events are mutually exclusive. Their scores sum to one. With u as current MCI mass and v as the conditional conversion fraction the joint representation is (1−u, u(1−v), uv). For MCI observations the negative log likelihood separates into the current-state term and a conditional event term. Stable observations have only the state term. Thus the existing three logits can represent both tasks without new weights or independent binary heads.

The application and evaluation derive the following quantities from mean softmax scores.

- Current stable = a
- Current MCI = b + c
- Risk in 24 months given current MCI = c / (b + c)

The conditional value is unavailable when its denominator is ≤ 1e−8. It does not apply to confirmed stable participants. It must never be interpreted as an unconditional probability. The CSV retains legacy joint columns and adds stable_now, mci_now, risk_24m_given_mci, endpoint, checkpoint and artifact fingerprint. The dashboard shows the two state scores and conditional risk first. Legacy trajectories, explanations, dropout ranges and prediction sets describe joint outputs.

**Limitations.** Scores are model estimates. Class-weighted fitting can distort their calibration. MCI rows lacking outcome ascertainment are excluded from joint training and current-state evaluation, even though their current state is known. This may bias the state task. Independent state training including censored MCI rows would require a separately validated loss or new checkpoint. No change to layer widths, network topology, class ordering or historical weights was made.

## Evaluation

Phase 4 reports state and conditional conversion metrics separately. State uses all eligible labeled landmarks. Conversion uses known current MCI only. The two-class decisions use argmax with ties assigned to the negative class. Legacy joint metrics use three-class argmax and joint converter mass. They can differ substantially.

New training runs estimate separate state and conditional thresholds from calibration participants only, using the finite-sample rank for 95% split conformal sets. Historical reports contain only the joint threshold. For those models target-specific conformal fields remain null. MC dropout percentiles are empirical classifier variation, not population confidence intervals. Neither calibration nor coverage is assured after site, input or selection shifts.
The v1.0 validation lab preserves these endpoint definitions. See EXPERIMENTAL_VALIDATION.md for stress-test denominators.
