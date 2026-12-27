# Leakage and simulation audit

## How the targets arise

For participant number i, the generator assigns stratum i modulo 3. Stratum zero always has CDR 0, stratum one always has CDR 0.5, and stratum two changes from 0.5 to 1 at month 30, 36 or 42 determined by the ID. A shared latent score uses the stratum directly, adds increasing time only for the third stratum and adds Gaussian noise. Imaging, clinical and behavioral fields all depend on this same score. APOE and PRS distributions also depend on stratum. IDs encode group and event timing and must never be model features.

The prefix builder maps current CDR 0 to Stable even when future stability is unknown. CDR 0.5 maps to Converter when the first observed CDR ≥1 occurs within 24 months inclusive, otherwise MCI if follow-up suffices. Short event-free follow-up is excluded for CDR 0.5. Prefixes end before CDR ≥1. At month 12 an event at month 42 counts as MCI. Labels mix current status with future outcome. They are neither a general decline forecast nor independently adjudicated conversion diagnoses. If CDR fluctuates or visits have large gaps, first observed conversion can differ from true onset.

**Critical limitation.** The generator embeds knowledge of the future progression group into predictors. This is design-induced dependence. Direct CDR, target, identifier, future duration and event columns are excluded from the tensor. Future follow-up is used for outcome ascertainment. No direct held-out target column was found in inference. A high simulated AUROC cannot distinguish learning the generator from learning a transportable disease process.

## Longitudinal realism

There are 240 synthetic people, 2,160 visits and exactly nine visits each, months 0, 5–6, 12, 18, 24, 30, 36, 42 and 48. No attrition, treatment changes or site shifts. Imaging is randomly absent with probability .36 and each clinical value independently with probability .13. Behavior and genetics are complete. Four streams share a single disease driver. Their agreement is engineered. Calibration and test records share the generator, so no external replication exists.

The historical simulation produced 247 MMSE values above 30, nine sleep efficiencies above 100 and five people with impossible combined allele counts. The new default draws two mutually exclusive categorical alleles and bounds scores, nonnegative values and proportions. This only corrects mechanical range errors. Clipping can accumulate mass at boundaries. Neither simulation is a clinical reference. The frozen historical simulation is explicitly available for matched comparisons.

## Participant separation

After validation, a seeded permutation of unique IDs creates 144 training, 48 calibration and 48 test participants. Tests verify exhaustive, pairwise-disjoint sets and external holdout behavior. All visits follow their ID. The external option moves entire IDs matching a held-out cohort. It assumes globally consistent IDs. Whitespace is trimmed and blank IDs rejected. Aliases, relatives, duplicated scans and duplicate individuals under different site IDs cannot be detected here. Under an external holdout, training-site calibration may not transfer.

Calibration and test each use one landmark per participant. Phase 3 fixes the first observed visit at or after month 12 before checking label eligibility. A later visit cannot replace a censored landmark. For these simulations the landmark is month 12 throughout. Calibration labels determine the threshold. Test labels are used only for evaluation. The sets are disjoint, but a common simulation mechanism, deterministic allocation and repeated inspection preclude treating this audit as independent external validation.

## Corrections to training

1. The previous tree scored its own training participants. Genotype repeats across visits and can act as a participant key. This is within-training stacking leakage, not evidence of calibration/test contamination. Grouped five-fold cross-fitting now generates neural training tree probabilities. A final tree trained on all training participants supplies calibration, test and inference. The fold-specific learners receive raw genomic columns. Fold training requires all three outcomes.
2. Original normalization used all visits for training people, including 149 at or after observed conversion. Normalization now counts only distinct participant-month rows present in eligible training prefixes. There were 947 training prefixes. This is retrospective population normalization. It can still include later valid training visits and does not simulate a prospective calendar-time split.
3. Test and calibration rows never fit population statistics or tree parameters. The historical benchmark used different MC draws for each ablation. Phase 3 pairs draws across modalities. These protocol changes are evaluated together, so differences cannot be attributed to one isolated correction.

Remaining priorities include chronological site-held-out validation, verifying source timestamps and genetic provenance, auditing ascertainment and censoring, checking cross-site identities, preregistering outcomes and testing simple clinical-only and time-only comparators. No real participant data was used.
