# Evaluation methodology and results

All values are from synthetic data. The Phase 2 code was rerun in isolation with 12 epochs and --compare. Its report matched the original byte for byte (SHA-256 BECD3B23FF4C1E85B7A4377CBBA6C98AB704B2EB20A64914D9D804A77CF155DF). To recover the historical confusion matrix, the checkpoint was reloaded and the training random stream replayed through the same dropout operations. All original test metrics matched exactly. The two Phase 3 fits each trained one fusion model and four independent modality models. Both full-model test reports were independently recomputed from their checkpoints. The synthetic_test.npz files contain true labels, probabilities and dropout quantiles.

## Design

Generator seed 19, split seed 7, neural seed 7, XGBoost seed 3. CPU, 12 epochs, AdamW at .003, inverse training-prefix class frequency weighting, 48 histories per training batch. Training samples overlap within participant. The 947 prefixes are not 947 independent participants. Class weighting can distort probability calibration. Phase 3 retains stochastic modality masking during training and uses paired seed 707 for test ablations. Standalone models have independent training seeds 80–83. This is a single split and training seed per model. No hypothesis test or data-driven threshold optimization was performed.

Test support was 15 stable, 23 nonconverting MCI and 10 converters. All 48 were scored at month 12. Weighted F1 weights each class by test support. Class AUROC is one-versus-rest over 48. Conversion AUROC uses the converter probability among 33 current MCI participants. Sensitivity is the fraction of the 10 converters assigned converter by three-way argmax. Specificity is the fraction of the 23 nonconverters not assigned converter. A Stable prediction on an MCI nonconverter counts as a binary true negative and a three-class error. Scores precede abstention. The stored survival curve and concordance use observed event times including later events, a distinct estimand from 24-month classification.

| Model and data | Weighted F1 | Stable AUC | MCI AUC | Converter AUC | Conversion AUC | Sensitivity | Specificity | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original fusion | .8298 | 1.000 | .9565 | .9474 | .9130 | .60 | .8696 | .1289 |
| Corrected fusion, original data | .8370 | 1.000 | .9322 | .9211 | .8696 | .40 | .9565 | .1158 |
| Corrected behavior, original data | .5146 | .4727 | .6157 | .9053 | .9130 | .80 | .9565 | .3449 |
| Corrected fusion, bounded data | .8707 | 1.000 | .9443 | .9211 | .8696 | .60 | .9130 | .1033 |
| Corrected behavior, bounded data | .4405 | .4727 | .5339 | .8895 | .9043 | .60 | .9130 | .4252 |

The original standalone behavior run had weighted F1 .4962 and conversion AUC .9217. On both corrected fits the independently trained behavior model ranks conversion better but assigns three-way classes much less accurately. Rankings and top-class accuracy answer different questions. The simulations encode little separation between stable and nonconverting trajectories in within-person behavior changes. Comparing bounded with historical runs also changes genotype draws and feature distributions. The difference is not an estimate of the benefit of the leakage fixes.

![Historical data matrices](confusion.png)

![Bounded data matrices](bounded/confusion.png)

## Calibration and stochastic inference

The model runs its encoders and LSTM once. Functional dropout at p=.35 remains active with training=True on 50 expanded pooled representations inside eval mode. A hook verified 50 distinct stochastic trials in shape 50 × batch × 3 with nonzero dispersion. The output averages softmax probabilities and uses empirical 2.5th and 97.5th percentiles. This measures classifier-head variation conditional on a fixed encoder. It does not cover encoder, tree, data, imputation or distribution-shift uncertainty. The ranges are neither confidence intervals for outcome risk nor calibrated Bayesian intervals.

Calibration uses score 1 minus the probability of the observed class. At n=48 and target .95, the order statistic is ceil(49 × .95) = 47, with upper sentinel 1 for small samples. Include every class whose score is at most the threshold. The calibration subset fits this threshold and cannot independently validate it. Marginal class-set coverage requires exchangeability and consistent scoring. It says nothing about individual probability accuracy or conditional coverage by subgroup, arbitrary visit, modality subset or outside cohort.

| Fusion run | Threshold | Calibration coverage | Calibration mean size | Test coverage | Test mean size | Test sizes 0 / 1 / 2 / 3 |
|---|---:|---:|---:|---:|---:|---|
| Original | .979496 | 47/48 | 1.3333 | 48/48 | 1.3542 | 0 / 31 / 17 / 0 |
| Corrected, original data | .996796 | 47/48 | 1.3750 | 48/48 | 1.4375 | 0 / 27 / 21 / 0 |
| Corrected, bounded data | .997082 | 47/48 | 1.5208 | 47/48 | 1.4375 | 0 / 28 / 19 / 1 |

The bounded threshold includes classes with probability as low as approximately .0029. On the evaluated full-input batch the singleton and width policy would accept 28 of 48, with 27 correct among those 28. Twenty are unresolved. The 35-percentage-point width threshold is heuristic. Missing-modality selections also trigger abstention in the app. Its prefix batches and MC seed differ from the benchmark. The above counts describe benchmark draws only.

Reliability diagrams use ten equal-width bins of maximum probability against empirical top-class accuracy. ECE averages absolute gaps weighted by bin support. In the bounded fusion run, 41 of 48 estimates fell in the top bin at mean confidence .992 with accuracy .902. This is evidence of overconfidence on that bin. Sparse bins are noisy. Split conformal sets do not recalibrate the probabilities.

![Historical reliability](reliability.png)

![Bounded reliability](bounded/reliability.png)

Twenty additional dropout seeds held training, weights, split and threshold fixed. Bounded weighted F1 stayed .8707, conversion AUC ranged .8696–.8739 and coverage ranged 47/48–48/48. This probes Monte Carlo variability only. One extra correctly identified converter changes sensitivity by ten percentage points. Approximate 95% Wilson intervals for 6/10 sensitivity and 47/48 coverage are 31–83% and 89–100%, respectively, under independent binomial sampling. These are descriptive scale checks given the engineered sample.

## Ablation

All 15 nonempty modality combinations are tabulated in [historical ablations](ablations.csv) and [bounded ablations](bounded/ablations.csv). Inputs were masked after projection without retraining. These scores differ from the independently trained single-branch baselines.

| Bounded fusion, retained inputs | Weighted F1 | Conversion AUROC |
|---|---:|---:|
| All | .8707 | .8696 |
| Without imaging | .9138 | .9130 |
| Without genomics | .8942 | .8739 |
| Without clinical | .8113 | .8348 |
| Without behavior | .7109 | .7130 |
| Clinical and behavior | .9365 | .9043 |
| Genomics and behavior | .5613 | .8957 |
| Behavior alone, masked | .3875 | .9087 |

Removing behavior reduced weighted F1 by 16.0 points. Two-modality results span .5613–.9365. Neither reliable robustness within five points nor universal superiority of full fusion is supported. Selecting the best subset on this repeatedly inspected test split would bias future estimates. A new locked test cohort is required.
