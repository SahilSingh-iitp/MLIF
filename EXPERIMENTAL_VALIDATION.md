# Experimental Validation Lab

The lab reads only the three packaged synthetic model folders. It never queries the participant database. Select the checkpoint and open Experimental Validation Lab. The saved report is labeled separately from a fresh run. Run synthetic validation recomputes the selected report in memory. Download JSON for all metrics or CSV for the displayed comparison. Running lab.py regenerates the three aggregate JSON files in experiments/.

## Independent simulation

Seed 409 creates 160 entirely synthetic trajectories. Baseline burden follows a scaled beta distribution and progression follows a participant-specific lognormal slope. Crossing .62 and 1.36 assigns the synthetic MCI and event states. There is no scheduled converter class, ID-based label or genotype-dependent outcome. Feature noise includes a shared Laplace perturbation. Gait, sleep, speech and digital features include individual offsets and missing values. These assumptions deliberately differ from the training simulator. Both simulators still use simplified correlated numeric measurements. Neither models an observed population.

At month 12, 146 participants were eligible. Fourteen had reached the event by that landmark. The eligible histories contain three visits, including an irregular middle visit. The joint labels include 42 stable, 55 MCI without documented conversion and 49 converters. Subsequent observations determine labels only. No MLIF weights, tree, feature statistics or calibration thresholds are fitted on these records. All models use the same evaluation sample. No checkpoint was promoted from these results.

| Frozen checkpoint | Weighted F1 |
|---|---:|
| Original demo | .5319 |
| Audited | .4785 |
| Bounded | .5360 |

## Bounded experiment

| Model | Weighted F1 | Conversion AUROC |
|---|---:|---:|
| Full MLIF | .5360 | .6757 |
| Logistic regression | .4758 | .5455 |
| Random forest | .4428 | .7807 |
| XGBoost | .4397 | .6171 |
| Clinical-only logistic | .4367 | .5599 |
| Behavioral-only logistic | .2953 | .5852 |

The controls use the checkpoint's original simulated dataset split by participant with seed 7. Each uses one month-12 example per training participant and its own threshold on the 48 original calibration participants. Median imputation, indicators and scaling are learned on the training portion. General controls use latest measurements, first-to-last changes and drift. Clinical uses clinical levels and changes. Behavioral uses the 13 drift scores. MLIF was trained with multiple prefixes. This is a practical comparison with unequal training inputs. Separately trained neural baselines from the original distribution remain available on Evaluation.

For bounded, joint class AUROC was .7811 stable, .6881 MCI and .7690 converter. Converter sensitivity was 14/49 and specificity 50/55. Multiclass Brier score was .7854, top-class ECE .3716, conformal coverage 122/146, mean set size 1.7603 and abstention 99/146. The original 95% coverage target did not hold under this shift. These are simulation diagnostics only.

## Perturbations and metrics

- Fourteen nonempty masked subsets complement full fusion. Masks zero projected channels. A bias-only response can occur when the retained modality has no usable inputs. These are stress tests. Partial inputs force abstention in the participant workspace.
- Noise adds paired Gaussian errors at .10, .25 and .50 training standard deviations to observed numeric imaging, clinical except age, and behavioral fields. Masks, genetics, labels and dates remain unchanged. Perturbed inputs are mathematical stressors and may exceed physical ranges.
- History tests drop the middle visit, retain only the last visit or perturb middle-visit timing. Fewer than three visits remove behavioral drift. Bounded F1 fell to .4345 with two visits and .3547 with one. Timing alone yielded .5397.
- Metrics use pre-abstention joint argmax. Conversion ranking uses joint converter mass within current MCI. The targets object separately evaluates conditional scores. Class AUROC is one versus rest. Brier sums squared class errors then averages over people. ECE uses ten top-confidence bins. Coverage and size concern joint class sets. The lab abstains for non-singleton sets or any MLIF dropout span above .35. Conventional controls use only set ambiguity. Workspace abstention additionally includes mandatory partial-input rejection.

This is one generator seed, one landmark and frozen checkpoints. No repeated sampling inference, independent clinical validation or test-driven model selection was performed.
