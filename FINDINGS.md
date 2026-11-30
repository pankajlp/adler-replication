# Reanalysis of Adler et al. (2022): findings

**Paper:** Adler, Wang, Mohr & Choudhury (2022). Machine learning for passive mental health symptom prediction: Generalization across different longitudinal mobile sensing studies. *PLOS ONE* 17(4): e0266516.
**Code and cleaned data used:** github.com/CornellPACLab/data_heterogeneity, commit 21a765b. Only the shipped CSVs were read.
**Raw data:** StudentLife (Zenodo record 3529253), used only for the sleep check in section 3.

Thank you for releasing the cleaned data and code. Everything below depends on it.

## How the pipeline was rebuilt

`scripts/prep.py` mirrors the data preparation in `run_cv.py` (lines 37 to 104). `scripts/model.py` re-implements the leave-one-subject-out split, scaling, SMOTE, neighbor selection and the Huber-loss GBT. Environment: Python 3.10, scikit-learn 1.0.2, pandas 1.3.5, imbalanced-learn 0.8.1. These are close to the repo's `requirements.txt`; the exact pins have no Apple Silicon wheels.

The full grid is 432 configurations x 3 training sets x 2 targets = 2,592 runs. Per-run predictions for every person-day are in `derived/grid/`.

## 1. What reproduces

**Sample sizes match exactly.** CrossCheck: 51 people, 5,665 test EMAs. StudentLife: 15 people / 597 EMAs for sleep, 9 people / 307 EMAs for stress. (`01_sanity.py`)

**The headline test matches to the digit.** Wilcoxon across configurations, combined vs single-study training, one-sided:

| Target | Held-out study | Paper W (n = 432) | Rebuilt W | Rebuilt p |
|---|---|---|---|---|
| Sleep | CrossCheck | 53,200, p = .007 | 53,200 | .007 |
| Sleep | StudentLife | 63,089, p < .001 | 63,089 | < .001 |
| Stress | CrossCheck | 55,373, p < .001 | 55,373 | < .001 |
| Stress | StudentLife | n.s. | 45,740 | .65 |

Since all three W values are identical, the rebuilt pipeline very likely gives the same per-configuration errors as the original.

**The clustered Wilcoxon (`rosner_test`) agrees with R.** Compared against `clusrank::clusWilcox.test` (v1.0.4, method "rgl") on 151 configuration-vs-baseline tests: Z correlates 1.000, median absolute difference 0.001. The two agree on p < .05 in 150 of 151 tests; the one exception sits on the line (.0491 vs .0504). The docstring example (crsdUnb) also reproduces exactly. (`14_export_for_clusrank.py`, `15_clusrank.R`)

## 2. Questions about the analysis

### 2a. The unit of the combined vs single test

The Wilcoxon tests above treat the 432 configurations as independent samples. The configurations are fit to the same people and are highly correlated, so the test can be very confident about a small average difference.

Averaging each person's error over configurations and testing across people instead (51 CrossCheck, 15 or 9 StudentLife):

| Target | Held-out study | Mean gain from combined (MAE, 0 to 3 scale) | p (across people) |
|---|---|---|---|
| Sleep | CrossCheck | 0.0006 | .33 |
| Sleep | StudentLife | 0.012 | .21 |
| Stress | CrossCheck | 0.011 | .013 |
| Stress | StudentLife | -0.005 | .59 |

CrossCheck stress keeps a small, significant gain. The other cells do not. See Figure 2.

### 2b. Mean vs median baseline

The baseline predicts the training mean, and the metric is MAE. The median minimizes MAE, so a training-median baseline is the stronger reference. Under the same folds:

| Target | Held-out study | Mean baseline | Median baseline |
|---|---|---|---|
| Sleep | CrossCheck | 0.788 | 0.764 |
| Sleep | StudentLife | 0.648 | 0.607 |
| Stress | CrossCheck | 0.801 | 0.797 |
| Stress | StudentLife | 0.729 | 0.665 |

scikit-learn's Huber-loss GBT also starts from the training median. With a learning rate of 0.001 and 20 to 100 trees it moves little from there. About 1 in 8 configurations barely varies its predictions within a person (SD < 0.05).

Share of the 432 configurations that beat each baseline (clustered Wilcoxon, p < .05, uncorrected):

| Target | Held-out study | Single vs mean | Combined vs mean | Single vs median | Combined vs median |
|---|---|---|---|---|---|
| Sleep | CrossCheck | 4.2% | 4.4% | 0% | 0% |
| Sleep | StudentLife | 10.2% | 10.6% | 0% | 0% |
| Stress | CrossCheck | 4.2% | 4.9% | 0% | 0% |
| Stress | StudentLife | 1.6% | 0.9% | 0% | 0% |

### 2c. Choosing a configuration without the test person

For each held-out person, we picked the configuration with the lowest error on everyone else, then scored it on that person:

| Target | Held-out study | Single | Combined | Mean baseline | Median baseline |
|---|---|---|---|---|---|
| Sleep | CrossCheck | 0.765 | 0.765 | 0.788 | 0.764 |
| Sleep | StudentLife | 0.609 | 0.609 | 0.648 | 0.607 |
| Stress | CrossCheck | 0.767 | 0.732 | 0.801 | 0.797 |
| Stress | StudentLife | 0.703 | 0.667 | 0.729 | 0.665 |

The selected models beat the mean baseline for sleep (p = .02 and .002) and are level with the median baseline in every cell (all p > .5). Combined is not significantly better than single (p = .32 to .91). For CrossCheck stress, combined has the lower average, but per-person differences are mixed (signed-rank p = .91), so a few people account for the gap. See Figure 1.

### 2d. Keeping every configuration, clustered by person

Averaging over configurations (section 2a) drops how results vary across models within a person. Keeping all 432 per-person MAEs and running the same clustered Wilcoxon with the person as the cluster (`17_clustered_person_config.py`):

| Target | Held-out study | People | Mean gain from combined | p (one-sided) |
|---|---|---|---|---|
| Sleep | CrossCheck | 51 | 0.0006 | .066 |
| Sleep | StudentLife | 15 | 0.012 | .14 |
| Stress | CrossCheck | 51 | 0.011 | .38 |
| Stress | StudentLife | 9 | -0.005 | .51 |

None of the four reaches .05 on this version of the test.

## 3. StudentLife sleep correction

`clean_sleep_data` is called with `correction='median'`, which shifts each person's sensed sleep duration by the median of (self-reported hours minus sensed hours) over all of their days. Under leave-one-subject-out these are the held-out person's own survey answers.

We rebuilt nightly sleep from the raw phone-lock data with the same algorithm. With the correction on, it matches the shipped features in 99.1% of 1,492 rows (r = .996). We then reran all StudentLife folds without the correction (`09_run_grid_uncorrected.py`, 1,728 runs):

| Target | Trained on | MAE with correction | MAE without | p (across people) |
|---|---|---|---|---|
| Sleep | StudentLife | 0.822 | 0.821 | .62 |
| Sleep | Both | 0.811 | 0.816 | .14 |
| Stress | StudentLife | 0.831 | 0.827 | .67 |
| Stress | Both | 0.836 | 0.835 | .82 |

The best configuration is the same either way. So the correction does not change the results; it is mentioned only because it uses the held-out person's answers.

A small note from the same code: the sleep and unlock functions use `Timedelta.seconds`, which drops whole days, so two lock periods 1 day and 15 minutes apart are treated as 15 minutes apart. We kept this as-is to match the shipped data.

## 4. Table 6 reproduces exactly; two column labels are swapped

All 48 counts in Table 6 (without and with BH correction, including the intersection columns) reproduce exactly (`16_table6_columns.py`). The match requires one change: the first two and the next two column labels are swapped.

| Target | Held-out study | Combined beats single | Single beats combined | Combined beats mean | Single beats mean | Paper BC, BS, SC, CS |
|---|---|---|---|---|---|---|
| Sleep | CrossCheck | 67 | 24 | 19 | 18 | 67, 24, 19, 18 |
| Sleep | StudentLife | 35 | 19 | 46 | 44 | 35, 19, 46, 44 |
| Stress | CrossCheck | 86 | 28 | 21 | 18 | 86, 28, 21, 18 |
| Stress | StudentLife | 16 | 9 | 4 | 7 | 16, 9, 4, 7 |

So the columns labelled BC and BS (baseline vs combined, baseline vs single) hold the per-configuration combined-vs-single tests, and the columns labelled SC and CS hold the tests against the mean baseline. The notebook prints them in the order `both_sig, single_sig, baseline_ae_both_sig, baseline_ae_single_sig` (cell 37), which matches the published numbers.

How this bears on the text is less clear-cut. The Results say "training with combined data significantly outperformed baseline mean prediction models more frequently compared to models trained with single-study data". Without correction, combined and single training beat the mean baseline about equally often (19 vs 18, 46 vs 44, 21 vs 18, 4 vs 7 configurations). With the BH correction the paper also reports, combined training beats it more often (11 vs 2, 29 vs 0, 6 vs 0, 0 vs 0), as Dan Adler pointed out. So the sentence holds under BH, and the main fix is to the column labels. The 16% and 20% figures are configurations where combined training beat single-study training.

## 5. Smaller notes

**`run_cv.py` as posted stops on the first job.** It builds a 10-item argument list (`m` appears twice) while `train_validate_model` unpacks 9, so the worker raises `ValueError`. The published results came from an earlier version; the authors fixed the mismatch in `regression_cv.py` on 2026-11-04 (commit a816d1c).

**Multiple comparisons.** The notebook applies Benjamini-Hochberg at q = .25 over all four cells pooled (cell 35). The paper reports alpha = .05 without a correction.

## Summary

The main statistic reproduces exactly. When the test is run across people, or against a median baseline, the evidence that the sensor models improve on a constant prediction, or that pooling studies helps, becomes much weaker. The exception is a small combined-data gain for CrossCheck stress when people are the unit (p = .013), which does not hold when every configuration is kept and people are the clusters (p = .38). Table 6 reproduces exactly once two pairs of column labels are swapped. Against the mean baseline, combined and single training succeed about equally often without correction, and combined succeeds more often with the BH correction.
