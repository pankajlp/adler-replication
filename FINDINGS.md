# Adler et al. (2022) replication check: running notes

**Paper:** Adler, Wang, Mohr & Choudhury (2022). Machine learning for passive mental health symptom prediction: Generalization across different longitudinal mobile sensing studies. *PLOS ONE* 17(4): e0266516.
**Code + cleaned data:** github.com/CornellPACLab/data_heterogeneity (cloned into `upstream/`, commit 21a765b)
**Raw data:** CrossCheck (Cornell Box link in their README) and StudentLife (studentlife.cs.dartmouth.edu), both public.

## Why this paper

- Public code and data, no application needed.
- Two well-known open sensing datasets (CrossCheck for schizophrenia, StudentLife for college students).
- A clear, testable claim: models trained on the two studies combined beat a baseline more often than models trained on one study.
- A pipeline with room for problems: cross-study feature alignment, 3-day windows, SMOTE on a regression target, nearest-neighbor "personalization", 432 hyperparameter configs, and custom statistics.
- We could not find any earlier replication.

## How we're running it

Auto mode won't run the repo's own Python (it's downloaded code), so `scripts/` re-implements the pieces we need from reading their code: data prep (`prep.py`, mirrors `run_cv.py` lines 37-104), the LOSO split, and scaling / SMOTE / neighbor selection / GBT fitting (`model.py`). We only read their shipped CSVs. Env: Python 3.10, sklearn 1.0.2, pandas 1.3.5, imbalanced-learn 0.8.1 (close to their requirements.txt; the exact pins have no arm64 wheels).

## What we've checked so far

1. **Sample sizes match the paper exactly.** CrossCheck 51 people / 5,665 test EMAs. StudentLife 15 people / 597 EMAs for sleep and 9 people / 307 EMAs for stress. (`01_sanity.py`)

2. **The shipped `run_cv.py` can't run.** It builds a 10-item argument list (`m` appears twice) but `train_validate_model` unpacks 9, so the first job hits `ValueError` and the worker calls `sys.exit(1)`. The published results must come from an earlier version of the script. Small, but it means the repo as posted doesn't reproduce anything.

3. **StudentLife sleep duration is adjusted with each person's own survey answers.** `clean_sleep_data` is called with `ema_df=studentlife_ema_df, correction='median'`. That shifts every person's sensed sleep duration by the median of (their self-reported sleep hours minus sensed duration) over all their days. Under leave-one-subject-out, all of those days are test days, and self-reported hours come from the same survey as the sleep-quality target.

   We rebuilt nightly sleep from the raw phone-lock data (Zenodo record 3529253, parsed with the pure-Python `rdata` reader) using their exact algorithm. With the correction switched on, our 3-day features match the shipped file exactly in 99.1% of 1,492 rows (r = .996), so the rebuild is faithful. The per-person offsets are big: -3.95 to +3.07 hours (SD 1.46 h). The correction shrinks between-person spread in `sleep_duration` from 1.41 h to 0.39 h. (`08_rebuild_sleep.py`)

   **Correction to our first read:** we first took the r = .73 between people's mean `sleep_duration` and mean self-reported hours as a sign of leakage. It isn't. The uncorrected sensor value shows the same correlation (r = .74 with self-reported hours, .52 with sleep quality, vs .73 and .51 corrected). Phone-lock sleep really does track self-report between people. So the correction is a methodological problem (it uses test-person answers), but not obviously a source of inflated accuracy. We then reran the StudentLife folds of the grid with uncorrected sleep (`09_run_grid_uncorrected.py`, all 1,728 jobs) and compared per-person MAE on every config finished in both runs (`10_compare_uncorrected.py`). The correction makes no real difference to model error:

   | Target | Trained on | Configs | MAE corrected | MAE uncorrected | People-level p |
   |---|---|---|---|---|---|
   | Sleep | StudentLife | 432 | 0.822 | 0.821 | .62 |
   | Sleep | Both | 432 | 0.811 | 0.816 | .14 |
   | Stress | StudentLife | 432 | 0.831 | 0.827 | .67 |
   | Stress | Both | 432 | 0.836 | 0.835 | .82 |

   The best config is identical either way (0.609 sleep, 0.666 stress). An earlier partial run had shown a small gap (+0.023, p = .028), but that was on the cheapest configs only and went away with the full grid. So the correction is a method flaw worth noting, but it does not inflate the results. (Side note for later: the best StudentLife configs land right at the training-median baseline, 0.607 sleep and 0.665 stress.)

   Side note: their sleep and unlock code uses `Timedelta.seconds`, which ignores whole days. Two lock periods 1 day and 15 min apart look 15 min apart, so separate nights can get merged. We copied this as-is to match the shipped data. Participant 39 has no night-time locks at all.

4. **The baseline is the training mean, but the metric is MAE.** The median minimizes MAE. Under the same LOSO folds, a training-median baseline beats the mean baseline for StudentLife sleep (0.607 vs 0.648), StudentLife stress (0.665 vs 0.729) and CrossCheck sleep (0.764 vs 0.788), and ties for CrossCheck stress (0.797 vs 0.801). (`04_baselines.py`)

5. **The model itself starts at the median.** sklearn's Huber-loss GBT initializes at the training median. With learning rate 0.001 and 20-100 trees it barely moves from there, so part of the 432-config grid is close to a median predictor and would "beat the mean baseline" without learning anything from the sensors. We'll count these once the grid finishes.

6. **The combined-vs-single test treats configs as independent samples.** The Wilcoxon tests in the paper (W = 53,200, 63,089, 55,373) are run across the 432 hyperparameter configs, not across people. Configs are fit on the same people and are highly correlated, and StudentLife has only 15 (sleep) or 9 (stress) people. We'll rerun the test with people as the unit.

7. **Multiple comparisons.** The notebook's BH correction uses q = 0.25 (cell 35). The paper says α = .05 and doesn't mention a correction.

**Checked: their Python `rosner_test` agrees with R's `clusrank::clusWilcox.test` (v1.0.4, method "rgl").** It reproduces the crsdUnb example in their docstring exactly (Z = -0.44794, p = .6729). On 151 of our configuration-vs-mean-baseline tests (per cell, up to 10 significant plus 10 random, single and combined), Z correlates 1.000 between the two, median absolute difference 0.001, max 0.03. The two agree on p < .05 in 150 of 151 tests. The exception sits on the line: p = .0491 in Python vs .0504 in R. (`14_export_for_clusrank.py`, `15_clusrank.R`, output `derived/clusrank_compare.csv`.) So the test function is not the reason Table 6 doesn't reproduce.

## Results from the full grid (all 2,592 jobs)

All cells complete, 432 configs each. Final run of `06_analyze.py` on 2026-11-04.

8. **The paper's headline test reproduces.** Wilcoxon across configs, combined vs single (one-sided):

   | Target | Held-out | Paper W (n = 432) | Ours W (n = 432) | Ours p |
   |---|---|---|---|---|
   | Sleep | CrossCheck | 53,200, p = .007 | **53,200** | .007 |
   | Sleep | StudentLife | 63,089, p < .001 | **63,089** | < .001 |
   | Stress | CrossCheck | 55,373, p < .001 | **55,373** | < .001 |
   | Stress | StudentLife | n.s. | 45,740 | .65 |

   All three published W values match exactly. So our rebuilt pipeline gives the same per-config MAEs they had, down to the ranks.

9. **With people as the unit, the combined-data advantage mostly disappears.** Same comparison, but averaging each person's error over configs and testing across people (51 CrossCheck, 15 or 9 StudentLife). Only CrossCheck stress stays significant (p = .013, MAE gain 0.011 on a 0-3 scale). CrossCheck sleep p = .33 (gain 0.001), StudentLife sleep p = .21, StudentLife stress p = .59 (combined slightly worse).

10. **No config beats a median baseline. None, in any cell.** Share of the 432 configs that beat each baseline (clustered Wilcoxon, p < .05, no correction):

    | Target | Held-out | Single vs mean | Combined vs mean | Single vs median | Combined vs median | Near-constant |
    |---|---|---|---|---|---|---|
    | Sleep | CrossCheck | 4.2% | 4.4% | 0% | 0% | 13.4% |
    | Sleep | StudentLife | 10.2% | 10.6% | 0% | 0% | 11.3% |
    | Stress | CrossCheck | 4.2% | 4.9% | 0% | 0% | 13.9% |
    | Stress | StudentLife | 1.6% | 0.9% | 0% | 0% | 11.8% |

    About 1 in 8 configs barely varies its predictions within a person (SD < 0.05), which fits finding 5.

11. **Picking a config honestly doesn't beat the median either.** For each held-out person, we picked the config with the lowest error on everyone else, then scored it on that person:

    | Target | Held-out | Single | Combined | Mean baseline | Median baseline |
    |---|---|---|---|---|---|
    | Sleep | CrossCheck | 0.765 | 0.765 | 0.788 | 0.764 |
    | Sleep | StudentLife | 0.609 | 0.609 | 0.648 | 0.607 |
    | Stress | CrossCheck | 0.767 | 0.732 | 0.801 | 0.797 |
    | Stress | StudentLife | 0.703 | 0.667 | 0.729 | 0.665 |

    The selected models beat the mean baseline for sleep (p = .02 and .002), but they tie or lose to the median baseline everywhere (all p > .5). Combined is never significantly better than single (p = .32 to .91). For CrossCheck stress, combined has a lower average (0.732 vs 0.767), but per-person differences mostly go the other way (signed-rank p = .91), so a few people carry that gap. For sleep, the "best" model is effectively a median predictor.

12. **One part does not reproduce: Table 6 counts for CrossCheck.** The paper reports that combined training beat the mean baseline in 67 of 432 configs (16%) for CrossCheck sleep and 86 (20%) for CrossCheck stress. Single-study numbers were 24 (6%) and 28 (6%). We get 4.4% and 4.9% combined, 4.2% and 4.2% single. StudentLife is closer (paper 8% / 4% combined, ours 10.6% / 0.9%). Our per-config MAEs match theirs (finding 8: all three W values are identical), and our `rosner_test` copies theirs. Shuffling row order or averaging tied ranks moves the counts by at most one config in one cell (StudentLife stress, 4 vs 5 of 432) and leaves CrossCheck unchanged (`11_rosner_order.py`). We don't know the cause yet. The shipped `run_cv.py` can't run (finding 2), so the published numbers came from code we haven't seen, and that's the obvious place to look. Worth asking the authors rather than guessing.

    Also from the notebook: the BH correction (q = .25) is applied over all four cells pooled, not within each cell.

## Bottom line so far

The paper's main statistic reproduces, but it rests on treating 432 correlated configs as independent. Tested across people, or against a median baseline (the natural baseline for MAE), the evidence that these sensor models predict next-day sleep or stress (or that pooling studies helps) mostly goes away. The one exception is a small combined-data gain for CrossCheck stress. The self-report sleep correction is a method flaw but doesn't change results (finding 3).
