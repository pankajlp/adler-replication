# Re-testing Adler et al. (2022): does pooling mobile sensing studies improve symptom prediction?

A full reproduction and reanalysis of:

> Adler, D. A., Wang, F., Mohr, D. C., & Choudhury, T. (2022). Machine learning for passive mental health symptom prediction: Generalization across different longitudinal mobile sensing studies. *PLOS ONE*, 17(4), e0266516. https://doi.org/10.1371/journal.pone.0266516

The original authors released their cleaned data and code ([CornellPACLab/data_heterogeneity](https://github.com/CornellPACLab/data_heterogeneity)), which is what made this possible.

## Short version

- **The headline test reproduces exactly.** All three published Wilcoxon statistics for combined vs single-study training match to the digit (W = 53,200, 63,089, 55,373).
- **Tested across people instead of across 432 correlated hyperparameter configs**, the combined-data advantage is significant in 1 of 4 cells (CrossCheck stress, 0.011 MAE on a 0 to 3 scale).
- **No configuration beats a training-median baseline** in any cell. The paper's mean baseline is weaker under MAE.
- **A configuration chosen without the test person ties the median baseline**, and combined training is not significantly better than single.
- **The StudentLife sleep self-report correction** uses held-out participants' survey answers but does not change the results.
- **Table 6 reproduces exactly** (all 48 counts) once two pairs of column labels are swapped. The 16 to 20% figures are configurations where combined beat single-study training; against the mean baseline, combined and single succeed about equally often uncorrected, and combined more often after BH correction.

Details and every number: [FINDINGS.md](FINDINGS.md). Saved outputs of every analysis: [logs/](logs/).

## Layout

| Path | What |
| --- | --- |
| `scripts/prep.py`, `scripts/model.py` | Re-implementation of the original data prep, LOSO split, scaling, SMOTE, neighbor selection and GBT |
| `scripts/01`–`04` | Sanity checks (sample sizes, broken arg list), sleep offset check, mean vs median baselines |
| `scripts/05_run_grid.py` | Full 2,592-run grid (3 training sets x 2 targets x 432 configs), resumable |
| `scripts/06_analyze.py` | All main analyses: reproduction, per-config and per-person tests, baselines, config selection without the test person |
| `scripts/07`–`10` | StudentLife sleep rebuilt from raw phone-lock data, uncorrected grid, comparison |
| `scripts/11_rosner_order.py`, `14`–`15` | Clustered Wilcoxon checks: tie/order sensitivity and agreement with R `clusrank` |
| `scripts/12`–`13` | Figures 1 and 2 |
| `scripts/16_table6_columns.py` | Table 6 reproduced, with the column-label check |
| `scripts/17_clustered_person_config.py` | Combined vs single with every person x config result, clustered by person |
| `derived/grid/`, `derived/grid_uncorrected/` | Per-run predictions for every person-day (4,320 files) |
| `derived/*.csv` | Analysis outputs |
| `CORRECTION_DRAFT.md` | Suggested wording for a Table 6 correction, for the authors |
| `logs/` | Grid run logs and the printed output of each analysis script |
| `figures/` | Figures with draft captions |

## Reproducing

1. Clone the original repo into `upstream/data_heterogeneity` and check out commit `21a765b`. Only its CSV files are read; none of its code is run.
2. Python 3.10: `pip install -r requirements.txt`.
3. From `scripts/`: run `05_run_grid.py 14` (about 30 hours on 14 cores), then `06_analyze.py`. The per-run predictions in `derived/grid/` are included, so step 3 can start at `06_analyze.py` and take about a minute.
4. For the sleep reanalysis, download the StudentLife dataset (Zenodo record 3529253) into `raw/studentlife_zenodo/`, then run `07` to `10`.
5. For the R check: install `clusrank` 1.0.4 and run `Rscript scripts/15_clusrank.R <repo root>`.

## Status

The original authors have been contacted, and this reanalysis is being shared with them before anything is published.
