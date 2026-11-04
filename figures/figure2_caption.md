**Figure 2. The same average gain, tested at two units of analysis.**

Each panel compares training on one study with training on both, for the people held out from that study. Above 0 means combined training gave lower error. Gray: one dot per hyperparameter configuration (n = 432), its error averaged over people. This is the unit the original paper tested (W = 53,200, 63,089 and 55,373, reproduced exactly). Blue: one dot per held-out person, their error averaged over the same 432 configurations.

The mean difference is identical at both units by construction (large markers), but the evidence is not. The 432 configurations are fit to the same people and are highly correlated, so treating them as independent samples makes a tiny average gain look certain (p = .007 for CrossCheck sleep, where the gain is 0.0006 MAE). Counted across people, the gain is significant only for CrossCheck stress (0.011 MAE, p = .013). StudentLife sleep (n = 15) and both StudentLife cells have too few people to tell.

Source: `scripts/13_figure2.py`; data `derived/config_tests.csv` and `derived/person_diffs.csv`.
