**Figure 1. Models chosen without the test person do no better than predicting the training median.**

Each dot is one held-out person. The y-axis is that person's MAE minus their MAE under a training-median baseline, so 0 means "no better than the median" and values above 0 mean worse. For each person, the selected model is the configuration (of 432) with the lowest mean error across all *other* people, trained on the single study (blue) or on both studies combined (orange). Large markers show the mean with a 95% confidence interval.

For sleep, both selected models land on 0 for every person: the chosen configuration is in effect a median predictor. The paper's mean baseline (gray) is slightly worse than the median (+0.024 and +0.041 MAE), which is why models appear to beat it. For CrossCheck stress, the selected models do move away from the median, but about as many people get much worse as get much better (mean −0.031 single, −0.065 combined; Wilcoxon vs median p = .53 for both). For StudentLife stress (n = 9), neither model beats the median.

Source: `scripts/12_figure1.py`, data `derived/lopo_selection.csv`.
