# Draft correction for Adler et al. (2022), PLOS ONE 17(4): e0266516

A starting point for the authors, in the usual PLOS correction format. Evidence: `scripts/16_table6_columns.py`, output in `logs/16_table6_columns.log`. All 48 counts in Table 6 reproduce exactly once the labels below are swapped.

---

**Correction**

There are errors in Table 6. The labels of the first and second columns are swapped with those of the third and fourth columns. The columns labelled "ΔMAE BC" and "ΔMAE BS" report the number of models for which combined data outperformed single-study data, and single-study data outperformed combined data, respectively. The columns labelled "ΔMAE SC" and "ΔMAE CS" report the number of models for which combined data, and single-study data, respectively, outperformed the baseline mean model. The counts themselves are correct. Please see the corrected column headings here:

| Original label | Corrected label |
|---|---|
| ΔMAE BC | ΔMAE SC |
| ΔMAE BS | ΔMAE CS |
| ΔMAE SC | ΔMAE BC |
| ΔMAE CS | ΔMAE BS |

The intersection columns are correct as published.

There is an error in the first sentence of the subsection "Combined training data more likely to be predictive than single-study data" in the Results. The correct sentence is: Table 6 shows, out of the 432 hyperparameter combinations tested, that models trained with combined data significantly (α = 0.05) outperformed models trained with single-study data more frequently than the reverse, while combined and single-study data outperformed the baseline mean prediction models at similar rates.

There is an error in the Discussion. The sentence "Sensitivity analyses revealed that the combined data were more likely to improve EMA prediction (Fig 5) compared to single-study data, and were more likely to be predictive (Table 6) over the baseline models" should read: Sensitivity analyses revealed that the combined data were more likely to improve EMA prediction compared to single-study data (Fig 5, Table 6), while combined and single-study data were similarly likely to be predictive over the baseline models (Table 6).

---

Notes for the authors (not part of the correction):

- Counts against the mean baseline, combined vs single: 19 vs 18 (CrossCheck sleep), 46 vs 44 (StudentLife sleep), 21 vs 18 (CrossCheck stress), 4 vs 7 (StudentLife stress).
- The subsection heading "Combined training data more likely to be predictive than single-study data" may also need softening; that is the authors' call.
- The wording above is a suggestion. The authors know best how they want to phrase it.
