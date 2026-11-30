# Draft correction for Adler et al. (2022), PLOS ONE 17(4): e0266516

A starting point for the authors, in the usual PLOS correction format. Revised 2026-11-30: limited to the column labels, since the Results sentence holds under the BH correction (see notes). Evidence: `scripts/16_table6_columns.py`, output in `logs/16_table6_columns.log`. All 48 counts in Table 6 reproduce exactly once the labels below are swapped.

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

---

Notes for the authors (not part of the correction):

- Counts against the mean baseline, combined vs single. Uncorrected: 19 vs 18 (CrossCheck sleep), 46 vs 44 (StudentLife sleep), 21 vs 18 (CrossCheck stress), 4 vs 7 (StudentLife stress). With BH (FDR 25%): 11 vs 2, 29 vs 0, 6 vs 0, 0 vs 0. So the Results sentence holds under BH; the authors may still want to say which counts it refers to.
- The wording above is a suggestion. The authors know best how they want to phrase it.
