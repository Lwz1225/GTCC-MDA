3-seed average ROC and PR curves

Seeds: 42, 2024, 3407. Five folds per seed.
Each seed curve is the interpolated five-fold mean; the exported curve is the mean of those 3 seed curves.
datasetN_mean_roc.csv: FPR,TPR (two columns, mean coordinates only).
datasetN_mean_pr.csv: Recall,Precision (two columns, mean coordinates only).
mean_roc_curves.csv and mean_pr_curves.csv: common coordinate plus one mean curve for each selected dataset.
All coordinates are fractions on [0,1]. No smoothing or point exclusion is applied.
Shading, if shown, is clipped mean +/- 1 sample SD between the 3 seed curves, not a confidence interval.
AUC/AUPR legend scores are means of the recorded seed-level five-fold scores; they are not integrals of mean curves.
Original per-seed curves, pointwise SD and bounds remain in the source curve directory; source files are unchanged.
No model training was run to produce these exports.
