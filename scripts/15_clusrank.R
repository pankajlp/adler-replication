# 15_clusrank.R
#
# Runs clusrank::clusWilcox.test (Rosner-Glynn-Lee, paired, one-sided
# "greater") on the daily absolute-error differences exported by
# 14_export_for_clusrank.py, and compares with our Python rosner_test.
# Also reruns the crsdUnb check from the upstream docstring.
suppressMessages(library(clusrank))
args <- commandArgs(trailingOnly = TRUE)
root <- args[1]

data(crsdUnb)
ref <- clusWilcox.test(z, cluster = id, data = crsdUnb, paired = TRUE, alternative = "greater", method = "rgl")
cat(sprintf("crsdUnb: Z = %.5f, p = %.4f (upstream docstring: Z = -0.44794, p = 0.6729)\n",
            ref$statistic, ref$p.value))

d <- read.csv(gzfile(file.path(root, "derived", "clusrank_input.csv.gz")))
d$diff <- d$base_ae - d$ae
d$key <- paste(d$target, d$dataset, d$train, d$config, sep = "|")
res <- do.call(rbind, lapply(split(d, d$key), function(x) {
  x$cl <- as.integer(factor(x$study_id))
  t <- clusWilcox.test(diff, cluster = cl, data = x, paired = TRUE, alternative = "greater", method = "rgl")
  data.frame(key = x$key[1], target = x$target[1], dataset = x$dataset[1], train = x$train[1],
             config = x$config[1], py_W = x$py_W[1], py_p = x$py_p[1],
             r_Z = unname(t$statistic), r_p = t$p.value)
}))
write.csv(res, file.path(root, "derived", "clusrank_compare.csv"), row.names = FALSE)

res$py_sig <- res$py_p < .05
res$r_sig <- res$r_p < .05
cat(sprintf("\n%d tests. Agree on p < .05: %d. Python-only sig: %d. R-only sig: %d\n",
            nrow(res), sum(res$py_sig == res$r_sig), sum(res$py_sig & !res$r_sig), sum(!res$py_sig & res$r_sig)))
cat(sprintf("Correlation of Z: %.3f; median |Z_py - Z_r|: %.3f\n", cor(res$py_W, res$r_Z),
            median(abs(res$py_W - res$r_Z))))
print(aggregate(cbind(py_sig, r_sig) ~ target + dataset + train, data = res, FUN = sum))
