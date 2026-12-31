# Call the public CRAN sensitivity API on the exact shared paired sample.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L)
options(digits = 17)
data <- as.matrix(read.csv(args[[1L]], header = FALSE))
d <- as.integer(args[[2L]])
stopifnot(d >= 2L, ncol(data) > d)
X <- data[, seq_len(d), drop = FALSE]
colnames(X) <- paste0("x", seq_len(d))
Y <- data[, seq.int(d + 1L, ncol(data)), drop = FALSE]
result <- matrix(NA_real_, nrow = ncol(Y), ncol = d)

for (j in seq_len(ncol(Y))) {
  fit <- sensitivity::sobolrank(model = NULL, X = X, nboot = 0)
  fit <- sensitivity::tell(fit, y = Y[, j])
  result[j, ] <- as.numeric(fit$S[["original"]])
}

write.table(result, file = args[[3L]], sep = ",",
            row.names = FALSE, col.names = FALSE, quote = FALSE)
