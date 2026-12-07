# temperature softmax -> top-k -> top-p (nucleus). Run: Rscript sample.R
softmax <- function(l, t) { z <- l / t; e <- exp(z - max(z)); e / sum(e) }
renorm <- function(p) p / sum(p)
order_desc <- function(p) order(-p, seq_along(p))

top_k <- function(p, k) {
  kth <- p[order_desc(p)[k]]
  renorm(ifelse(p >= kth, p, 0))
}

top_p <- function(p, tp) {
  o <- order_desc(p)
  idx <- which(cumsum(p[o]) >= tp)
  cutoff <- if (length(idx)) idx[1] else length(p)
  keep <- o[seq_len(cutoff)]
  q <- ifelse(seq_along(p) %in% keep, p, 0)
  renorm(q)
}

p <- top_p(top_k(softmax(c(2.0, 1.0, 0.1, -1.0, 0.5, 3.0), 1.0), 4), 0.9)
cat(paste(sprintf("%.6f", p), collapse = " "), "\n", sep = "")
