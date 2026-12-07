# temperature softmax -> top-k -> top-p (nucleus). Run: awk -f sample.awk
function order_desc(p, n, o,   i, j) {   # stable insertion sort of indices
    for (i = 1; i <= n; i++) {
        j = i
        while (j > 1 && p[o[j - 1]] < p[i]) { o[j] = o[j - 1]; j-- }
        o[j] = i
    }
}
function renorm(p, n,   i, s) {
    s = 0; for (i = 1; i <= n; i++) s += p[i]
    for (i = 1; i <= n; i++) p[i] /= s
}
BEGIN {
    n = 6; split("2.0 1.0 0.1 -1.0 0.5 3.0", l, " "); t = 1.0
    m = l[1] / t; for (i = 1; i <= n; i++) { z[i] = l[i] / t; if (z[i] > m) m = z[i] }
    s = 0; for (i = 1; i <= n; i++) { p[i] = exp(z[i] - m); s += p[i] }
    for (i = 1; i <= n; i++) p[i] /= s

    order_desc(p, n, o); kth = p[o[4]]                 # top-k, k = 4
    for (i = 1; i <= n; i++) if (p[i] < kth) p[i] = 0
    renorm(p, n)

    order_desc(p, n, o); cum = 0; cutoff = n           # top-p, p = 0.9
    for (r = 1; r <= n; r++) { cum += p[o[r]]; if (cum >= 0.9) { cutoff = r; break } }
    for (i = 1; i <= n; i++) keep[i] = 0
    for (r = 1; r <= cutoff; r++) keep[o[r]] = 1
    for (i = 1; i <= n; i++) if (!keep[i]) p[i] = 0
    renorm(p, n)

    out = ""
    for (i = 1; i <= n; i++) out = out (i > 1 ? " " : "") sprintf("%.6f", p[i])
    print out
}
