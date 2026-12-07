/* temperature softmax -> top-k -> top-p (nucleus). Compile: gcc sample.c -o sample -lm */
#include <math.h>
#include <stdio.h>
#define N 6

static void softmax(const double *l, double t, double *p) {
    double z[N], m = -1e300, s = 0;
    for (int i = 0; i < N; i++) { z[i] = l[i] / t; if (z[i] > m) m = z[i]; }
    for (int i = 0; i < N; i++) { p[i] = exp(z[i] - m); s += p[i]; }
    for (int i = 0; i < N; i++) p[i] /= s;
}

static void order_desc(const double *p, int *o) { /* stable insertion sort of indices */
    for (int i = 0; i < N; i++) {
        int j = i;
        while (j > 0 && p[o[j - 1]] < p[i]) { o[j] = o[j - 1]; j--; }
        o[j] = i;
    }
}

static void renorm(double *p) {
    double s = 0;
    for (int i = 0; i < N; i++) s += p[i];
    for (int i = 0; i < N; i++) p[i] /= s;
}

static void top_k(double *p, int k) {
    int o[N]; order_desc(p, o);
    double kth = p[o[k - 1]];
    for (int i = 0; i < N; i++) if (p[i] < kth) p[i] = 0.0;
    renorm(p);
}

static void top_p(double *p, double tp) {
    int o[N], cutoff = N; order_desc(p, o);
    double cum = 0;
    for (int r = 0; r < N; r++) { cum += p[o[r]]; if (cum >= tp) { cutoff = r + 1; break; } }
    int keep[N] = {0};
    for (int r = 0; r < cutoff; r++) keep[o[r]] = 1;
    for (int i = 0; i < N; i++) if (!keep[i]) p[i] = 0.0;
    renorm(p);
}

int main(void) {
    double logits[N] = {2.0, 1.0, 0.1, -1.0, 0.5, 3.0}, p[N];
    softmax(logits, 1.0, p);
    top_k(p, 4);
    top_p(p, 0.9);
    for (int i = 0; i < N; i++) printf(i ? " %.6f" : "%.6f", p[i]);
    printf("\n");
    return 0;
}
