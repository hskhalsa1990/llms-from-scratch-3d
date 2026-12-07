// temperature softmax -> top-k -> top-p (nucleus). Compile: g++ -std=c++17 sample.cpp -o sample
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

using Vec = std::vector<double>;

Vec softmax(const Vec &l, double t) {
    Vec z(l.size());
    for (size_t i = 0; i < l.size(); i++) z[i] = l[i] / t;
    double m = *std::max_element(z.begin(), z.end()), s = 0;
    for (auto &x : z) { x = std::exp(x - m); s += x; }
    for (auto &x : z) x /= s;
    return z;
}

void renorm(Vec &p) {
    double s = std::accumulate(p.begin(), p.end(), 0.0);
    for (auto &x : p) x /= s;
}

std::vector<int> order_desc(const Vec &p) {
    std::vector<int> o(p.size());
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return p[a] > p[b]; });
    return o;
}

void top_k(Vec &p, size_t k) {
    double kth = p[order_desc(p)[k - 1]];
    for (auto &x : p) if (x < kth) x = 0.0;
    renorm(p);
}

void top_p(Vec &p, double tp) {
    auto o = order_desc(p);
    size_t cutoff = p.size();
    double cum = 0;
    for (size_t r = 0; r < o.size(); r++) { cum += p[o[r]]; if (cum >= tp) { cutoff = r + 1; break; } }
    std::vector<bool> keep(p.size(), false);
    for (size_t r = 0; r < cutoff; r++) keep[o[r]] = true;
    for (size_t i = 0; i < p.size(); i++) if (!keep[i]) p[i] = 0.0;
    renorm(p);
}

int main() {
    Vec p = softmax({2.0, 1.0, 0.1, -1.0, 0.5, 3.0}, 1.0);
    top_k(p, 4);
    top_p(p, 0.9);
    for (size_t i = 0; i < p.size(); i++) std::printf(i ? " %.6f" : "%.6f", p[i]);
    std::printf("\n");
}
