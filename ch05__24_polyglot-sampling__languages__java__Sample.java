// temperature softmax -> top-k -> top-p (nucleus). Run: java Sample.java
import java.util.*;

public class Sample {
    static double[] softmax(double[] l, double t) {
        double[] z = new double[l.length];
        double m = Double.NEGATIVE_INFINITY, s = 0;
        for (int i = 0; i < l.length; i++) { z[i] = l[i] / t; m = Math.max(m, z[i]); }
        for (int i = 0; i < z.length; i++) { z[i] = Math.exp(z[i] - m); s += z[i]; }
        for (int i = 0; i < z.length; i++) z[i] /= s;
        return z;
    }

    static void renorm(double[] p) {
        double s = 0;
        for (double x : p) s += x;
        for (int i = 0; i < p.length; i++) p[i] /= s;
    }

    static Integer[] orderDesc(double[] p) {
        Integer[] o = new Integer[p.length];
        for (int i = 0; i < o.length; i++) o[i] = i;
        Arrays.sort(o, (a, b) -> Double.compare(p[b], p[a])); // stable (TimSort)
        return o;
    }

    static void topK(double[] p, int k) {
        double kth = p[orderDesc(p)[k - 1]];
        for (int i = 0; i < p.length; i++) if (p[i] < kth) p[i] = 0.0;
        renorm(p);
    }

    static void topP(double[] p, double tp) {
        Integer[] o = orderDesc(p);
        int cutoff = p.length;
        double cum = 0;
        for (int r = 0; r < o.length; r++) { cum += p[o[r]]; if (cum >= tp) { cutoff = r + 1; break; } }
        boolean[] keep = new boolean[p.length];
        for (int r = 0; r < cutoff; r++) keep[o[r]] = true;
        for (int i = 0; i < p.length; i++) if (!keep[i]) p[i] = 0.0;
        renorm(p);
    }

    public static void main(String[] args) {
        double[] p = softmax(new double[]{2.0, 1.0, 0.1, -1.0, 0.5, 3.0}, 1.0);
        topK(p, 4);
        topP(p, 0.9);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < p.length; i++) sb.append(i > 0 ? " " : "").append(String.format(Locale.ROOT, "%.6f", p[i]));
        System.out.println(sb);
    }
}
