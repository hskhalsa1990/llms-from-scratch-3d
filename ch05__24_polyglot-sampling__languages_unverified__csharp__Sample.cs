// temperature softmax -> top-k -> top-p (nucleus). Run: dotnet run  (with the included Sample.csproj)
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

class Sample
{
    static double[] Softmax(double[] l, double t)
    {
        var z = l.Select(x => x / t).ToArray();
        var m = z.Max();
        var e = z.Select(x => Math.Exp(x - m)).ToArray();
        var s = e.Sum();
        return e.Select(x => x / s).ToArray();
    }

    static double[] Renorm(double[] p)
    {
        var s = p.Sum();
        return p.Select(x => x / s).ToArray();
    }

    static int[] OrderDesc(double[] p) =>
        Enumerable.Range(0, p.Length).OrderByDescending(i => p[i]).ThenBy(i => i).ToArray();

    static double[] TopK(double[] p, int k)
    {
        var kth = p[OrderDesc(p)[k - 1]];
        return Renorm(p.Select(x => x >= kth ? x : 0.0).ToArray());
    }

    static double[] TopP(double[] p, double tp)
    {
        var o = OrderDesc(p);
        double cum = 0;
        int cutoff = p.Length;
        for (int r = 0; r < o.Length; r++)
        {
            cum += p[o[r]];
            if (cum >= tp) { cutoff = r + 1; break; }
        }
        var keep = new HashSet<int>(o.Take(cutoff));
        return Renorm(p.Select((x, i) => keep.Contains(i) ? x : 0.0).ToArray());
    }

    static void Main()
    {
        var p = TopP(TopK(Softmax(new[] { 2.0, 1.0, 0.1, -1.0, 0.5, 3.0 }, 1.0), 4), 0.9);
        Console.WriteLine(string.Join(" ", p.Select(x => x.ToString("F6", CultureInfo.InvariantCulture))));
    }
}
