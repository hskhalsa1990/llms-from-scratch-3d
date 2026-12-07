// temperature softmax -> top-k -> top-p (nucleus). Run: npx ts-node sample.ts
const softmax = (l: number[], t: number): number[] => {
  const z = l.map((x) => x / t), m = Math.max(...z);
  const e = z.map((x) => Math.exp(x - m)), s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
};
const renorm = (p: number[]): number[] => {
  const s = p.reduce((a, b) => a + b, 0);
  return p.map((x) => x / s);
};
const orderDesc = (p: number[]): number[] =>
  p.map((_, i) => i).sort((a, b) => p[b] - p[a] || a - b);

const topK = (p: number[], k: number): number[] => {
  const kth = p[orderDesc(p)[k - 1]];
  return renorm(p.map((x) => (x >= kth ? x : 0)));
};
const topP = (p: number[], tp: number): number[] => {
  const o = orderDesc(p);
  let cum = 0, cutoff = p.length;
  for (let r = 0; r < o.length; r++) {
    cum += p[o[r]];
    if (cum >= tp) { cutoff = r + 1; break; }
  }
  const keep = new Set<number>(o.slice(0, cutoff));
  return renorm(p.map((x, i) => (keep.has(i) ? x : 0)));
};

const probs = topP(topK(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9);
console.log(probs.map((x) => x.toFixed(6)).join(" "));
