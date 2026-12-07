// temperature softmax -> top-k -> top-p (nucleus). Run: dart run sample.dart
import 'dart:math';

List<double> softmax(List<double> l, double t) {
  final z = l.map((x) => x / t).toList();
  final m = z.reduce(max);
  final e = z.map((x) => exp(x - m)).toList();
  final s = e.reduce((a, b) => a + b);
  return e.map((x) => x / s).toList();
}

List<double> renorm(List<double> p) {
  final s = p.reduce((a, b) => a + b);
  return p.map((x) => x / s).toList();
}

List<int> orderDesc(List<double> p) {
  final o = List<int>.generate(p.length, (i) => i);
  o.sort((a, b) {
    final c = p[b].compareTo(p[a]);
    return c != 0 ? c : a.compareTo(b);
  });
  return o;
}

List<double> topK(List<double> p, int k) {
  final kth = p[orderDesc(p)[k - 1]];
  return renorm(p.map((x) => x >= kth ? x : 0.0).toList());
}

List<double> topP(List<double> p, double tp) {
  final o = orderDesc(p);
  var cum = 0.0;
  var cutoff = p.length;
  for (var r = 0; r < o.length; r++) {
    cum += p[o[r]];
    if (cum >= tp) {
      cutoff = r + 1;
      break;
    }
  }
  final keep = o.take(cutoff).toSet();
  return renorm([for (var i = 0; i < p.length; i++) keep.contains(i) ? p[i] : 0.0]);
}

void main() {
  final p = topP(topK(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9);
  print(p.map((x) => x.toStringAsFixed(6)).join(' '));
}
