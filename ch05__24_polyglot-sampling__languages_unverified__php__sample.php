<?php
// temperature softmax -> top-k -> top-p (nucleus). Run: php sample.php
function softmax(array $l, float $t): array {
    $z = array_map(fn($x) => $x / $t, $l);
    $m = max($z);
    $e = array_map(fn($x) => exp($x - $m), $z);
    $s = array_sum($e);
    return array_map(fn($x) => $x / $s, $e);
}
function renorm(array $p): array {
    $s = array_sum($p);
    return array_map(fn($x) => $x / $s, $p);
}
function order_desc(array $p): array {
    $o = range(0, count($p) - 1);
    usort($o, fn($a, $b) => ($p[$b] <=> $p[$a]) ?: ($a <=> $b));
    return $o;
}
function top_k(array $p, int $k): array {
    $kth = $p[order_desc($p)[$k - 1]];
    return renorm(array_map(fn($x) => $x >= $kth ? $x : 0.0, $p));
}
function top_p(array $p, float $tp): array {
    $o = order_desc($p);
    $cum = 0.0;
    $cutoff = count($p);
    foreach ($o as $r => $i) {
        $cum += $p[$i];
        if ($cum >= $tp) { $cutoff = $r + 1; break; }
    }
    $keep = array_flip(array_slice($o, 0, $cutoff));
    $out = [];
    foreach ($p as $i => $x) $out[] = isset($keep[$i]) ? $x : 0.0;
    return renorm($out);
}

$p = top_p(top_k(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9);
echo implode(" ", array_map(fn($x) => sprintf("%.6f", $x), $p)), "\n";
