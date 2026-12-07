#!/usr/bin/perl
# temperature softmax -> top-k -> top-p (nucleus). Run: perl sample.pl
use strict; use warnings;

sub softmax {
    my ($l, $t) = @_;
    my @z = map { $_ / $t } @$l;
    my $m = $z[0]; for (@z) { $m = $_ if $_ > $m }
    my @e = map { exp($_ - $m) } @z;
    my $s = 0; $s += $_ for @e;
    return [ map { $_ / $s } @e ];
}
sub renorm { my $p = shift; my $s = 0; $s += $_ for @$p; return [ map { $_ / $s } @$p ]; }
sub order_desc { my $p = shift; return sort { $p->[$b] <=> $p->[$a] || $a <=> $b } 0 .. $#$p; }

sub top_k {
    my ($p, $k) = @_;
    my @o = order_desc($p);
    my $kth = $p->[ $o[$k - 1] ];
    return renorm([ map { $_ >= $kth ? $_ : 0.0 } @$p ]);
}
sub top_p {
    my ($p, $tp) = @_;
    my @o = order_desc($p);
    my ($cum, $cutoff) = (0.0, scalar @$p);
    for my $r (0 .. $#o) { $cum += $p->[ $o[$r] ]; if ($cum >= $tp) { $cutoff = $r + 1; last } }
    my %keep = map { $_ => 1 } @o[0 .. $cutoff - 1];
    return renorm([ map { $keep{$_} ? $p->[$_] : 0.0 } 0 .. $#$p ]);
}

my $p = top_p(top_k(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9);
print join(" ", map { sprintf("%.6f", $_) } @$p), "\n";
