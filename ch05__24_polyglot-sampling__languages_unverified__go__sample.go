// temperature softmax -> top-k -> top-p (nucleus). Run: go run sample.go
package main

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

func softmax(l []float64, t float64) []float64 {
	z := make([]float64, len(l))
	m := math.Inf(-1)
	for i, x := range l {
		z[i] = x / t
		if z[i] > m {
			m = z[i]
		}
	}
	s := 0.0
	for i := range z {
		z[i] = math.Exp(z[i] - m)
		s += z[i]
	}
	for i := range z {
		z[i] /= s
	}
	return z
}

func renorm(p []float64) {
	s := 0.0
	for _, x := range p {
		s += x
	}
	for i := range p {
		p[i] /= s
	}
}

func orderDesc(p []float64) []int {
	o := make([]int, len(p))
	for i := range o {
		o[i] = i
	}
	sort.SliceStable(o, func(a, b int) bool { return p[o[a]] > p[o[b]] })
	return o
}

func topK(p []float64, k int) {
	kth := p[orderDesc(p)[k-1]]
	for i := range p {
		if p[i] < kth {
			p[i] = 0
		}
	}
	renorm(p)
}

func topP(p []float64, tp float64) {
	o := orderDesc(p)
	cutoff, cum := len(p), 0.0
	for r, i := range o {
		cum += p[i]
		if cum >= tp {
			cutoff = r + 1
			break
		}
	}
	keep := make([]bool, len(p))
	for _, i := range o[:cutoff] {
		keep[i] = true
	}
	for i := range p {
		if !keep[i] {
			p[i] = 0
		}
	}
	renorm(p)
}

func main() {
	p := softmax([]float64{2.0, 1.0, 0.1, -1.0, 0.5, 3.0}, 1.0)
	topK(p, 4)
	topP(p, 0.9)
	out := make([]string, len(p))
	for i, x := range p {
		out[i] = fmt.Sprintf("%.6f", x)
	}
	fmt.Println(strings.Join(out, " "))
}
