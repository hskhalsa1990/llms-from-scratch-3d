# temperature softmax -> top-k -> top-p (nucleus). Run: julia sample.jl
using Printf

softmax(l, t) = (z = l ./ t; e = exp.(z .- maximum(z)); e ./ sum(e))
renorm(p) = p ./ sum(p)
order_desc(p) = sortperm(p; rev = true, alg = MergeSort)

function top_k(p, k)
    kth = p[order_desc(p)[k]]
    renorm([x >= kth ? x : 0.0 for x in p])
end

function top_p(p, tp)
    o = order_desc(p)
    cum, cutoff = 0.0, length(p)
    for (r, i) in enumerate(o)
        cum += p[i]
        if cum >= tp
            cutoff = r
            break
        end
    end
    keep = Set(o[1:cutoff])
    renorm([i in keep ? p[i] : 0.0 for i in eachindex(p)])
end

p = top_p(top_k(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9)
println(join([@sprintf("%.6f", x) for x in p], " "))
