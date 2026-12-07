# temperature softmax -> top-k -> top-p (nucleus). Run: ruby sample.rb
def softmax(l, t)
  z = l.map { |x| x / t }
  m = z.max
  e = z.map { |x| Math.exp(x - m) }
  s = e.sum
  e.map { |x| x / s }
end

def renorm(p)
  s = p.sum
  p.map { |x| x / s }
end

def order_desc(p) = (0...p.size).sort_by { |i| [-p[i], i] }

def top_k(p, k)
  kth = p[order_desc(p)[k - 1]]
  renorm(p.map { |x| x >= kth ? x : 0.0 })
end

def top_p(p, tp)
  o = order_desc(p)
  cum = 0.0
  cutoff = p.size
  o.each_with_index do |i, r|
    cum += p[i]
    if cum >= tp
      cutoff = r + 1
      break
    end
  end
  keep = o.first(cutoff)
  renorm(p.each_with_index.map { |x, i| keep.include?(i) ? x : 0.0 })
end

p_ = top_p(top_k(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9)
puts p_.map { |x| format("%.6f", x) }.join(" ")
