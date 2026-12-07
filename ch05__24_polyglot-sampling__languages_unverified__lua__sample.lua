-- temperature softmax -> top-k -> top-p (nucleus). Run: lua sample.lua
local function softmax(l, t)
  local z, m = {}, -math.huge
  for i, x in ipairs(l) do z[i] = x / t; if z[i] > m then m = z[i] end end
  local s = 0
  for i = 1, #z do z[i] = math.exp(z[i] - m); s = s + z[i] end
  for i = 1, #z do z[i] = z[i] / s end
  return z
end

local function renorm(p)
  local s = 0
  for _, x in ipairs(p) do s = s + x end
  for i = 1, #p do p[i] = p[i] / s end
end

local function order_desc(p)
  local o = {}
  for i = 1, #p do o[i] = i end
  table.sort(o, function(a, b) if p[a] ~= p[b] then return p[a] > p[b] end return a < b end)
  return o
end

local function top_k(p, k)
  local kth = p[order_desc(p)[k]]
  for i = 1, #p do if p[i] < kth then p[i] = 0.0 end end
  renorm(p)
end

local function top_p(p, tp)
  local o, cum, cutoff = order_desc(p), 0.0, #p
  for r = 1, #o do
    cum = cum + p[o[r]]
    if cum >= tp then cutoff = r; break end
  end
  local keep = {}
  for r = 1, cutoff do keep[o[r]] = true end
  for i = 1, #p do if not keep[i] then p[i] = 0.0 end end
  renorm(p)
end

local p = softmax({2.0, 1.0, 0.1, -1.0, 0.5, 3.0}, 1.0)
top_k(p, 4)
top_p(p, 0.9)
local out = {}
for i, x in ipairs(p) do out[i] = string.format("%.6f", x) end
print(table.concat(out, " "))
