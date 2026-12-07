// temperature softmax -> top-k -> top-p (nucleus). Run: swiftc sample.swift -o sample && ./sample
import Foundation

func softmax(_ l: [Double], _ t: Double) -> [Double] {
    let z = l.map { $0 / t }
    let m = z.max()!
    let e = z.map { exp($0 - m) }
    let s = e.reduce(0, +)
    return e.map { $0 / s }
}

func renorm(_ p: [Double]) -> [Double] {
    let s = p.reduce(0, +)
    return p.map { $0 / s }
}

func orderDesc(_ p: [Double]) -> [Int] {
    (0..<p.count).sorted { p[$0] != p[$1] ? p[$0] > p[$1] : $0 < $1 }
}

func topK(_ p: [Double], _ k: Int) -> [Double] {
    let kth = p[orderDesc(p)[k - 1]]
    return renorm(p.map { $0 >= kth ? $0 : 0.0 })
}

func topP(_ p: [Double], _ tp: Double) -> [Double] {
    let o = orderDesc(p)
    var cum = 0.0
    var cutoff = p.count
    for (r, i) in o.enumerated() {
        cum += p[i]
        if cum >= tp { cutoff = r + 1; break }
    }
    let keep = Set(o.prefix(cutoff))
    return renorm(p.enumerated().map { keep.contains($0.offset) ? $0.element : 0.0 })
}

let p = topP(topK(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9)
print(p.map { String(format: "%.6f", $0) }.joined(separator: " "))
