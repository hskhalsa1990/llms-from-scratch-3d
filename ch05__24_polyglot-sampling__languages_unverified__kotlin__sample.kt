// temperature softmax -> top-k -> top-p (nucleus).
// Run: kotlinc sample.kt -include-runtime -d sample.jar && java -jar sample.jar
import java.util.Locale
import kotlin.math.exp

fun softmax(l: DoubleArray, t: Double): DoubleArray {
    val z = l.map { it / t }
    val m = z.max()
    val e = z.map { exp(it - m) }
    val s = e.sum()
    return e.map { it / s }.toDoubleArray()
}

fun renorm(p: DoubleArray) {
    val s = p.sum()
    for (i in p.indices) p[i] /= s
}

fun orderDesc(p: DoubleArray): List<Int> = p.indices.sortedWith(compareBy({ -p[it] }, { it }))

fun topK(p: DoubleArray, k: Int) {
    val kth = p[orderDesc(p)[k - 1]]
    for (i in p.indices) if (p[i] < kth) p[i] = 0.0
    renorm(p)
}

fun topP(p: DoubleArray, tp: Double) {
    val o = orderDesc(p)
    var cum = 0.0
    var cutoff = p.size
    for ((r, i) in o.withIndex()) {
        cum += p[i]
        if (cum >= tp) { cutoff = r + 1; break }
    }
    val keep = o.take(cutoff).toSet()
    for (i in p.indices) if (i !in keep) p[i] = 0.0
    renorm(p)
}

fun main() {
    val p = softmax(doubleArrayOf(2.0, 1.0, 0.1, -1.0, 0.5, 3.0), 1.0)
    topK(p, 4)
    topP(p, 0.9)
    println(p.joinToString(" ") { String.format(Locale.ROOT, "%.6f", it) })
}
