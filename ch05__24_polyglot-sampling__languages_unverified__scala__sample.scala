// temperature softmax -> top-k -> top-p (nucleus). Run: scala-cli run sample.scala
object Sample {
  def softmax(l: Array[Double], t: Double): Array[Double] = {
    val z = l.map(_ / t)
    val m = z.max
    val e = z.map(x => math.exp(x - m))
    val s = e.sum
    e.map(_ / s)
  }

  def renorm(p: Array[Double]): Array[Double] = {
    val s = p.sum
    p.map(_ / s)
  }

  def orderDesc(p: Array[Double]): Array[Int] = p.indices.sortBy(i => (-p(i), i)).toArray

  def topK(p: Array[Double], k: Int): Array[Double] = {
    val kth = p(orderDesc(p)(k - 1))
    renorm(p.map(x => if (x >= kth) x else 0.0))
  }

  def topP(p: Array[Double], tp: Double): Array[Double] = {
    val o = orderDesc(p)
    var cum = 0.0
    var cutoff = p.length
    var r = 0
    var done = false
    while (r < o.length && !done) {
      cum += p(o(r))
      if (cum >= tp) { cutoff = r + 1; done = true }
      r += 1
    }
    val keep = o.take(cutoff).toSet
    renorm(p.zipWithIndex.map { case (x, i) => if (keep(i)) x else 0.0 })
  }

  def main(args: Array[String]): Unit = {
    val p = topP(topK(softmax(Array(2.0, 1.0, 0.1, -1.0, 0.5, 3.0), 1.0), 4), 0.9)
    println(p.map(x => "%.6f".formatLocal(java.util.Locale.ROOT, x)).mkString(" "))
  }
}
