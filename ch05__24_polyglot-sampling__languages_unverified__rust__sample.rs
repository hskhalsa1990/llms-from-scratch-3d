// temperature softmax -> top-k -> top-p (nucleus). Run: rustc sample.rs -o sample && ./sample
fn softmax(l: &[f64], t: f64) -> Vec<f64> {
    let z: Vec<f64> = l.iter().map(|x| x / t).collect();
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

fn renorm(p: &mut Vec<f64>) {
    let s: f64 = p.iter().sum();
    for x in p.iter_mut() {
        *x /= s;
    }
}

fn order_desc(p: &[f64]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..p.len()).collect();
    o.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap()); // stable
    o
}

fn top_k(p: &mut Vec<f64>, k: usize) {
    let o = order_desc(p);
    let kth = p[o[k - 1]];
    for x in p.iter_mut() {
        if *x < kth {
            *x = 0.0;
        }
    }
    renorm(p);
}

fn top_p(p: &mut Vec<f64>, tp: f64) {
    let o = order_desc(p);
    let (mut cutoff, mut cum) = (p.len(), 0.0);
    for (r, &i) in o.iter().enumerate() {
        cum += p[i];
        if cum >= tp {
            cutoff = r + 1;
            break;
        }
    }
    let mut keep = vec![false; p.len()];
    for &i in &o[..cutoff] {
        keep[i] = true;
    }
    for i in 0..p.len() {
        if !keep[i] {
            p[i] = 0.0;
        }
    }
    renorm(p);
}

fn main() {
    let mut p = softmax(&[2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0);
    top_k(&mut p, 4);
    top_p(&mut p, 0.9);
    let out: Vec<String> = p.iter().map(|x| format!("{:.6}", x)).collect();
    println!("{}", out.join(" "));
}
