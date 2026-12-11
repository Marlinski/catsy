//! Kernel throughput and packed-vs-plain agreement.
use std::time::Instant;

use catsy_infer::gguf::DType;
use catsy_infer::packed::{self, Packed, PairedActs};
use catsy_infer::quant::Matrix;

fn time(iters: usize, mut f: impl FnMut()) -> f64 {
    f();
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    t.elapsed().as_secs_f64() / iters as f64
}

fn main() {
    catsy_infer::pool::Pool::global().pin_caller();
    println!("cores {:?}", catsy_infer::pool::performance_cores());
    let (rows, cols) = (6144, 1536);
    for dtype in [DType::Q4_0, DType::Q8_0] {
        let bs = dtype.block().1;
        let data: Vec<u8> = (0..rows * cols / 32 * bs).map(|i| if i % bs == 1 { 0x2c } else { ((i * 37) ^ (i >> 5)) as u8 }).collect();
        let m = Matrix { dtype, rows, cols, data: &data };
        let p = if packed::available() { Packed::pack(&m) } else { None };
        println!("{dtype:?} {rows}x{cols}  i8mm packed: {}", p.is_some());
        for &nt in &[1usize, 2, 4, 16, 64] {
            let xs: Vec<Vec<f32>> = (0..nt).map(|t| (0..cols).map(|i| ((i * 7 + t * 3) % 13) as f32 / 13.0 - 0.5).collect()).collect();
            let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
            let iters = (400 / nt).max(8);
            let mut ys = vec![vec![]; nt];
            let s = time(iters, || m.matmul(&refs, &mut ys));
            let gm = |s: f64| (rows * cols * nt) as f64 / s / 1e9;
            let mut line = format!("  tokens {nt:>3}: sdot {:>7.3} ms {:>6.1} GMAC/s", s * 1e3, gm(s));
            if let Some(p) = &p {
                let mut out = vec![];
                let s2 = time(iters, || packed::matmul_many(&[p], &PairedActs::new(&refs), &mut [&mut out]));
                let err = ys.iter().zip(&out).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + x.abs()))).fold(0f32, f32::max);
                line += &format!(" | i8mm {:>7.3} ms {:>6.1} GMAC/s  (max rel diff {err:.1e})", s2 * 1e3, gm(s2));
            }
            println!("{line}");
        }
    }
}
