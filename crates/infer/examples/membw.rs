//! Decode matvec over many distinct matrices (no cache reuse): real DRAM rate.
use std::time::Instant;

use catsy_infer::gguf::DType;
use catsy_infer::packed::{self, Packed, PairedActs};
use catsy_infer::quant::Matrix;

fn main() {
    catsy_infer::pool::Pool::global().pin_caller();
    let (rows, cols, n) = (12288, 1536, 30); // 30 × 10.6 MB = 318 MB of Q4_0
    let bs = 18;
    let datas: Vec<Vec<u8>> = (0..n).map(|k| (0..rows * cols / 32 * bs).map(|i| if i % bs == 1 { 0x2c } else { ((i * 37 + k) ^ (i >> 5)) as u8 }).collect()).collect();
    let mats: Vec<Matrix> = datas.iter().map(|d| Matrix { dtype: DType::Q4_0, rows, cols, data: d }).collect();
    let packs: Vec<Packed> = if packed::available() { mats.iter().filter_map(Packed::pack).collect() } else { vec![] };
    let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 / 13.0 - 0.5).collect();
    let bytes = (rows * cols / 32 * bs * n) as f64;
    for round in 0..3 {
        let t = Instant::now();
        let mut ys = vec![vec![]];
        for m in &mats {
            m.matmul(&[&x], &mut ys);
        }
        let s = t.elapsed().as_secs_f64();
        let mut line = format!("round {round}: sdot {:.1} ms, {:.1} GB/s", s * 1e3, bytes / s / 1e9);
        if !packs.is_empty() {
            let t = Instant::now();
            let mut out = vec![];
            for p in &packs {
                packed::matmul_many(&[p], &PairedActs::new(&[&x]), &mut [&mut out]);
            }
            let s = t.elapsed().as_secs_f64();
            line += &format!(" | i8mm {:.1} ms, {:.1} GB/s", s * 1e3, bytes / s / 1e9);
        }
        println!("{line}");
    }
}
