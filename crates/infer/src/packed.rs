//! Weights repacked at load for ARM i8mm (`smmla`: 2 rows × 2 tokens × 8
//! int8 → 2×2 int32 per instruction, twice the work of `sdot`).
//!
//! Layout, per group of 4 rows and per 32-wide block:
//! - `scales[(g * nb + b) * 4 + r]`: f32 scale of row r (no f16 decode in the loop)
//! - `qs`: rows paired as (0,1) and (2,3); each pair stores its values
//!   interleaved 8 at a time, which is exactly the operand shape of `smmla`:
//!   Q4_0: 32 bytes per pair = [r0 b0..8 | r1 b0..8 | r0 b8..16 | r1 b8..16]
//!         (low nibbles give elements 0..16, high nibbles 16..32)
//!   Q8_0: 64 bytes per pair = [r0 e0..8 | r1 e0..8 | r0 e8..16 | r1 e8..16 | ... e24..32]
//!
//! Activations get the same treatment per pair of tokens (decode pairs a
//! token with itself). Everything is read front to back, once.

use crate::gguf::DType;
use crate::pool::Pool;
use crate::quant::{Matrix, QK, SyncPtr, f16_to_f32};

pub struct Packed {
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    scales: Vec<f32>,
    qs: Vec<u8>,
}

/// i8mm is what makes packing worth it; everything else uses the plain kernels.
pub fn available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("i8mm") && std::env::var_os("CATSY_NO_I8MM").is_none()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

impl Packed {
    pub fn pack(m: &Matrix) -> Option<Packed> {
        if !matches!(m.dtype, DType::Q4_0 | DType::Q8_0) || m.rows % 4 != 0 || m.cols % QK != 0 {
            return None;
        }
        let nb = m.cols / QK;
        let groups = m.rows / 4;
        let per_pair = if m.dtype == DType::Q4_0 { 32 } else { 64 };
        let mut scales = vec![0f32; groups * nb * 4];
        let mut qs = vec![0u8; groups * nb * 2 * per_pair];
        let bs = m.dtype.block().1;
        for g in 0..groups {
            let rows: [&[u8]; 4] = std::array::from_fn(|i| m.row(g * 4 + i));
            for b in 0..nb {
                for r in 0..4 {
                    let blk = &rows[r][b * bs..(b + 1) * bs];
                    scales[(g * nb + b) * 4 + r] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                }
                let base = (g * nb + b) * 2 * per_pair;
                for p in 0..2 {
                    let (ra, rb) = (&rows[2 * p][b * bs + 2..(b + 1) * bs], &rows[2 * p + 1][b * bs + 2..(b + 1) * bs]);
                    let dst = &mut qs[base + p * per_pair..base + (p + 1) * per_pair];
                    for (k, chunk) in dst.chunks_mut(16).enumerate() {
                        chunk[..8].copy_from_slice(&ra[k * 8..k * 8 + 8]);
                        chunk[8..].copy_from_slice(&rb[k * 8..k * 8 + 8]);
                    }
                }
            }
        }
        Some(Packed { dtype: m.dtype, rows: m.rows, cols: m.cols, scales, qs })
    }

    pub fn bytes(&self) -> usize {
        self.qs.len() + self.scales.len() * 4
    }
}

/// Activations of a batch, quantized to int8 and interleaved per token pair.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub struct PairedActs {
    pairs: usize,
    nb: usize,
    /// [pair][block][4]: (t0, t1, t0, t1) scales, ready to multiply.
    d: Vec<f32>,
    /// [pair][block][64]: t0/t1 interleaved 8 at a time (smmla B operand).
    q: Vec<i8>,
    n: usize,
}

thread_local! {
    /// Reused buffers: products run hundreds of times per utterance, and
    /// large allocations go straight to mmap/munmap on Android (scudo's
    /// secondary allocator), faulting fresh zeroed pages on every call.
    static SPARE: std::cell::RefCell<(Vec<Vec<f32>>, Vec<Vec<i8>>)> = const { std::cell::RefCell::new((vec![], vec![])) };
}

/// A zeroed f32 buffer of `len`, recycled when possible.
pub(crate) fn take_f32(len: usize) -> Vec<f32> {
    let mut v = SPARE.with(|s| s.borrow_mut().0.pop()).unwrap_or_default();
    v.clear();
    v.resize(len, 0.0);
    v
}

pub(crate) fn give_f32(v: Vec<f32>) {
    SPARE.with(|s| {
        let mut s = s.borrow_mut();
        if s.0.len() < 16 {
            s.0.push(v);
        }
    });
}

fn take_i8(len: usize) -> Vec<i8> {
    let mut v = SPARE.with(|s| s.borrow_mut().1.pop()).unwrap_or_default();
    v.clear();
    v.resize(len, 0);
    v
}

impl Drop for PairedActs {
    fn drop(&mut self) {
        let (d, q) = (std::mem::take(&mut self.d), std::mem::take(&mut self.q));
        give_f32(d);
        SPARE.with(|s| {
            let mut s = s.borrow_mut();
            if s.1.len() < 4 {
                s.1.push(q);
            }
        });
    }
}

impl PairedActs {
    pub fn new(xs: &[&[f32]]) -> Self {
        let n = xs.len();
        let cols = xs[0].len();
        let nb = cols / QK;
        let pairs = n.div_ceil(2);
        let mut d = take_f32(pairs * nb * 4);
        let mut q = take_i8(pairs * nb * 64);
        let (dp, qp) = (SyncPtr(d.as_mut_ptr()), SyncPtr(q.as_mut_ptr()));
        // quantize each pair's two tokens block by block, straight into the
        // smmla layout: (t0 t1 t0 t1) scales, 8-byte runs of t0 / t1
        let per = 8; // pairs per work item
        Pool::global().run(pairs.div_ceil(per), &|it| {
            let mut ta = [0i8; QK];
            let mut tb = [0i8; QK];
            for p in it * per..((it + 1) * per).min(pairs) {
                let a = xs[2 * p];
                let b = xs[(2 * p + 1).min(n - 1)];
                // SAFETY: pair p owns its blocks of d and q.
                let (d, q) = unsafe { (std::slice::from_raw_parts_mut(dp.at(p * nb * 4), nb * 4), std::slice::from_raw_parts_mut(qp.at(p * nb * 64), nb * 64)) };
                for blk in 0..nb {
                    let da = crate::quant::quantize_block(&a[blk * QK..(blk + 1) * QK], &mut ta);
                    let db = crate::quant::quantize_block(&b[blk * QK..(blk + 1) * QK], &mut tb);
                    d[blk * 4..blk * 4 + 4].copy_from_slice(&[da, db, da, db]);
                    let dst = &mut q[blk * 64..(blk + 1) * 64];
                    for k in 0..4 {
                        dst[k * 16..k * 16 + 8].copy_from_slice(&ta[k * 8..k * 8 + 8]);
                        dst[k * 16 + 8..k * 16 + 16].copy_from_slice(&tb[k * 8..k * 8 + 8]);
                    }
                }
            }
        });
        PairedActs { pairs, nb, d, q, n }
    }

    /// Activations given block by block, already quantized: `block(t, b, q)`
    /// writes token t's block b (32 values) into `q` and returns its scale.
    /// Convolutions use this to build their im2col from an input quantized
    /// once, copying int8 blocks instead of re-quantizing every tap.
    pub fn from_blocks(n: usize, nb: usize, block: &(dyn Fn(usize, usize, &mut [i8; QK]) -> f32 + Sync)) -> Self {
        let pairs = n.div_ceil(2);
        let mut d = take_f32(pairs * nb * 4);
        let mut q = take_i8(pairs * nb * 64);
        let (dp, qp) = (SyncPtr(d.as_mut_ptr()), SyncPtr(q.as_mut_ptr()));
        let per = 8;
        Pool::global().run(pairs.div_ceil(per), &|it| {
            let mut ta = [0i8; QK];
            let mut tb = [0i8; QK];
            for p in it * per..((it + 1) * per).min(pairs) {
                let (a, b) = (2 * p, (2 * p + 1).min(n - 1));
                // SAFETY: pair p owns its blocks of d and q.
                let (d, q) = unsafe { (std::slice::from_raw_parts_mut(dp.at(p * nb * 4), nb * 4), std::slice::from_raw_parts_mut(qp.at(p * nb * 64), nb * 64)) };
                for blk in 0..nb {
                    let da = block(a, blk, &mut ta);
                    let db = block(b, blk, &mut tb);
                    d[blk * 4..blk * 4 + 4].copy_from_slice(&[da, db, da, db]);
                    let dst = &mut q[blk * 64..(blk + 1) * 64];
                    for k in 0..4 {
                        dst[k * 16..k * 16 + 8].copy_from_slice(&ta[k * 8..k * 8 + 8]);
                        dst[k * 16 + 8..k * 16 + 16].copy_from_slice(&tb[k * 8..k * 8 + 8]);
                    }
                }
            }
        });
        PairedActs { pairs, nb, d, q, n }
    }

    pub fn len(&self) -> usize {
        self.n
    }
}

pub fn matmul_many(mats: &[&Packed], acts: &PairedActs, outs: &mut [&mut Vec<Vec<f32>>]) {
    let nt = acts.n;
    // token-major results: flat[t * rows + r]. A fresh buffer and a serial
    // copy measured faster here than recycled buffers and a parallel copy
    // (Whisper on the Pixel: 2× slower with those).
    let mut flat: Vec<Vec<f32>> = mats.iter().map(|m| vec![0f32; m.rows * nt]).collect();
    let ptrs: Vec<SyncPtr<f32>> = flat.iter_mut().map(|f| SyncPtr(f.as_mut_ptr())).collect();
    run(mats, acts, &ptrs);
    for ((f, out), m) in flat.into_iter().zip(outs.iter_mut()).zip(mats) {
        out.resize(nt, vec![]);
        for (t, y) in out.iter_mut().enumerate() {
            y.clear();
            y.extend_from_slice(&f[t * m.rows..(t + 1) * m.rows]);
        }
    }
}

/// One product written token-major into `out` (`acts.len()` × `m.rows`).
pub fn matmul_into(m: &Packed, acts: &PairedActs, out: &mut [f32]) {
    assert!(out.len() >= acts.n * m.rows);
    run(&[m], acts, &[SyncPtr(out.as_mut_ptr())]);
}

fn run(mats: &[&Packed], acts: &PairedActs, ptrs: &[SyncPtr<f32>]) {
    let nt = acts.n;
    const GROUPS: usize = 4; // 16 rows per work item
    // Token pairs per work item: an activation tile (≤ 32 pairs) stays in L2
    // while every row group of the item reuses it. Many tokens against few
    // rows (convolutions) would otherwise stream all activations once per row group.
    const TILE: usize = 32;
    let tiles = acts.pairs.div_ceil(TILE);
    let mut starts = vec![0usize];
    for m in mats {
        starts.push(starts.last().unwrap() + (m.rows / 4).div_ceil(GROUPS) * tiles);
    }
    let total = *starts.last().unwrap();
    Pool::global().run(total, &|item| {
        let mi = starts.partition_point(|&s| s <= item) - 1;
        let m = mats[mi];
        let local = item - starts[mi];
        let (chunk, tile) = (local / tiles, local % tiles);
        let g0 = chunk * GROUPS;
        let g1 = (g0 + GROUPS).min(m.rows / 4);
        let (p0, p1) = (tile * TILE, ((tile + 1) * TILE).min(acts.pairs));
        for g in g0..g1 {
            // SAFETY: each item owns rows g*4..g*4+4 × its token pairs.
            unsafe { kernel(m, acts, g, ptrs[mi], nt, p0, p1) };
        }
    });
}

#[cfg(target_arch = "aarch64")]
unsafe fn kernel(m: &Packed, a: &PairedActs, g: usize, out: SyncPtr<f32>, nt: usize, p0: usize, p1: usize) {
    unsafe { neon::group(m, a, g, out, nt, p0, p1) }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn kernel(_: &Packed, _: &PairedActs, _: usize, _: SyncPtr<f32>, _: usize, _: usize, _: usize) {
    unreachable!("packed weights are only built on aarch64 with i8mm")
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: i8mm checked by `available()` before anything is packed.
        unsafe {
            std::arch::asm!(".arch_extension i8mm", "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
        }
        acc
    }

    /// One group of 4 rows against every token pair, up to 4 token pairs
    /// (8 tokens) per pass so each unpacked weight block feeds 8 `smmla`s per row pair.
    pub unsafe fn group(m: &Packed, a: &PairedActs, g: usize, out: SyncPtr<f32>, nt: usize, p0: usize, p1: usize) {
        unsafe {
            let mut p = p0;
            while p < p1 {
                match p1 - p {
                    1 => pass::<1>(m, a, g, out, nt, p),
                    2 => pass::<2>(m, a, g, out, nt, p),
                    3 => pass::<3>(m, a, g, out, nt, p),
                    _ => pass::<4>(m, a, g, out, nt, p),
                }
                p += (p1 - p).min(4);
            }
        }
    }

    #[inline(always)]
    unsafe fn pass<const N: usize>(m: &Packed, a: &PairedActs, g: usize, out: SyncPtr<f32>, nt: usize, p: usize) {
        unsafe {
            let nb = a.nb;
            let q4 = m.dtype == DType::Q4_0;
            let per_pair = if q4 { 32 } else { 64 };
            let m4 = vdupq_n_u8(0x0f);
            let s8 = vdupq_n_s8(8);
            // acc[row pair][token pair]: lanes (r0t0, r0t1, r1t0, r1t1)
            let mut acc = [[vdupq_n_f32(0.0); N]; 2];
            for b in 0..nb {
                let wbase = m.qs.as_ptr().add((g * nb + b) * 2 * per_pair);
                let sr = vld1q_f32(m.scales.as_ptr().add((g * nb + b) * 4)); // r0 r1 r2 r3
                // row scales as (ra ra rb rb) for each row pair
                let dr = [vzip1q_f32(sr, sr), vzip2q_f32(sr, sr)];
                let mut w = [[vdupq_n_s8(0); 4]; 2];
                for rp in 0..2 {
                    let wp = wbase.add(rp * per_pair);
                    if q4 {
                        let v0 = vld1q_u8(wp); // r0 b0..8 | r1 b0..8
                        let v1 = vld1q_u8(wp.add(16)); // r0 b8..16 | r1 b8..16
                        w[rp][0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4)), s8); // e0..8
                        w[rp][1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4)), s8); // e8..16
                        w[rp][2] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8); // e16..24
                        w[rp][3] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8); // e24..32
                    } else {
                        for k in 0..4 {
                            w[rp][k] = vld1q_s8(wp.add(k * 16) as *const i8);
                        }
                    }
                }
                for tp in 0..N {
                    let pi = p + tp;
                    let xp = a.q.as_ptr().add((pi * nb + b) * 64);
                    let x = [vld1q_s8(xp), vld1q_s8(xp.add(16)), vld1q_s8(xp.add(32)), vld1q_s8(xp.add(48))];
                    let dt = vld1q_f32(a.d.as_ptr().add((pi * nb + b) * 4)); // t0 t1 t0 t1
                    let mut i0 = smmla(vdupq_n_s32(0), w[0][0], x[0]);
                    let mut i1 = smmla(vdupq_n_s32(0), w[1][0], x[0]);
                    for k in 1..4 {
                        i0 = smmla(i0, w[0][k], x[k]);
                        i1 = smmla(i1, w[1][k], x[k]);
                    }
                    acc[0][tp] = vfmaq_f32(acc[0][tp], vcvtq_f32_s32(i0), vmulq_f32(dr[0], dt));
                    acc[1][tp] = vfmaq_f32(acc[1][tp], vcvtq_f32_s32(i1), vmulq_f32(dr[1], dt));
                }
            }
            for tp in 0..N {
                let t0 = (p + tp) * 2;
                for rp in 0..2 {
                    let mut lanes = [0f32; 4];
                    vst1q_f32(lanes.as_mut_ptr(), acc[rp][tp]);
                    let (ra, rb) = (g * 4 + rp * 2, g * 4 + rp * 2 + 1);
                    let rows = m.rows;
                    *out.at(t0 * rows + ra) = lanes[0];
                    *out.at(t0 * rows + rb) = lanes[2];
                    if t0 + 1 < nt {
                        *out.at((t0 + 1) * rows + ra) = lanes[1];
                        *out.at((t0 + 1) * rows + rb) = lanes[3];
                    }
                }
            }
        }
    }
}
