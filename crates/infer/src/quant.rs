//! Quantized weights and the kernels that use them.
//!
//! Weights stay in their file format (Q4_0, Q8_0, BF16, F16, F32) straight
//! from the memory map. For the integer formats, activations are quantized to
//! Q8_0 once per matrix product, and the inner loop is an int4/int8 × int8
//! dot product (ARM `sdot` on phones that have it). Adding a format means
//! adding a `DType` arm here; the model code never sees the representation.

use crate::pool::Pool;

use crate::gguf::DType;

pub const QK: usize = 32;

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        let out: f32;
        // SAFETY: fcvt half→single is base AArch64 (FP), no memory access.
        unsafe { std::arch::asm!("fmov {t:s}, {h:w}", "fcvt {o:s}, {t:h}", h = in(reg) h as u32, t = out(vreg) _, o = lateout(vreg) out, options(pure, nomem, nostack)) };
        out
    }
    #[cfg(not(target_arch = "aarch64"))]
    f16_to_f32_soft(h)
}

#[inline]
pub fn f16_to_f32_soft(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let r = sign as u32 | ((exp as u32) << 10) | (mant >> 13);
    // round to nearest even
    let round = mant & 0x1fff;
    (if round > 0x1000 || (round == 0x1000 && r & 1 == 1) { r + 1 } else { r }) as u16
}

#[inline]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Activations quantized to Q8_0: one scale per 32 values.
pub struct Q8 {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
}

pub fn quantize_q8(x: &[f32]) -> Q8 {
    debug_assert!(x.len() % QK == 0);
    let nb = x.len() / QK;
    let mut d = Vec::with_capacity(nb);
    let mut q = vec![0i8; x.len()];
    for b in 0..nb {
        d.push(quantize_block(&x[b * QK..(b + 1) * QK], &mut q[b * QK..(b + 1) * QK]));
    }
    Q8 { d, q }
}

/// One Q8_0 block: writes 32 int8 values, returns the scale (rounded to f16
/// precision, like the file's blocks).
#[inline]
pub fn quantize_block(blk: &[f32], q: &mut [i8]) -> f32 {
    debug_assert!(blk.len() == QK && q.len() == QK);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline; both slices hold QK = 32 elements.
    unsafe {
        use std::arch::aarch64::*;
        let v: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(blk.as_ptr().add(4 * i)));
        let mut m = vabsq_f32(v[0]);
        for x in &v[1..] {
            m = vmaxq_f32(m, vabsq_f32(*x));
        }
        let s = vmaxvq_f32(m) / 127.0;
        let inv = vdupq_n_f32(if s > 0.0 { 1.0 / s } else { 0.0 });
        let i: [int32x4_t; 8] = std::array::from_fn(|k| vcvtaq_s32_f32(vmulq_f32(v[k], inv)));
        let h: [int16x8_t; 4] = std::array::from_fn(|k| vcombine_s16(vqmovn_s32(i[2 * k]), vqmovn_s32(i[2 * k + 1])));
        vst1q_s8(q.as_mut_ptr(), vcombine_s8(vqmovn_s16(h[0]), vqmovn_s16(h[1])));
        vst1q_s8(q.as_mut_ptr().add(16), vcombine_s8(vqmovn_s16(h[2]), vqmovn_s16(h[3])));
        f16_to_f32(f32_to_f16(s))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = amax / 127.0;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for (o, v) in q.iter_mut().zip(blk) {
            *o = (v * inv).round() as i8;
        }
        f16_to_f32(f32_to_f16(s))
    }
}

/// A 2-D weight matrix `[rows][cols]` borrowed from the model file.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
}

impl<'a> Matrix<'a> {
    fn row_bytes(&self) -> usize {
        let (be, bb) = self.dtype.block();
        self.cols / be * bb
    }

    pub fn row(&self, r: usize) -> &'a [u8] {
        let n = self.row_bytes();
        &self.data[r * n..(r + 1) * n]
    }

    /// Dequantize one row (embedding lookups).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let src = self.row(r);
        match self.dtype {
            DType::F32 => {
                for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            DType::F16 => {
                for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            DType::BF16 => {
                for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                    *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            DType::Q8_0 => {
                for (b, blk) in src.chunks_exact(34).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..QK {
                        out[b * QK + j] = d * blk[2 + j] as i8 as f32;
                    }
                }
            }
            DType::Q4_0 => {
                for (b, blk) in src.chunks_exact(18).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..16 {
                        let v = blk[2 + j];
                        out[b * QK + j] = d * ((v & 0x0f) as i32 - 8) as f32;
                        out[b * QK + j + 16] = d * ((v >> 4) as i32 - 8) as f32;
                    }
                }
            }
        }
    }

    fn integer(&self) -> bool {
        matches!(self.dtype, DType::Q4_0 | DType::Q8_0)
    }

    /// y[t][r] = W[r] · x[t] for a batch of activation vectors (prefill = many, decode = one).
    pub fn matmul(&self, xs: &[&[f32]], ys: &mut [Vec<f32>]) {
        for y in ys.iter_mut() {
            y.resize(self.rows, 0.0);
        }
        let nt = xs.len();
        let mut out = vec![0f32; self.rows * nt];
        let dst = SyncPtr(out.as_mut_ptr());
        const CHUNK: usize = 16; // rows per work item (4 tiles)
        let items = self.rows.div_ceil(CHUNK);
        let pool = Pool::global();
        if self.integer() {
            let qs: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();
            pool.run(items, &|it| {
                let r0 = it * CHUNK;
                let nr = CHUNK.min(self.rows - r0);
                let mut r = 0;
                while r < nr {
                    let rn = (nr - r).min(4);
                    let mut t = 0;
                    while t < nt {
                        let tn = (nt - t).min(4);
                        let tile = dot_tile(self.dtype, |i| self.row(r0 + r + i), rn, &qs[t..t + tn]);
                        for i in 0..rn {
                            for j in 0..tn {
                                // SAFETY: each item writes only its own rows.
                                unsafe { *dst.at((r0 + r + i) * nt + t + j) = tile[i][j] };
                            }
                        }
                        t += tn;
                    }
                    r += rn;
                }
            });
        } else {
            pool.run(items, &|it| {
                let r0 = it * CHUNK;
                for r in r0..(r0 + CHUNK).min(self.rows) {
                    for (t, x) in xs.iter().enumerate() {
                        // SAFETY: each item writes only its own rows.
                        unsafe { *dst.at(r * nt + t) = dot_f(self.dtype, self.row(r), x) };
                    }
                }
            });
        }
        scatter(out, ys, self.rows);
    }
}

/// Quantize a float matrix to Q8_0 (e.g. BF16 weights at load), so it runs on the integer kernels.
pub fn requantize_q8(m: &Matrix) -> Vec<u8> {
    let mut out = Vec::with_capacity(m.rows * m.cols / QK * 34);
    let mut row = vec![0f32; m.cols];
    for r in 0..m.rows {
        m.row_f32(r, &mut row);
        let q = quantize_q8(&row);
        for (b, d) in q.d.iter().enumerate() {
            out.extend(f32_to_f16(*d).to_le_bytes());
            out.extend(q.q[b * QK..(b + 1) * QK].iter().map(|&v| v as u8));
        }
    }
    out
}

/// Quantize a matrix to Q4_0 (ggml's reference rounding), e.g. a draft copy of the output head.
pub fn requantize_q4(m: &Matrix) -> Vec<u8> {
    let mut out = Vec::with_capacity(m.rows * m.cols / QK * 18);
    let mut row = vec![0f32; m.cols];
    for r in 0..m.rows {
        m.row_f32(r, &mut row);
        for blk in row.chunks(QK) {
            let max = blk.iter().fold(0f32, |acc, &v| if v.abs() > acc.abs() { v } else { acc });
            let d = max / -8.0;
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend(f32_to_f16(d).to_le_bytes());
            for j in 0..16 {
                let a = ((blk[j] * inv + 8.5) as i32).clamp(0, 15) as u8;
                let b = ((blk[j + 16] * inv + 8.5) as i32).clamp(0, 15) as u8;
                out.push(a | (b << 4));
            }
        }
    }
    out
}

/// Up to 4 rows × 4 tokens of dot products; each weight block is decoded once per tile.
fn dot_tile<'r>(dtype: DType, row: impl Fn(usize) -> &'r [u8], rn: usize, xs: &[Q8]) -> [[f32; 4]; 4] {
    let mut out = [[0f32; 4]; 4];
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // stack arrays: no allocation in the hot loop (allocator locks serialise threads)
            let rows: [&[u8]; 4] = std::array::from_fn(|i| row(i.min(rn - 1)));
            let x: [&Q8; 4] = std::array::from_fn(|i| &xs[i.min(xs.len() - 1)]);
            macro_rules! go {
                ($f:ident) => {
                    match (rn, xs.len()) {
                        (1, 1) => neon::$f::<1, 1>(&rows, &x, &mut out),
                        (1, 2) => neon::$f::<1, 2>(&rows, &x, &mut out),
                        (1, 3) => neon::$f::<1, 3>(&rows, &x, &mut out),
                        (1, _) => neon::$f::<1, 4>(&rows, &x, &mut out),
                        (2, 1) => neon::$f::<2, 1>(&rows, &x, &mut out),
                        (2, 2) => neon::$f::<2, 2>(&rows, &x, &mut out),
                        (2, 3) => neon::$f::<2, 3>(&rows, &x, &mut out),
                        (2, _) => neon::$f::<2, 4>(&rows, &x, &mut out),
                        (3, 1) => neon::$f::<3, 1>(&rows, &x, &mut out),
                        (3, 2) => neon::$f::<3, 2>(&rows, &x, &mut out),
                        (3, 3) => neon::$f::<3, 3>(&rows, &x, &mut out),
                        (3, _) => neon::$f::<3, 4>(&rows, &x, &mut out),
                        (_, 1) => neon::$f::<4, 1>(&rows, &x, &mut out),
                        (_, 2) => neon::$f::<4, 2>(&rows, &x, &mut out),
                        (_, 3) => neon::$f::<4, 3>(&rows, &x, &mut out),
                        (_, _) => neon::$f::<4, 4>(&rows, &x, &mut out),
                    }
                };
            }
            // SAFETY: feature checked at runtime; rows/x are full-length.
            unsafe {
                match dtype {
                    DType::Q4_0 => go!(tile_q4_0),
                    _ => go!(tile_q8_0),
                }
            }
            return out;
        }
    }
    for i in 0..rn {
        let r = row(i);
        for (j, x) in xs.iter().enumerate() {
            out[i][j] = match dtype {
                DType::Q4_0 => dot_q4_0_scalar(r, x),
                _ => dot_q8_0_scalar(r, x),
            };
        }
    }
    out
}

/// A raw pointer that may cross threads; users guarantee disjoint writes.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    /// # Safety
    /// `i` in bounds and no other thread touches that element concurrently.
    #[inline]
    pub unsafe fn at(&self, i: usize) -> *mut T {
        unsafe { self.0.add(i) }
    }
}

fn scatter(out: Vec<f32>, ys: &mut [Vec<f32>], rows: usize) {
    let nt = ys.len();
    for r in 0..rows {
        for (t, y) in ys.iter_mut().enumerate() {
            y[r] = out[r * nt + t];
        }
    }
}

fn dot_f(dtype: DType, row: &[u8], x: &[f32]) -> f32 {
    let mut s = 0f32;
    match dtype {
        DType::F32 => {
            for (c, v) in row.chunks_exact(4).zip(x) {
                s += f32::from_le_bytes(c.try_into().unwrap()) * v;
            }
        }
        DType::F16 => {
            for (c, v) in row.chunks_exact(2).zip(x) {
                s += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * v;
            }
        }
        DType::BF16 => {
            for (c, v) in row.chunks_exact(2).zip(x) {
                s += bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * v;
            }
        }
        _ => unreachable!(),
    }
    s
}

fn dot_q4_0_scalar(row: &[u8], x: &Q8) -> f32 {
    let mut s = 0f32;
    for (b, blk) in row.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let xq = &x.q[b * QK..(b + 1) * QK];
        let mut acc = 0i32;
        for j in 0..16 {
            let v = blk[2 + j];
            acc += ((v & 0x0f) as i32 - 8) * xq[j] as i32 + ((v >> 4) as i32 - 8) * xq[j + 16] as i32;
        }
        s += d * x.d[b] * acc as f32;
    }
    s
}

fn dot_q8_0_scalar(row: &[u8], x: &Q8) -> f32 {
    let mut s = 0f32;
    for (b, blk) in row.chunks_exact(34).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let xq = &x.q[b * QK..(b + 1) * QK];
        let acc: i32 = blk[2..34].iter().zip(xq).map(|(&w, &v)| w as i8 as i32 * v as i32).sum();
        s += d * x.d[b] * acc as f32;
    }
    s
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{QK, Q8, f16_to_f32};
    use std::arch::aarch64::*;

    /// 4 rows × 4 tokens, Q4_0 weights × Q8_0 activations.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn tile_q4_0<const R: usize, const T: usize>(rows: &[&[u8]], x: &[&Q8], out: &mut [[f32; 4]; 4]) {
        unsafe {
            let m4 = vdupq_n_u8(0x0f);
            let s8 = vdupq_n_s8(8);
            let mut acc = [[vdupq_n_f32(0.0); T]; R];
            let nb = rows[0].len() / 18;
            for b in 0..nb {
                let mut xv = [(vdupq_n_s8(0), vdupq_n_s8(0)); T];
                let mut xd = [0f32; T];
                for t in 0..T {
                    let p = x[t].q.as_ptr().add(b * QK);
                    xv[t] = (vld1q_s8(p), vld1q_s8(p.add(16)));
                    xd[t] = x[t].d[b];
                }
                for r in 0..R {
                    let blk = rows[r].as_ptr().add(b * 18);
                    let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                    let v = vld1q_u8(blk.add(2));
                    let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8);
                    let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);
                    for t in 0..T {
                        let i = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, xv[t].0), hi, xv[t].1);
                        acc[r][t] = vmlaq_n_f32(acc[r][t], vcvtq_f32_s32(i), d * xd[t]);
                    }
                }
            }
            for r in 0..R {
                for t in 0..T {
                    out[r][t] = vaddvq_f32(acc[r][t]);
                }
            }
        }
    }

    /// 4 rows × 4 tokens, Q8_0 weights × Q8_0 activations.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn tile_q8_0<const R: usize, const T: usize>(rows: &[&[u8]], x: &[&Q8], out: &mut [[f32; 4]; 4]) {
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); T]; R];
            let nb = rows[0].len() / 34;
            for b in 0..nb {
                let mut xv = [(vdupq_n_s8(0), vdupq_n_s8(0)); T];
                let mut xd = [0f32; T];
                for t in 0..T {
                    let p = x[t].q.as_ptr().add(b * QK);
                    xv[t] = (vld1q_s8(p), vld1q_s8(p.add(16)));
                    xd[t] = x[t].d[b];
                }
                for r in 0..R {
                    let blk = rows[r].as_ptr().add(b * 34);
                    let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                    let w0 = vld1q_s8(blk.add(2) as *const i8);
                    let w1 = vld1q_s8(blk.add(18) as *const i8);
                    for t in 0..T {
                        let i = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, xv[t].0), w1, xv[t].1);
                        acc[r][t] = vmlaq_n_f32(acc[r][t], vcvtq_f32_s32(i), d * xd[t]);
                    }
                }
            }
            for r in 0..R {
                for t in 0..T {
                    out[r][t] = vaddvq_f32(acc[r][t]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn q4_0(x: &[f32]) -> Vec<u8> {
        let mut out = vec![];
        for blk in x.chunks(QK) {
            let max = blk.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
            let d = max / -8.0;
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend(f32_to_f16(d).to_le_bytes());
            for j in 0..16 {
                let a = ((blk[j] * inv + 8.5) as i32).clamp(0, 15) as u8;
                let b = ((blk[j + 16] * inv + 8.5) as i32).clamp(0, 15) as u8;
                out.push(a | (b << 4));
            }
        }
        out
    }

    #[test]
    fn f16_round_trip() {
        for v in [0.0f32, 1.0, -2.5, 65504.0, 1e-5, 0.333_333] {
            let back = f16_to_f32(f32_to_f16(v));
            assert_eq!(back, f16_to_f32_soft(f32_to_f16(v)));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} → {back}");
        }
    }

    #[test]
    fn quantized_matmul_matches_dequantized_reference() {
        let (rows, cols) = (37, 256);
        let w = rnd(rows * cols, 1);
        let data = q4_0(&w);
        let m = Matrix { dtype: DType::Q4_0, rows, cols, data: &data };
        let xs = [rnd(cols, 2), rnd(cols, 3)];
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut ys = vec![vec![], vec![]];
        m.matmul(&refs, &mut ys);
        let mut row = vec![0f32; cols];
        for r in 0..rows {
            m.row_f32(r, &mut row);
            for t in 0..2 {
                let exact: f32 = row.iter().zip(&xs[t]).map(|(a, b)| a * b).sum();
                assert!((ys[t][r] - exact).abs() < 0.05 * (1.0 + exact.abs()), "row {r} tok {t}: {} vs {exact}", ys[t][r]);
            }
        }
    }
}
