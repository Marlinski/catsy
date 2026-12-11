//! Vectorizable element-wise math. Written as plain f32 arithmetic over fixed
//! lanes so LLVM turns it into NEON (no libm calls in the hot loops).

use crate::pool::Pool;
use crate::quant::SyncPtr;

const LANES: usize = 8;

/// e^x, relative error < 2e-7 for |x| < 87 (Cody–Waite range reduction + degree-6 polynomial).
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let k = (x * std::f32::consts::LOG2_E).round();
    let r = x - k * 0.693_145_75 - k * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_889)))));
    f32::from_bits((p.to_bits() as i32 + ((k as i32) << 23)) as u32)
}

/// GELU (tanh form, as Gemma), tanh(y) = 1 − 2/(e^{2y}+1).
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    let y = 0.797_884_6 * (x + 0.044_715 * x * x * x);
    let t = 1.0 - 2.0 / (exp(2.0 * y) + 1.0);
    0.5 * x * (1.0 + t)
}

/// a[i] = gelu(a[i]) * b[i]
pub fn gelu_mul(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = gelu(*x) * y;
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; LANES];
    let n = a.len() / LANES * LANES;
    for (ca, cb) in a[..n].chunks_exact(LANES).zip(b[..n].chunks_exact(LANES)) {
        for i in 0..LANES {
            acc[i] += ca[i] * cb[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// y += w * x
pub fn axpy(y: &mut [f32], w: f32, x: &[f32]) {
    for (a, b) in y.iter_mut().zip(x) {
        *a += w * b;
    }
}

pub fn rms_norm(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ms = dot(x, x) / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(v, w)| *v *= inv * w),
        None => x.iter_mut().for_each(|v| *v *= inv),
    }
}

/// Run `f(i, &mut items[i])` across the pool (one item per token in prefill).
pub fn par_each_mut<T: Send>(items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if items.len() <= 1 {
        items.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
        return;
    }
    let p = SyncPtr(items.as_mut_ptr());
    // SAFETY: item i is touched only by the task for i.
    Pool::global().run(items.len(), &|i| f(i, unsafe { &mut *p.at(i) }));
}

/// 4×4 dot products: `out[a][c] = qs[a] · ks[c]` (all the same length).
/// 16 independent accumulators keep both FMA pipes busy.
#[allow(unused_variables)]
pub fn dot4x4(qs: [&[f32]; 4], ks: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let d = qs[0].len();
    #[cfg(target_arch = "aarch64")]
    if d % 4 == 0 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; every slice has `d` elements.
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
            let mut i = 0;
            while i < d {
                let q: [float32x4_t; 4] = std::array::from_fn(|a| vld1q_f32(qs[a].as_ptr().add(i)));
                let k: [float32x4_t; 4] = std::array::from_fn(|c| vld1q_f32(ks[c].as_ptr().add(i)));
                for a in 0..4 {
                    for c in 0..4 {
                        acc[a][c] = vfmaq_f32(acc[a][c], q[a], k[c]);
                    }
                }
                i += 4;
            }
            return std::array::from_fn(|a| std::array::from_fn(|c| vaddvq_f32(acc[a][c])));
        }
    }
    std::array::from_fn(|a| std::array::from_fn(|c| dot(qs[a], ks[c])))
}

/// `accs[a] += Σ_j ws[a][j] · vs[j]` for up to 4 accumulators (extra weight
/// rows are ignored). Output dims go 16 at a time so each loaded V vector
/// feeds one FMA per accumulator, all in registers.
#[allow(unused_variables)]
pub fn weighted_sum4(accs: &mut [&mut [f32]], ws: [&[f32]; 4], vs: &[&[f32]]) {
    let m = accs.len();
    let d = accs.first().map(|a| a.len()).unwrap_or(0);
    #[cfg(target_arch = "aarch64")]
    if d % 16 == 0 && m == 4 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline; accs and vs rows have `d` elements, ws rows `vs.len()`.
        unsafe {
            let mut o = 0;
            while o < d {
                let mut acc: [[float32x4_t; 4]; 4] = std::array::from_fn(|a| std::array::from_fn(|k| vld1q_f32(accs[a].as_ptr().add(o + 4 * k))));
                for (j, v) in vs.iter().enumerate() {
                    let vv: [float32x4_t; 4] = std::array::from_fn(|k| vld1q_f32(v.as_ptr().add(o + 4 * k)));
                    for a in 0..4 {
                        let w = *ws[a].get_unchecked(j);
                        if w == 0.0 {
                            continue;
                        }
                        for k in 0..4 {
                            acc[a][k] = vfmaq_n_f32(acc[a][k], vv[k], w);
                        }
                    }
                }
                for a in 0..4 {
                    for k in 0..4 {
                        vst1q_f32(accs[a].as_mut_ptr().add(o + 4 * k), acc[a][k]);
                    }
                }
                o += 16;
            }
            return;
        }
    }
    for (a, acc) in accs.iter_mut().enumerate() {
        for (j, v) in vs.iter().enumerate() {
            let w = ws[a][j];
            if w != 0.0 {
                axpy(acc, w, v);
            }
        }
    }
}

/// Four f16 values (raw bits) widened to f32: `fcvtl` is base NEON, no fp16 extension needed.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_h4(p: *const u16) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: caller guarantees 4 readable u16 at p.
    unsafe {
        let h = vld1_u16(p);
        let r: float32x4_t;
        std::arch::asm!("fcvtl {o:v}.4s, {h:v}.4h", h = in(vreg) h, o = lateout(vreg) r, options(pure, nomem, nostack));
        r
    }
}

/// Eight f16 values (raw bits) widened to two f32 vectors.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_h8(p: *const u16) -> [std::arch::aarch64::float32x4_t; 2] {
    use std::arch::aarch64::*;
    // SAFETY: caller guarantees 8 readable u16 at p.
    unsafe {
        let h = vld1q_u16(p);
        let (lo, hi): (float32x4_t, float32x4_t);
        std::arch::asm!("fcvtl {lo:v}.4s, {h:v}.4h", "fcvtl2 {hi:v}.4s, {h:v}.8h", h = in(vreg) h, lo = out(vreg) lo, hi = out(vreg) hi, options(pure, nomem, nostack));
        [lo, hi]
    }
}

fn dot_h(q: &[f32], k: &[u16]) -> f32 {
    q.iter().zip(k).map(|(a, b)| a * crate::quant::f16_to_f32(*b)).sum()
}

/// [`dot4x4`] with the keys stored as f16 bits.
#[allow(unused_variables)]
pub fn dot4x4_h(qs: [&[f32]; 4], ks: [&[u16]; 4]) -> [[f32; 4]; 4] {
    let d = qs[0].len();
    #[cfg(target_arch = "aarch64")]
    if d % 4 == 0 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; every slice has `d` elements.
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
            let mut i = 0;
            while i < d {
                let q: [float32x4_t; 4] = std::array::from_fn(|a| vld1q_f32(qs[a].as_ptr().add(i)));
                let k: [float32x4_t; 4] = std::array::from_fn(|c| load_h4(ks[c].as_ptr().add(i)));
                for a in 0..4 {
                    for c in 0..4 {
                        acc[a][c] = vfmaq_f32(acc[a][c], q[a], k[c]);
                    }
                }
                i += 4;
            }
            return std::array::from_fn(|a| std::array::from_fn(|c| vaddvq_f32(acc[a][c])));
        }
    }
    std::array::from_fn(|a| std::array::from_fn(|c| dot_h(qs[a], ks[c])))
}

/// [`weighted_sum4`] with the values stored as f16 bits.
#[allow(unused_variables)]
pub fn weighted_sum4_h(accs: &mut [&mut [f32]], ws: [&[f32]; 4], vs: &[&[u16]]) {
    let m = accs.len();
    let d = accs.first().map(|a| a.len()).unwrap_or(0);
    #[cfg(target_arch = "aarch64")]
    if d % 16 == 0 && m == 4 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline; accs and vs rows have `d` elements, ws rows `vs.len()`.
        unsafe {
            let mut o = 0;
            while o < d {
                let mut acc: [[float32x4_t; 4]; 4] = std::array::from_fn(|a| std::array::from_fn(|k| vld1q_f32(accs[a].as_ptr().add(o + 4 * k))));
                for (j, v) in vs.iter().enumerate() {
                    let [v0, v1] = load_h8(v.as_ptr().add(o));
                    let [v2, v3] = load_h8(v.as_ptr().add(o + 8));
                    let vv = [v0, v1, v2, v3];
                    for a in 0..4 {
                        let w = *ws[a].get_unchecked(j);
                        if w == 0.0 {
                            continue;
                        }
                        for k in 0..4 {
                            acc[a][k] = vfmaq_n_f32(acc[a][k], vv[k], w);
                        }
                    }
                }
                for a in 0..4 {
                    for k in 0..4 {
                        vst1q_f32(accs[a].as_mut_ptr().add(o + 4 * k), acc[a][k]);
                    }
                }
                o += 16;
            }
            return;
        }
    }
    for (a, acc) in accs.iter_mut().enumerate() {
        for (j, v) in vs.iter().enumerate() {
            let w = ws[a][j];
            if w != 0.0 {
                acc.iter_mut().zip(v.iter()).for_each(|(x, h)| *x += w * crate::quant::f16_to_f32(*h));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exp_and_gelu_are_accurate() {
        for i in -800..=800 {
            let x = i as f32 / 10.0;
            let (a, b) = (super::exp(x), x.exp());
            assert!((a - b).abs() <= b * 3e-7 + 1e-37, "exp({x}) = {a} vs {b}");
            let g = 0.5 * x * (1.0 + (0.797_884_6f32 * (x + 0.044_715 * x * x * x)).tanh());
            assert!((super::gelu(x) - g).abs() <= 1e-5 * (1.0 + g.abs()), "gelu({x})");
        }
    }

    #[test]
    fn tiles_match_plain_loops() {
        let mk = |seed: usize, n: usize| (0..n).map(|i| (((i * 7 + seed * 13) % 23) as f32 - 11.0) / 7.0).collect::<Vec<f32>>();
        let qs: Vec<Vec<f32>> = (0..4).map(|s| mk(s, 64)).collect();
        let ks: Vec<Vec<f32>> = (4..8).map(|s| mk(s, 64)).collect();
        let t = dot4x4(std::array::from_fn(|a| qs[a].as_slice()), std::array::from_fn(|c| ks[c].as_slice()));
        for a in 0..4 {
            for c in 0..4 {
                assert!((t[a][c] - dot(&qs[a], &ks[c])).abs() < 1e-3);
            }
        }
        let vs: Vec<Vec<f32>> = (0..5).map(|s| mk(s + 9, 32)).collect();
        let ws: Vec<Vec<f32>> = (0..4).map(|s| mk(s + 20, 5)).collect();
        let mut got: Vec<Vec<f32>> = (0..4).map(|s| mk(s + 30, 32)).collect();
        let mut want = got.clone();
        for a in 0..4 {
            for j in 0..5 {
                axpy(&mut want[a], ws[a][j], &vs[j]);
            }
        }
        let vr: Vec<&[f32]> = vs.iter().map(|v| v.as_slice()).collect();
        let mut accs: Vec<&mut [f32]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
        weighted_sum4(&mut accs, std::array::from_fn(|a| ws[a].as_slice()), &vr);
        for a in 0..4 {
            for o in 0..32 {
                assert!((got[a][o] - want[a][o]).abs() < 1e-3);
            }
        }
        // f16 variants: same results as the f32 tiles on the rounded inputs
        let h = |v: &Vec<f32>| v.iter().map(|x| crate::quant::f32_to_f16(*x)).collect::<Vec<u16>>();
        let back = |v: &Vec<u16>| v.iter().map(|x| crate::quant::f16_to_f32(*x)).collect::<Vec<f32>>();
        let kh: Vec<Vec<u16>> = ks.iter().map(h).collect();
        let kf: Vec<Vec<f32>> = kh.iter().map(back).collect();
        let t = dot4x4_h(std::array::from_fn(|a| qs[a].as_slice()), std::array::from_fn(|c| kh[c].as_slice()));
        for a in 0..4 {
            for c in 0..4 {
                assert!((t[a][c] - dot(&qs[a], &kf[c])).abs() < 1e-3);
            }
        }
        let vh: Vec<Vec<u16>> = vs.iter().map(h).collect();
        let vf: Vec<Vec<f32>> = vh.iter().map(back).collect();
        let mut got: Vec<Vec<f32>> = (0..4).map(|s| mk(s + 30, 32)).collect();
        let mut want = got.clone();
        for a in 0..4 {
            for j in 0..5 {
                axpy(&mut want[a], ws[a][j], &vf[j]);
            }
        }
        let vr: Vec<&[u16]> = vh.iter().map(|v| v.as_slice()).collect();
        let mut accs: Vec<&mut [f32]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
        weighted_sum4_h(&mut accs, std::array::from_fn(|a| ws[a].as_slice()), &vr);
        for a in 0..4 {
            for o in 0..32 {
                assert!((got[a][o] - want[a][o]).abs() < 1e-3);
            }
        }
    }
}
