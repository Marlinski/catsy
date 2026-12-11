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

#[cfg(test)]
mod tests {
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
}
