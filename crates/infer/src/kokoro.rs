//! Kokoro-82M text-to-speech (StyleTTS2 + iSTFTNet) on catsy's kernels.
//!
//! Input is a phoneme string (espeak-ng IPA, as Kokoro expects); output is
//! 24 kHz audio. Every linear layer and convolution runs as a Q8_0 matrix
//! product (i8mm when available); weight normalisation is folded at load.
//! Activations are time-major, [time][channels]: `Vec<Vec<f32>>` in the
//! text and prosody stages (a few hundred steps), a contiguous [`Mat`] in the
//! vocoder (tens of thousands of steps, where per-row allocations and
//! page faults would dominate).
//!
//! Load a GGUF from `scripts/torch_to_gguf.py` (official checkpoint + a voice
//! + config.json as `kokoro.config`).

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::gguf::{DType, Gguf};
use crate::math::{gelu, par_each_mut};
use crate::packed::{self, Packed, PairedActs};
use crate::pool::Pool;
use crate::quant::{Matrix, QK, SyncPtr, f32_to_f16, quantize_q8};

type Seq = Vec<Vec<f32>>;

// ---- dense products ----------------------------------------------------------

/// A weight matrix in Q8_0, padded to i8mm-friendly sizes.
struct Dense {
    rows: usize,
    cols: usize,
    rows_p: usize,
    cols_p: usize,
    q8: Vec<u8>,
    packed: Option<Packed>,
    bias: Option<Vec<f32>>,
}

impl Dense {
    fn new(w: &[f32], rows: usize, cols: usize, bias: Option<Vec<f32>>) -> Dense {
        debug_assert_eq!(w.len(), rows * cols);
        let rows_p = rows.div_ceil(4) * 4;
        let cols_p = cols.div_ceil(QK) * QK;
        let mut q8 = Vec::with_capacity(rows_p * cols_p / QK * 34);
        let mut row = vec![0f32; cols_p];
        for r in 0..rows_p {
            row.iter_mut().for_each(|v| *v = 0.0);
            if r < rows {
                row[..cols].copy_from_slice(&w[r * cols..(r + 1) * cols]);
            }
            let q = quantize_q8(&row);
            for (b, d) in q.d.iter().enumerate() {
                q8.extend_from_slice(&f32_to_f16(*d).to_le_bytes());
                q8.extend(q.q[b * QK..(b + 1) * QK].iter().map(|v| *v as u8));
            }
        }
        let packed = if packed::available() { Packed::pack(&Matrix { dtype: DType::Q8_0, rows: rows_p, cols: cols_p, data: &q8 }) } else { None };
        Dense { rows, cols, rows_p, cols_p, q8, packed, bias }
    }

    /// y[t] = W · x[t] + b, for every t.
    fn apply(&self, xs: &[Vec<f32>]) -> Seq {
        if xs.is_empty() {
            return vec![];
        }
        let padded: Vec<Vec<f32>>;
        let refs: Vec<&[f32]> = if self.cols == self.cols_p {
            xs.iter().map(|x| &x[..self.cols]).collect()
        } else {
            padded = xs
                .iter()
                .map(|x| {
                    let mut v = vec![0f32; self.cols_p];
                    v[..self.cols].copy_from_slice(&x[..self.cols]);
                    v
                })
                .collect();
            padded.iter().map(|x| x.as_slice()).collect()
        };
        let mut out: Seq = vec![];
        match &self.packed {
            Some(p) => packed::matmul_many(&[p], &PairedActs::new(&refs), &mut [&mut out]),
            None => {
                out = vec![vec![]; refs.len()];
                Matrix { dtype: DType::Q8_0, rows: self.rows_p, cols: self.cols_p, data: &self.q8 }.matmul(&refs, &mut out);
            }
        }
        let (rows, bias) = (self.rows, self.bias.as_deref());
        par_each_mut(&mut out, |_, y| {
            y.truncate(rows);
            if let Some(b) = bias {
                y.iter_mut().zip(b).for_each(|(v, b)| *v += b);
            }
        });
        out
    }
}

/// Time steps per batch of a long convolution (bounds the im2col memory).
const CHUNK: usize = 2048;

struct Conv {
    dense: Dense,
    k: usize,
    cin: usize,
    stride: usize,
    dil: usize,
    pad: usize,
}

impl Conv {
    fn out_len(&self, t: usize) -> usize {
        (t + 2 * self.pad).saturating_sub(self.dil * (self.k - 1) + 1) / self.stride + 1
    }

    fn apply(&self, x: &[Vec<f32>]) -> Seq {
        let t_in = x.len() as isize;
        let t_out = self.out_len(x.len());
        let mut out = Vec::with_capacity(t_out);
        let mut s = 0;
        while s < t_out {
            let n = CHUNK.min(t_out - s);
            let mut cols: Seq = vec![vec![]; n];
            par_each_mut(&mut cols, |i, c| {
                *c = vec![0f32; self.k * self.cin];
                let base = ((s + i) * self.stride) as isize - self.pad as isize;
                for k in 0..self.k {
                    let src = base + (k * self.dil) as isize;
                    if src >= 0 && src < t_in {
                        c[k * self.cin..(k + 1) * self.cin].copy_from_slice(&x[src as usize][..self.cin]);
                    }
                }
            });
            out.extend(self.dense.apply(&cols));
            s += n;
        }
        out
    }
}

/// ConvTranspose1d as a product per input step, then a gather per output step.
struct ConvT {
    dense: Dense, // rows (o, k) → o*K + k, cols = in channels
    k: usize,
    cout: usize,
    stride: usize,
    pad: usize,
    bias: Vec<f32>,
}

// ---- contiguous activations (vocoder) -----------------------------------------

/// [time][channels] in one buffer, recycled through the packed module's
/// spare list (large buffers would otherwise be mapped and faulted in afresh
/// by every operation).
struct Mat {
    t: usize,
    c: usize,
    d: Vec<f32>,
}

impl Mat {
    fn zeros(t: usize, c: usize) -> Mat {
        Mat { t, c, d: packed::take_f32(t * c) }
    }

    fn from_seq(x: &Seq) -> Mat {
        let c = x.first().map_or(0, |v| v.len());
        let mut m = Mat::zeros(x.len(), c);
        for (i, v) in x.iter().enumerate() {
            m.d[i * c..(i + 1) * c].copy_from_slice(v);
        }
        m
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.d[i * self.c..(i + 1) * self.c]
    }

    fn truncate(&mut self, t: usize) {
        self.t = self.t.min(t);
        self.d.truncate(self.t * self.c);
    }

    /// `f(t, row)` over every row, in parallel blocks of rows.
    fn rows_mut(&mut self, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
        let (t, c) = (self.t, self.c);
        const BLK: usize = 64;
        let p = SyncPtr(self.d.as_mut_ptr());
        Pool::global().run(t.div_ceil(BLK), &|b| {
            for i in b * BLK..((b + 1) * BLK).min(t) {
                // SAFETY: block b owns rows b*BLK..(b+1)*BLK.
                f(i, unsafe { std::slice::from_raw_parts_mut(p.at(i * c), c) });
            }
        });
    }

    fn add(&mut self, o: &Mat) {
        self.rows_mut(&|i, r| r.iter_mut().zip(o.row(i)).for_each(|(a, b)| *a += b));
    }
}

impl Clone for Mat {
    fn clone(&self) -> Mat {
        let mut m = Mat::zeros(self.t, self.c);
        m.d.copy_from_slice(&self.d);
        m
    }
}

impl Drop for Mat {
    fn drop(&mut self) {
        packed::give_f32(std::mem::take(&mut self.d));
    }
}

impl Dense {
    /// y[t] = W · x[t] + b over a contiguous input whose rows are `cols_p` wide.
    fn apply_mat(&self, x: &Mat) -> Mat {
        debug_assert_eq!(x.c, self.cols_p);
        let refs: Vec<&[f32]> = (0..x.t).map(|i| x.row(i)).collect();
        match &self.packed {
            Some(p) => self.finish(x.t, |out| packed::matmul_into(p, &PairedActs::new(&refs), out)),
            None => self.finish(x.t, |out| {
                let mut ys: Seq = vec![vec![]; refs.len()];
                Matrix { dtype: DType::Q8_0, rows: self.rows_p, cols: self.cols_p, data: &self.q8 }.matmul(&refs, &mut ys);
                for (i, y) in ys.iter().enumerate() {
                    out[i * self.rows_p..(i + 1) * self.rows_p].copy_from_slice(y);
                }
            }),
        }
    }

    /// Run a product into a [t][rows_p] buffer, then drop the padding rows and add the bias.
    fn finish(&self, t: usize, product: impl FnOnce(&mut [f32])) -> Mat {
        let mut full = Mat::zeros(t, self.rows_p);
        product(&mut full.d);
        let mut y = if self.rows == self.rows_p {
            full
        } else {
            let mut y = Mat::zeros(t, self.rows);
            let (rp, r) = (self.rows_p, self.rows);
            y.rows_mut(&|i, row| row.copy_from_slice(&full.d[i * rp..i * rp + r]));
            y
        };
        if let Some(b) = &self.bias {
            y.rows_mut(&|_, row| row.iter_mut().zip(b).for_each(|(a, b)| *a += b));
        }
        y
    }
}

impl Conv {
    fn apply_mat(&self, x: &Mat) -> Mat {
        let t_in = x.t as isize;
        let t_out = self.out_len(x.t);
        let tap = |o: usize, k: usize| -> Option<usize> {
            let src = (o * self.stride) as isize - self.pad as isize + (k * self.dil) as isize;
            (src >= 0 && src < t_in).then_some(src as usize)
        };
        if let (Some(p), true) = (&self.dense.packed, self.cin % QK == 0 && self.dense.cols == self.dense.cols_p) {
            // quantize every input step once; the im2col is then int8 block copies
            let nbi = self.cin / QK;
            let mut qd = packed::take_f32(x.t * nbi);
            let mut qq = vec![0i8; x.t * self.cin];
            {
                let (dp, qp) = (SyncPtr(qd.as_mut_ptr()), SyncPtr(qq.as_mut_ptr()));
                Pool::global().run(x.t.div_ceil(64), &|b| {
                    for i in b * 64..((b + 1) * 64).min(x.t) {
                        let row = x.row(i);
                        for k in 0..nbi {
                            // SAFETY: step i owns its blocks.
                            let (d, q) = unsafe { (&mut *dp.at(i * nbi + k), std::slice::from_raw_parts_mut(qp.at(i * self.cin + k * QK), QK)) };
                            *d = crate::quant::quantize_block(&row[k * QK..(k + 1) * QK], q);
                        }
                    }
                });
            }
            let nb = self.k * nbi;
            let block = |o: usize, b: usize, q: &mut [i8; QK]| -> f32 {
                match tap(o, b / nbi) {
                    Some(src) => {
                        let k = b % nbi;
                        q.copy_from_slice(&qq[src * self.cin + k * QK..src * self.cin + (k + 1) * QK]);
                        qd[src * nbi + k]
                    }
                    None => {
                        q.fill(0);
                        0.0
                    }
                }
            };
            let y = self.dense.finish(t_out, |out| packed::matmul_into(p, &PairedActs::from_blocks(t_out, nb, &block), out));
            packed::give_f32(qd);
            return y;
        }
        // general path: f32 im2col (padded to the matrix width), in chunks
        let w = self.dense.cols_p;
        let mut out = Mat::zeros(t_out, self.dense.rows);
        let mut s = 0;
        while s < t_out {
            let n = CHUNK.min(t_out - s);
            let mut cols = Mat::zeros(n, w);
            cols.rows_mut(&|i, c| {
                for k in 0..self.k {
                    if let Some(src) = tap(s + i, k) {
                        c[k * self.cin..(k + 1) * self.cin].copy_from_slice(&x.row(src)[..self.cin]);
                    }
                }
            });
            let y = self.dense.apply_mat(&cols);
            out.d[s * y.c..(s + n) * y.c].copy_from_slice(&y.d);
            s += n;
        }
        out
    }
}

impl ConvT {
    fn apply_mat(&self, x: &Mat) -> Mat {
        let z = self.dense.apply_mat(x); // [t][cout·k]
        let t = x.t;
        let len = (t - 1) * self.stride + self.k - 2 * self.pad;
        let mut y = Mat::zeros(len, self.cout);
        y.rows_mut(&|to, out| {
            out.copy_from_slice(&self.bias);
            for k in 0..self.k {
                let num = to as isize + self.pad as isize - k as isize;
                if num < 0 || num % self.stride as isize != 0 || (num / self.stride as isize) as usize >= t {
                    continue;
                }
                let zt = z.row((num / self.stride as isize) as usize);
                for (o, v) in out.iter_mut().enumerate() {
                    *v += zt[o * self.k + k];
                }
            }
        });
        y
    }
}

fn leaky_mat(x: &mut Mat, slope: f32) {
    x.rows_mut(&|_, v| v.iter_mut().for_each(|a| *a = if *a < 0.0 { *a * slope } else { *a }));
}

fn snake_mat(x: &mut Mat, a: &[f32]) {
    let inv: Vec<f32> = a.iter().map(|v| 1.0 / v).collect();
    x.rows_mut(&|_, v| {
        for ((val, al), ia) in v.iter_mut().zip(a).zip(&inv) {
            let s = (al * *val).sin();
            *val += s * s * ia;
        }
    });
}

impl AdaIn {
    fn apply_mat(&self, x: &mut Mat, s: &[f32]) {
        let h = self.fc.apply(&[s.to_vec()]).pop().unwrap();
        let c = x.c;
        // per-channel mean and variance over time: partial sums per block of rows
        const BLK: usize = 256;
        let nbk = x.t.div_ceil(BLK);
        let mut part = vec![0f64; nbk * 2 * c];
        let pp = SyncPtr(part.as_mut_ptr());
        Pool::global().run(nbk, &|b| {
            // SAFETY: block b owns its partial sums.
            let p = unsafe { std::slice::from_raw_parts_mut(pp.at(b * 2 * c), 2 * c) };
            let mut sum = vec![0f32; c];
            let mut sq = vec![0f32; c];
            for i in b * BLK..((b + 1) * BLK).min(x.t) {
                for ((s, q), v) in sum.iter_mut().zip(sq.iter_mut()).zip(x.row(i)) {
                    *s += v;
                    *q += v * v;
                }
            }
            for i in 0..c {
                p[i] = sum[i] as f64;
                p[c + i] = sq[i] as f64;
            }
        });
        let t = x.t as f64;
        let mut scale = vec![0f32; c];
        let mut shift = vec![0f32; c];
        for i in 0..c {
            let (mut s1, mut s2) = (0f64, 0f64);
            for b in 0..nbk {
                s1 += part[b * 2 * c + i];
                s2 += part[b * 2 * c + c + i];
            }
            let mean = s1 / t;
            let var = (s2 / t - mean * mean).max(0.0);
            let k = (1.0 + h[i] as f64) / (var + 1e-5).sqrt();
            scale[i] = k as f32;
            shift[i] = (h[c + i] as f64 - mean * k) as f32;
        }
        x.rows_mut(&|_, v| {
            for ((a, k), b) in v.iter_mut().zip(&scale).zip(&shift) {
                *a = *a * k + b;
            }
        });
    }
}

// ---- loading helpers --------------------------------------------------------

struct Loader<'a> {
    g: &'a Gguf,
}

impl<'a> Loader<'a> {
    fn f(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (t, data) = self.g.tensor(name).with_context(|| format!("missing {name}"))?;
        if t.dtype != DType::F32 {
            bail!("{name}: expected f32");
        }
        let shape: Vec<usize> = t.dims.iter().rev().copied().collect();
        Ok((shape, data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()))
    }

    fn v(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.f(name)?.1)
    }

    /// Weight-normalised (or plain) conv weight, as PyTorch's [d0][d1][k].
    fn wn(&self, p: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        if self.g.tensors.contains_key(&format!("{p}.weight_v")) {
            let (shape, v) = self.f(&format!("{p}.weight_v"))?;
            let g = self.v(&format!("{p}.weight_g"))?;
            let per = v.len() / shape[0];
            let mut w = v.clone();
            for (i, gi) in g.iter().enumerate() {
                let s = &mut w[i * per..(i + 1) * per];
                let n = s.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                s.iter_mut().for_each(|x| *x *= gi / n);
            }
            Ok((shape, w))
        } else {
            self.f(&format!("{p}.weight"))
        }
    }

    fn bias(&self, p: &str) -> Option<Vec<f32>> {
        self.v(&format!("{p}.bias")).ok()
    }

    fn linear(&self, p: &str) -> Result<Dense> {
        let (shape, w) = self.wn(p)?;
        Ok(Dense::new(&w, shape[0], shape[1], self.bias(p)))
    }

    fn conv(&self, p: &str, stride: usize, dil: usize, pad: usize) -> Result<Conv> {
        let (shape, w) = self.wn(p)?;
        let (o, i, k) = (shape[0], shape[1], shape[2]);
        // [o][i][k] → [o][k][i] to match the im2col layout
        let mut r = vec![0f32; o * k * i];
        for a in 0..o {
            for b in 0..i {
                for c in 0..k {
                    r[a * k * i + c * i + b] = w[a * i * k + b * k + c];
                }
            }
        }
        Ok(Conv { dense: Dense::new(&r, o, k * i, self.bias(p)), k, cin: i, stride, dil, pad })
    }

    fn conv_t(&self, p: &str, stride: usize, pad: usize) -> Result<ConvT> {
        let (shape, w) = self.wn(p)?; // [in][out][k]
        let (i, o, k) = (shape[0], shape[1], shape[2]);
        let mut r = vec![0f32; o * k * i];
        for a in 0..i {
            for b in 0..o {
                for c in 0..k {
                    r[(b * k + c) * i + a] = w[a * o * k + b * k + c];
                }
            }
        }
        Ok(ConvT { dense: Dense::new(&r, o * k, i, None), k, cout: o, stride, pad, bias: self.bias(p).unwrap_or_else(|| vec![0.0; o]) })
    }
}

// ---- building blocks --------------------------------------------------------

fn leaky(x: &mut Seq, slope: f32) {
    par_each_mut(x, |_, v| v.iter_mut().for_each(|a| *a = if *a < 0.0 { *a * slope } else { *a }));
}

fn layer_norm(x: &mut [f32], w: Option<(&[f32], &[f32])>, eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    match w {
        Some((g, b)) => x.iter_mut().zip(g).zip(b).for_each(|((v, g), b)| *v = (*v - mean) * inv * g + b),
        None => x.iter_mut().for_each(|v| *v = (*v - mean) * inv),
    }
}

fn concat(parts: &[&Seq]) -> Seq {
    let t = parts[0].len();
    (0..t).map(|i| parts.iter().flat_map(|p| p[i].iter().copied()).collect()).collect()
}

/// AdaIN: instance norm over time, then (1 + γ(s)) · x + β(s).
struct AdaIn {
    fc: Dense,
}

impl AdaIn {
    fn apply(&self, x: &mut Seq, s: &[f32]) {
        let h = self.fc.apply(&[s.to_vec()]).pop().unwrap();
        let c = h.len() / 2;
        let t = x.len() as f32;
        let mut mean = vec![0f32; c];
        let mut var = vec![0f32; c];
        for v in x.iter() {
            mean.iter_mut().zip(v).for_each(|(m, a)| *m += a);
        }
        mean.iter_mut().for_each(|m| *m /= t);
        for v in x.iter() {
            var.iter_mut().zip(v).zip(&mean).for_each(|((s, a), m)| *s += (a - m) * (a - m));
        }
        let scale: Vec<f32> = var.iter().zip(&h[..c]).map(|(v, g)| (1.0 + g) / (v / t + 1e-5).sqrt()).collect();
        par_each_mut(x, |_, v| {
            for i in 0..c {
                v[i] = (v[i] - mean[i]) * scale[i] + h[c + i];
            }
        });
    }
}

/// StyleTTS2's AdainResBlk1d (optionally upsampling ×2).
struct AdainRes {
    norm1: AdaIn,
    norm2: AdaIn,
    conv1: Conv,
    conv2: Conv,
    sc: Option<Conv>,
    /// depthwise ConvTranspose1d (k3, stride 2) for the upsampling blocks: [c][3], bias
    pool: Option<(Vec<f32>, Vec<f32>)>,
}

impl AdainRes {
    fn load(l: &Loader, p: &str, upsample: bool) -> Result<Self> {
        let pool = if upsample {
            let (shape, w) = l.wn(&format!("{p}.pool"))?;
            let c = shape[0];
            Some((w, l.bias(&format!("{p}.pool")).unwrap_or_else(|| vec![0.0; c])))
        } else {
            None
        };
        Ok(AdainRes {
            norm1: AdaIn { fc: l.linear(&format!("{p}.norm1.fc"))? },
            norm2: AdaIn { fc: l.linear(&format!("{p}.norm2.fc"))? },
            conv1: l.conv(&format!("{p}.conv1"), 1, 1, 1)?,
            conv2: l.conv(&format!("{p}.conv2"), 1, 1, 1)?,
            sc: if l.g.tensors.contains_key(&format!("{p}.conv1x1.weight_v")) { Some(l.conv(&format!("{p}.conv1x1"), 1, 1, 0)?) } else { None },
            pool,
        })
    }

    fn forward(&self, x: &Seq, s: &[f32]) -> Seq {
        let mut r = x.clone();
        self.norm1.apply(&mut r, s);
        leaky(&mut r, 0.2);
        if let Some((w, b)) = &self.pool {
            let t = r.len();
            let c = b.len();
            let mut y: Seq = vec![vec![]; 2 * t];
            par_each_mut(&mut y, |to, out| {
                *out = b.clone();
                for k in 0..3 {
                    let num = to as isize + 1 - k as isize; // to = 2·ti − 1 + k
                    if num >= 0 && num % 2 == 0 && ((num / 2) as usize) < t {
                        let xi = &r[(num / 2) as usize];
                        for ch in 0..c {
                            out[ch] += xi[ch] * w[ch * 3 + k];
                        }
                    }
                }
            });
            r = y;
        }
        let mut r = self.conv1.apply(&r);
        self.norm2.apply(&mut r, s);
        leaky(&mut r, 0.2);
        let r = self.conv2.apply(&r);
        let up: Seq;
        let base: &Seq = if self.pool.is_some() {
            up = x.iter().flat_map(|v| [v.clone(), v.clone()]).collect();
            &up
        } else {
            x
        };
        let sc = match &self.sc {
            Some(c) => c.apply(base),
            None => base.clone(),
        };
        let k = std::f32::consts::FRAC_1_SQRT_2;
        r.into_iter().zip(sc).map(|(a, b)| a.iter().zip(&b).map(|(p, q)| (p + q) * k).collect()).collect()
    }
}

/// iSTFTNet's AdaINResBlock1 with Snake activations.
struct ResBlock1 {
    convs1: Vec<Conv>,
    convs2: Vec<Conv>,
    adain1: Vec<AdaIn>,
    adain2: Vec<AdaIn>,
    alpha1: Vec<Vec<f32>>,
    alpha2: Vec<Vec<f32>>,
}

impl ResBlock1 {
    fn load(l: &Loader, p: &str, k: usize, dils: [usize; 3]) -> Result<Self> {
        let mut b = ResBlock1 { convs1: vec![], convs2: vec![], adain1: vec![], adain2: vec![], alpha1: vec![], alpha2: vec![] };
        for (j, d) in dils.iter().enumerate() {
            b.convs1.push(l.conv(&format!("{p}.convs1.{j}"), 1, *d, (k * d - d) / 2)?);
            b.convs2.push(l.conv(&format!("{p}.convs2.{j}"), 1, 1, (k - 1) / 2)?);
            b.adain1.push(AdaIn { fc: l.linear(&format!("{p}.adain1.{j}.fc"))? });
            b.adain2.push(AdaIn { fc: l.linear(&format!("{p}.adain2.{j}.fc"))? });
            b.alpha1.push(l.v(&format!("{p}.alpha1.{j}"))?);
            b.alpha2.push(l.v(&format!("{p}.alpha2.{j}"))?);
        }
        Ok(b)
    }

    fn forward(&self, x: &Mat, s: &[f32]) -> Mat {
        let mut x = x.clone();
        for j in 0..3 {
            let mut t = x.clone();
            self.adain1[j].apply_mat(&mut t, s);
            snake_mat(&mut t, &self.alpha1[j]);
            let mut t = self.convs1[j].apply_mat(&t);
            self.adain2[j].apply_mat(&mut t, s);
            snake_mat(&mut t, &self.alpha2[j]);
            let t = self.convs2[j].apply_mat(&t);
            x.add(&t);
        }
        x
    }
}

/// Bidirectional single-layer LSTM (PyTorch gate order i, f, g, o).
struct Lstm {
    ih: [Dense; 2],
    hh: [Vec<f32>; 2], // [4H][H]
    h: usize,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + crate::math::exp(-x))
}

impl Lstm {
    fn load(l: &Loader, p: &str) -> Result<Self> {
        let dir = |suffix: &str| -> Result<(Dense, Vec<f32>, usize)> {
            let (shape, wih) = l.f(&format!("{p}.weight_ih_l0{suffix}"))?;
            let whh = l.v(&format!("{p}.weight_hh_l0{suffix}"))?;
            let b1 = l.v(&format!("{p}.bias_ih_l0{suffix}"))?;
            let b2 = l.v(&format!("{p}.bias_hh_l0{suffix}"))?;
            let b: Vec<f32> = b1.iter().zip(&b2).map(|(a, b)| a + b).collect();
            Ok((Dense::new(&wih, shape[0], shape[1], Some(b)), whh, shape[0] / 4))
        };
        let (f_ih, f_hh, h) = dir("")?;
        let (r_ih, r_hh, _) = dir("_reverse")?;
        Ok(Lstm { ih: [f_ih, r_ih], hh: [f_hh, r_hh], h })
    }

    fn forward(&self, x: &Seq) -> Seq {
        let t = x.len();
        let h = self.h;
        let gin = [self.ih[0].apply(x), self.ih[1].apply(x)];
        let mut out = vec![0f32; t * 2 * h];
        let op = SyncPtr(out.as_mut_ptr());
        Pool::global().run(2, &|dir| {
            let whh = &self.hh[dir];
            let mut hs = vec![0f32; h];
            let mut cs = vec![0f32; h];
            let mut g = vec![0f32; 4 * h];
            for step in 0..t {
                let ti = if dir == 0 { step } else { t - 1 - step };
                for (r, gv) in g.iter_mut().enumerate() {
                    *gv = gin[dir][ti][r] + crate::math::dot(&whh[r * h..(r + 1) * h], &hs);
                }
                for j in 0..h {
                    let i = sigmoid(g[j]);
                    let f = sigmoid(g[h + j]);
                    let gg = g[2 * h + j].tanh();
                    let o = sigmoid(g[3 * h + j]);
                    cs[j] = f * cs[j] + i * gg;
                    hs[j] = o * cs[j].tanh();
                }
                // SAFETY: each direction writes its own half of every row.
                let dst = unsafe { std::slice::from_raw_parts_mut(op.at(ti * 2 * h + dir * h), h) };
                dst.copy_from_slice(&hs);
            }
        });
        out.chunks(2 * h).map(|c| c.to_vec()).collect()
    }
}

// ---- the model ----------------------------------------------------------------

struct Albert {
    word: Vec<f32>,
    pos: Vec<f32>,
    typ: Vec<f32>,
    emb_ln: (Vec<f32>, Vec<f32>),
    map_in: Dense,
    q: Dense,
    k: Dense,
    v: Dense,
    dense: Dense,
    att_ln: (Vec<f32>, Vec<f32>),
    ffn: Dense,
    ffn_out: Dense,
    full_ln: (Vec<f32>, Vec<f32>),
    layers: usize,
    heads: usize,
}

impl Albert {
    fn forward(&self, ids: &[u32]) -> Seq {
        let e = self.emb_ln.0.len();
        let mut x: Seq = ids
            .iter()
            .enumerate()
            .map(|(t, &id)| {
                let mut v: Vec<f32> = (0..e).map(|i| self.word[id as usize * e + i] + self.pos[t * e + i] + self.typ[i]).collect();
                layer_norm(&mut v, Some((&self.emb_ln.0, &self.emb_ln.1)), 1e-12);
                v
            })
            .collect();
        x = self.map_in.apply(&x);
        let d = x[0].len();
        let hd = d / self.heads;
        let n = x.len();
        for _ in 0..self.layers {
            let (q, k, v) = (self.q.apply(&x), self.k.apply(&x), self.v.apply(&x));
            let mut ctx: Seq = vec![vec![0f32; d]; n];
            let scale = 1.0 / (hd as f32).sqrt();
            par_each_mut(&mut ctx, |t, c| {
                let mut sc = vec![0f32; n];
                for h in 0..self.heads {
                    let qh = &q[t][h * hd..(h + 1) * hd];
                    for (j, s) in sc.iter_mut().enumerate() {
                        *s = crate::math::dot(qh, &k[j][h * hd..(h + 1) * hd]) * scale;
                    }
                    let m = sc.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let mut sum = 0f32;
                    sc.iter_mut().for_each(|s| {
                        *s = crate::math::exp(*s - m);
                        sum += *s;
                    });
                    let ch = &mut c[h * hd..(h + 1) * hd];
                    for (j, s) in sc.iter().enumerate() {
                        crate::math::axpy(ch, s / sum, &v[j][h * hd..(h + 1) * hd]);
                    }
                }
            });
            let a = self.dense.apply(&ctx);
            par_each_mut(&mut x, |t, xt| {
                xt.iter_mut().zip(&a[t]).for_each(|(p, q)| *p += q);
                layer_norm(xt, Some((&self.att_ln.0, &self.att_ln.1)), 1e-12);
            });
            let mut f = self.ffn.apply(&x);
            par_each_mut(&mut f, |_, v| v.iter_mut().for_each(|a| *a = gelu(*a)));
            let f = self.ffn_out.apply(&f);
            par_each_mut(&mut x, |t, xt| {
                xt.iter_mut().zip(&f[t]).for_each(|(p, q)| *p += q);
                layer_norm(xt, Some((&self.full_ln.0, &self.full_ln.1)), 1e-12);
            });
        }
        x
    }
}

/// espeak-ng IPA (stress marks, '^' ties) → Kokoro v1.0's phoneme alphabet,
/// as misaki's `EspeakG2P` does it: tied diphthongs and affricates become
/// single symbols, then ties, hyphens and language-switch flags like `(en)`
/// are dropped.
pub fn from_espeak(ps: &str) -> String {
    // misaki applies these in sorted order of the espeak spelling
    const E2M: [(&str, &str); 11] = [
        ("a^ɪ", "I"), ("a^ʊ", "W"), ("d^z", "ʣ"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("o^ʊ", "O"),
        ("s^s", "S"), ("t^s", "ʦ"), ("t^ʃ", "ʧ"), ("ə^ʊ", "Q"), ("ɔ^ɪ", "Y"),
    ];
    let mut s = ps.to_string();
    for (from, to) in E2M {
        s = s.replace(from, to);
    }
    let s = s.replace(['^', '-'], "");
    // language-switch flags: "(en)", "(fr)", "(en-us)"…
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(i) = rest.find('(') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        match tail.find(')') {
            Some(j) if (2..=6).contains(&j) && tail[..j].chars().all(|c| c.is_ascii_lowercase() || c == '-') => rest = &tail[j + 1..],
            _ => {
                out.push('(');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

#[derive(Clone, Debug, Default)]
pub struct Timing {
    pub phonemes: usize,
    pub frames: usize,
    pub text_ms: f64,
    pub prosody_ms: f64,
    pub decoder_ms: f64,
    pub generator_ms: f64,
}

pub struct Kokoro {
    vocab: HashMap<char, u32>,
    voices: HashMap<String, Vec<f32>>, // [510][256]
    bert: Albert,
    bert_enc: Dense,
    dur_lstms: Vec<Lstm>,
    dur_norms: Vec<Dense>,
    pred_lstm: Lstm,
    dur_proj: Dense,
    shared: Lstm,
    f0: Vec<AdainRes>,
    n: Vec<AdainRes>,
    f0_proj: Dense,
    n_proj: Dense,
    te_emb: Vec<f32>,
    te_cnn: Vec<(Conv, Vec<f32>, Vec<f32>)>,
    te_lstm: Lstm,
    f0_conv: Conv,
    n_conv: Conv,
    encode: AdainRes,
    decode: Vec<AdainRes>,
    asr_res: Conv,
    // generator
    src_linear: (Vec<f32>, f32),
    noise_convs: Vec<Conv>,
    noise_res: Vec<ResBlock1>,
    ups: Vec<ConvT>,
    resblocks: Vec<ResBlock1>,
    conv_post: Conv,
    rng: std::sync::Mutex<u64>,
}

const STYLE: usize = 128;
const SR: f32 = 24_000.0;
const N_FFT: usize = 20;
const HOP: usize = 5;
const UPSAMPLE: usize = 300; // 10 · 6 · hop 5

impl Kokoro {
    pub fn load(g: &Gguf) -> Result<Self> {
        let l = Loader { g };
        let cfg: serde_json::Value = serde_json::from_str(g.get("kokoro.config")?.as_str().context("config")?)?;
        let vocab = cfg["vocab"]
            .as_object()
            .context("vocab")?
            .iter()
            .filter_map(|(k, v)| Some((k.chars().next()?, v.as_u64()? as u32)))
            .collect();
        let voices = g.tensors.keys().filter(|k| k.starts_with("voice.")).map(|k| Ok((k["voice.".len()..].to_string(), l.v(k)?))).collect::<Result<_>>()?;
        let b = "bert.module";
        let lay = format!("{b}.encoder.albert_layer_groups.0.albert_layers.0");
        let pair = |p: &str| -> Result<(Vec<f32>, Vec<f32>)> { Ok((l.v(&format!("{p}.weight"))?, l.v(&format!("{p}.bias"))?)) };
        let bert = Albert {
            word: l.v(&format!("{b}.embeddings.word_embeddings.weight"))?,
            pos: l.v(&format!("{b}.embeddings.position_embeddings.weight"))?,
            typ: l.v(&format!("{b}.embeddings.token_type_embeddings.weight"))?,
            emb_ln: pair(&format!("{b}.embeddings.LayerNorm"))?,
            map_in: l.linear(&format!("{b}.encoder.embedding_hidden_mapping_in"))?,
            q: l.linear(&format!("{lay}.attention.query"))?,
            k: l.linear(&format!("{lay}.attention.key"))?,
            v: l.linear(&format!("{lay}.attention.value"))?,
            dense: l.linear(&format!("{lay}.attention.dense"))?,
            att_ln: pair(&format!("{lay}.attention.LayerNorm"))?,
            ffn: l.linear(&format!("{lay}.ffn"))?,
            ffn_out: l.linear(&format!("{lay}.ffn_output"))?,
            full_ln: pair(&format!("{lay}.full_layer_layer_norm"))?,
            layers: cfg["plbert"]["num_hidden_layers"].as_u64().unwrap_or(12) as usize,
            heads: cfg["plbert"]["num_attention_heads"].as_u64().unwrap_or(12) as usize,
        };
        let p = "predictor.module";
        let mut dur_lstms = vec![];
        let mut dur_norms = vec![];
        for i in 0..3 {
            dur_lstms.push(Lstm::load(&l, &format!("{p}.text_encoder.lstms.{}", 2 * i))?);
            dur_norms.push(l.linear(&format!("{p}.text_encoder.lstms.{}.fc", 2 * i + 1))?);
        }
        let blocks = |name: &str| -> Result<Vec<AdainRes>> {
            (0..3).map(|i| AdainRes::load(&l, &format!("{p}.{name}.{i}"), i == 1)).collect()
        };
        let t = "text_encoder.module";
        let te_cnn = (0..3)
            .map(|i| Ok((l.conv(&format!("{t}.cnn.{i}.0"), 1, 1, 2)?, l.v(&format!("{t}.cnn.{i}.1.gamma"))?, l.v(&format!("{t}.cnn.{i}.1.beta"))?)))
            .collect::<Result<_>>()?;
        let d = "decoder.module";
        let gn = format!("{d}.generator");
        let dils = [1, 3, 5];
        let mut resblocks = vec![];
        for i in 0..2 {
            for (j, k) in [3, 7, 11].iter().enumerate() {
                resblocks.push(ResBlock1::load(&l, &format!("{gn}.resblocks.{}", i * 3 + j), *k, dils)?);
            }
        }
        let lin = l.f(&format!("{gn}.m_source.l_linear.weight"))?.1;
        let lin_b = l.v(&format!("{gn}.m_source.l_linear.bias"))?[0];
        Ok(Kokoro {
            vocab,
            voices,
            bert,
            bert_enc: l.linear("bert_encoder.module")?,
            dur_lstms,
            dur_norms,
            pred_lstm: Lstm::load(&l, &format!("{p}.lstm"))?,
            dur_proj: l.linear(&format!("{p}.duration_proj.linear_layer"))?,
            shared: Lstm::load(&l, &format!("{p}.shared"))?,
            f0: blocks("F0")?,
            n: blocks("N")?,
            f0_proj: { let c = l.conv(&format!("{p}.F0_proj"), 1, 1, 0)?; c.dense },
            n_proj: { let c = l.conv(&format!("{p}.N_proj"), 1, 1, 0)?; c.dense },
            te_emb: l.v(&format!("{t}.embedding.weight"))?,
            te_cnn,
            te_lstm: Lstm::load(&l, &format!("{t}.lstm"))?,
            f0_conv: l.conv(&format!("{d}.F0_conv"), 2, 1, 1)?,
            n_conv: l.conv(&format!("{d}.N_conv"), 2, 1, 1)?,
            encode: AdainRes::load(&l, &format!("{d}.encode"), false)?,
            decode: (0..4).map(|i| AdainRes::load(&l, &format!("{d}.decode.{i}"), i == 3)).collect::<Result<_>>()?,
            asr_res: l.conv(&format!("{d}.asr_res.0"), 1, 1, 0)?,
            src_linear: (lin, lin_b),
            noise_convs: vec![l.conv(&format!("{gn}.noise_convs.0"), 6, 1, 3)?, l.conv(&format!("{gn}.noise_convs.1"), 1, 1, 0)?],
            noise_res: vec![ResBlock1::load(&l, &format!("{gn}.noise_res.0"), 7, dils)?, ResBlock1::load(&l, &format!("{gn}.noise_res.1"), 11, dils)?],
            ups: vec![l.conv_t(&format!("{gn}.ups.0"), 10, 5)?, l.conv_t(&format!("{gn}.ups.1"), 6, 3)?],
            resblocks,
            conv_post: l.conv(&format!("{gn}.conv_post"), 1, 1, 3)?,
            rng: std::sync::Mutex::new(0x9e37_79b9_7f4a_7c15),
        })
    }

    pub fn voices(&self) -> Vec<String> {
        self.voices.keys().cloned().collect()
    }

    fn uniform(&self) -> f32 {
        let mut s = self.rng.lock().unwrap();
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 40) as f32) / (1u64 << 24) as f32
    }


    /// Phonemes (Kokoro's IPA alphabet) → 24 kHz audio.
    pub fn synthesize(&self, phonemes: &str, voice: &str, speed: f32) -> Result<(Vec<f32>, Timing)> {
        let mut tm = Timing::default();
        let mut ids: Vec<u32> = vec![0];
        ids.extend(phonemes.chars().filter_map(|c| self.vocab.get(&c).copied()));
        ids.push(0);
        let np = ids.len() - 2;
        if np == 0 {
            return Ok((vec![], tm));
        }
        if ids.len() > 512 {
            bail!("too many phonemes ({np}); split the text");
        }
        tm.phonemes = np;
        let pack = self.voices.get(voice).with_context(|| format!("no voice {voice}"))?;
        let rows = pack.len() / 256;
        let ref_s = &pack[(np - 1).min(rows - 1) * 256..(np - 1).min(rows - 1) * 256 + 256];
        let (s_dec, s_pred) = (&ref_s[..STYLE], &ref_s[STYLE..]);

        // ---- text → durations
        let t0 = Instant::now();
        let bert = self.bert.forward(&ids);
        let d_en = self.bert_enc.apply(&bert);
        let with_style = |x: &Seq| -> Seq { x.iter().map(|v| v.iter().chain(s_pred).copied().collect()).collect() };
        let mut x = with_style(&d_en);
        for (lstm, fc) in self.dur_lstms.iter().zip(&self.dur_norms) {
            let mut y = lstm.forward(&x);
            let h = fc.apply(&[s_pred.to_vec()]).pop().unwrap();
            let c = h.len() / 2;
            par_each_mut(&mut y, |_, v| {
                layer_norm(v, None, 1e-5);
                for i in 0..c {
                    v[i] = (1.0 + h[i]) * v[i] + h[c + i];
                }
            });
            x = with_style(&y);
        }
        let d = x; // [T][640]
        let lx = self.pred_lstm.forward(&d);
        let dur_logits = self.dur_proj.apply(&lx);
        let dur: Vec<usize> = dur_logits.iter().map(|v| ((v.iter().map(|&a| sigmoid(a)).sum::<f32>() / speed).round() as isize).max(1) as usize).collect();
        let t_en = {
            let e = 512;
            let mut x: Seq = ids.iter().map(|&i| self.te_emb[i as usize * e..(i as usize + 1) * e].to_vec()).collect();
            for (conv, g, b) in &self.te_cnn {
                x = conv.apply(&x);
                par_each_mut(&mut x, |_, v| {
                    layer_norm(v, Some((g, b)), 1e-5);
                    v.iter_mut().for_each(|a| *a = if *a < 0.0 { *a * 0.2 } else { *a });
                });
            }
            self.te_lstm.forward(&x)
        };
        tm.text_ms = t0.elapsed().as_secs_f64() * 1e3;

        // ---- expand to frames, prosody
        let t0 = Instant::now();
        let expand = |x: &Seq| -> Seq { x.iter().zip(&dur).flat_map(|(v, &n)| std::iter::repeat_n(v.clone(), n)).collect() };
        let en = expand(&d);
        let asr = expand(&t_en);
        tm.frames = en.len();
        let sh = self.shared.forward(&en);
        let mut f0 = sh.clone();
        for b in &self.f0 {
            f0 = b.forward(&f0, s_pred);
        }
        let f0: Vec<f32> = self.f0_proj.apply(&f0).iter().map(|v| v[0]).collect();
        let mut nn = sh;
        for b in &self.n {
            nn = b.forward(&nn, s_pred);
        }
        let nv: Vec<f32> = self.n_proj.apply(&nn).iter().map(|v| v[0]).collect();
        tm.prosody_ms = t0.elapsed().as_secs_f64() * 1e3;

        // ---- decoder
        let t0 = Instant::now();
        let col = |v: &[f32]| -> Seq { v.iter().map(|&a| vec![a]).collect() };
        let f0c = self.f0_conv.apply(&col(&f0));
        let nc = self.n_conv.apply(&col(&nv));
        let mut x = self.encode.forward(&concat(&[&asr, &f0c, &nc]), s_dec);
        let asr_res = self.asr_res.apply(&asr);
        let mut res = true;
        for b in &self.decode {
            if res {
                x = concat(&[&x, &asr_res, &f0c, &nc]);
            }
            x = b.forward(&x, s_dec);
            if b.pool.is_some() {
                res = false;
            }
        }
        tm.decoder_ms = t0.elapsed().as_secs_f64() * 1e3;

        // ---- generator
        let t0 = Instant::now();
        let audio = self.generate(&x, s_dec, &f0);
        tm.generator_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((audio, tm))
    }

    /// Harmonic-plus-noise source from F0 (NSF), as the vocoder expects it.
    fn source(&self, f0: &[f32]) -> Vec<f32> {
        let len = f0.len() * UPSAMPLE;
        const NH: usize = 9;
        let frames = f0.len();
        // per-harmonic phase, integrated at the frame rate then scaled to
        // samples (the reference's random initial phase lands on sample 0,
        // which its frame-rate interpolation never reads)
        // unwrapped phase in turns (f64: it grows by several turns per frame)
        let mut turns = vec![[0f64; NH]; frames];
        let mut acc = [0f64; NH];
        for (i, &f) in f0.iter().enumerate() {
            for h in 0..NH {
                acc[h] += ((f * (h + 1) as f32) / SR).rem_euclid(1.0) as f64;
                turns[i][h] = acc[h] * UPSAMPLE as f64;
            }
        }
        // phase deltas per sample between frames (linear upsampling of the
        // unwrapped phase = constant increment per sample)
        let (w, b) = &self.src_linear;
        let wsum_noise: f32 = w.iter().map(|x| x * x).sum::<f32>().sqrt();
        let seed = self.uniform().to_bits() as u64 | 1;
        let mut out = vec![0f32; len];
        let chunk = 4096;
        let op = SyncPtr(out.as_mut_ptr());
        Pool::global().run(len.div_ceil(chunk), &|c| {
            let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(c as u64 * 0x2545_f491_4f6c_dd1d) | 1;
            let mut normal = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u1 = ((rng >> 40) as f32 / (1u64 << 24) as f32).max(1e-7);
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u2 = (rng >> 40) as f32 / (1u64 << 24) as f32;
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
            };
            for j in c * chunk..((c + 1) * chunk).min(len) {
                let src = ((j as f64 + 0.5) / UPSAMPLE as f64 - 0.5).max(0.0);
                let i0 = (src as usize).min(frames - 1);
                let i1 = (i0 + 1).min(frames - 1);
                let lam = src - i0 as f64;
                let fv = f0[j / UPSAMPLE];
                let voiced = fv > 10.0;
                let mut v = *b;
                if voiced {
                    for h in 0..NH {
                        let t = turns[i0][h] * (1.0 - lam) + turns[i1][h] * lam;
                        v += w[h] * 0.1 * ((t.fract() * 2.0 * std::f64::consts::PI) as f32).sin();
                    }
                    // the 9 independent noises, merged: one normal with the summed variance
                    v += 0.003 * wsum_noise * normal();
                } else {
                    v += (0.1 / 3.0) * wsum_noise * normal();
                }
                // SAFETY: chunk c owns samples c*chunk..(c+1)*chunk.
                unsafe { *op.at(j) = v.tanh() };
            }
        });
        out
    }

    fn generate(&self, x: &Seq, s: &[f32], f0: &[f32]) -> Vec<f32> {
        let prof = std::env::var_os("CATSY_KOKORO_PROFILE").is_some();
        let mut clock = Instant::now();
        let mut lap = |what: &str| {
            if prof {
                eprintln!("  {what:<14} {:7.1} ms", clock.elapsed().as_secs_f64() * 1e3);
                clock = Instant::now();
            }
        };
        let har_src = self.source(f0);
        lap("source");
        // STFT of the source: n_fft 20, hop 5, Hann, centred (reflect)
        let n = har_src.len();
        let pad = N_FFT / 2;
        let refl = |i: isize| -> f32 {
            let i = if i < 0 { -i } else if i >= n as isize { 2 * (n as isize - 1) - i } else { i };
            har_src[i.clamp(0, n as isize - 1) as usize]
        };
        let win: Vec<f32> = (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()).collect();
        let bins = N_FFT / 2 + 1;
        let frames = 1 + n / HOP;
        let cos_t: Vec<f32> = (0..bins * N_FFT).map(|i| (2.0 * std::f32::consts::PI * ((i / N_FFT) * (i % N_FFT) % N_FFT) as f32 / N_FFT as f32).cos()).collect();
        let sin_t: Vec<f32> = (0..bins * N_FFT).map(|i| (2.0 * std::f32::consts::PI * ((i / N_FFT) * (i % N_FFT) % N_FFT) as f32 / N_FFT as f32).sin()).collect();
        let mut har = Mat::zeros(frames, 2 * bins);
        har.rows_mut(&|f, out| {
            let mut fr = [0f32; N_FFT];
            for (t, v) in fr.iter_mut().enumerate() {
                *v = refl((f * HOP + t) as isize - pad as isize) * win[t];
            }
            for k in 0..bins {
                let (mut re, mut im) = (0f32, 0f32);
                for t in 0..N_FFT {
                    re += fr[t] * cos_t[k * N_FFT + t];
                    im -= fr[t] * sin_t[k * N_FFT + t];
                }
                out[k] = (re * re + im * im).sqrt();
                out[bins + k] = im.atan2(re);
            }
        });
        lap("stft");
        let mut x = Mat::from_seq(x);
        for i in 0..2 {
            leaky_mat(&mut x, 0.1);
            let src = self.noise_convs[i].apply_mat(&har);
            let src = self.noise_res[i].forward(&src, s);
            lap(&format!("noise{i}"));
            x = self.ups[i].apply_mat(&x);
            lap(&format!("ups{i}"));
            if i == 1 {
                // ReflectionPad1d((1, 0)): prepend a copy of row 1
                let mut y = Mat::zeros(x.t + 1, x.c);
                y.d[..x.c].copy_from_slice(x.row(1));
                y.d[x.c..].copy_from_slice(&x.d);
                x = y;
            }
            let m = x.t.min(src.t);
            x.truncate(m);
            x.rows_mut(&|t, v| v.iter_mut().zip(src.row(t)).for_each(|(a, b)| *a += b));
            let mut acc = self.resblocks[i * 3].forward(&x, s);
            for j in 1..3 {
                acc.add(&self.resblocks[i * 3 + j].forward(&x, s));
            }
            acc.rows_mut(&|_, v| v.iter_mut().for_each(|a| *a /= 3.0));
            x = acc;
            lap(&format!("res{i} ({})", x.t));
        }
        leaky_mat(&mut x, 0.01);
        let spec = self.conv_post.apply_mat(&x);
        lap("post");
        // inverse STFT (centred): each frame's windowed inverse DFT, then
        // overlap-add; every output sample gathers its ≤ 4 frames, in parallel
        let m = spec.t;
        let mut fr = Mat::zeros(m, N_FFT);
        fr.rows_mut(&|f, out| {
            let sp = spec.row(f);
            let mut re = [0f32; N_FFT / 2 + 1];
            let mut im = [0f32; N_FFT / 2 + 1];
            for k in 0..bins {
                let mag = sp[k].exp();
                let ph = sp[bins + k].sin();
                let w = if k == 0 || k == bins - 1 { 1.0 } else { 2.0 };
                let (sn, cs) = ph.sin_cos();
                re[k] = w * mag * cs;
                im[k] = w * mag * sn;
            }
            for (t, o) in out.iter_mut().enumerate() {
                let mut v = 0f32;
                for k in 0..bins {
                    v += re[k] * cos_t[k * N_FFT + t] - im[k] * sin_t[k * N_FFT + t];
                }
                *o = v / N_FFT as f32 * win[t];
            }
        });
        let total = N_FFT + HOP * (m - 1);
        let len = HOP * (m - 1);
        let mut out = vec![0f32; len];
        let op = SyncPtr(out.as_mut_ptr());
        const BLK: usize = 4096;
        Pool::global().run(len.div_ceil(BLK), &|b| {
            for j in b * BLK..((b + 1) * BLK).min(len) {
                let i = j + pad; // position in the padded signal
                let (mut y, mut ws) = (0f32, 0f32);
                let f_hi = (i / HOP).min(m - 1);
                let f_lo = (i + 1).saturating_sub(N_FFT).div_ceil(HOP);
                for f in f_lo..=f_hi {
                    let t = i - f * HOP;
                    if t < N_FFT {
                        y += fr.row(f)[t];
                        ws += win[t] * win[t];
                    }
                }
                debug_assert!(i < total);
                // SAFETY: block b owns samples b*BLK..(b+1)*BLK.
                unsafe { *op.at(j) = if ws > 1e-11 { y / ws } else { 0.0 } };
            }
        });
        lap("istft");
        out
    }
}

impl Kokoro {
    /// Load from a file (every weight is copied into its packed form, so the
    /// file is not kept mapped).
    pub fn open(path: &std::path::Path) -> Result<Self> {
        Kokoro::load(&Gguf::open(path)?)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn espeak_spellings_map_to_kokoro() {
        assert_eq!(super::from_espeak("t^ʃaw (en)hˈɛlo^ʊ(fr) d^ʒi-ɛ."), "ʧaw hˈɛlO dʒiɛ.".replace("dʒ", "ʤ"));
        assert_eq!(super::from_espeak("bɔ̃ʒˈuʁ (vʁɛmɑ̃)"), "bɔ̃ʒˈuʁ (vʁɛmɑ̃)");
    }
}
