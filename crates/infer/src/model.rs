//! Gemma 4 (E2B/E4B) forward pass on the CPU.
//!
//! Per layer: RMSNorm → attention (q/k norms, RoPE, one KV head, sliding
//! window on most layers, the last layers reuse earlier layers' KV) →
//! post-norm + residual → GELU-gated FFN → post-norm + residual → per-layer
//! embedding input (gate · token PLE → proj → norm) + residual → output scale.

use anyhow::{Context, Result, bail};
use crate::math::{axpy, dot, gelu_mul, par_each_mut, rms_norm};
use crate::pool::Pool;
use crate::quant::SyncPtr;

use crate::gguf::{DType, Gguf};
use crate::packed::{self, Packed, PairedActs};
use crate::quant::Matrix;

/// Coarse timings (ns) per phase, for profiling: embed, attention matmuls, attention core, ffn, ple, logits.
pub static PROFILE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn tick(i: usize, t: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    PROFILE[i].fetch_add((now - *t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *t = now;
}

/// Draft-head candidates recomputed exactly per token.
const LM_RESCORE: usize = 64;

pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_ple: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub window: usize,
    pub softcap: f32,
    pub vocab: usize,
}

/// A weight matrix: the file's bytes, plus an i8mm-packed copy when the CPU has it.
pub struct W<'a> {
    pub m: Matrix<'a>,
    pub p: Option<Packed>,
}

impl<'a> W<'a> {
    pub fn new(m: Matrix<'a>, pack: bool) -> Self {
        W { p: if pack { Packed::pack(&m) } else { None }, m }
    }
}

/// y[i][t] = mats[i] · xs[t]; all packed → one dispatch with shared activations.
pub fn mm(ws: &[&W], xs: &[&[f32]]) -> Vec<Vec<Vec<f32>>> {
    let mut outs: Vec<Vec<Vec<f32>>> = ws.iter().map(|_| vec![]).collect();
    if ws.iter().all(|w| w.p.is_some()) {
        let acts = PairedActs::new(xs);
        let mats: Vec<&Packed> = ws.iter().map(|w| w.p.as_ref().unwrap()).collect();
        let mut refs: Vec<&mut Vec<Vec<f32>>> = outs.iter_mut().collect();
        packed::matmul_many(&mats, &acts, &mut refs);
    } else {
        for (w, o) in ws.iter().zip(outs.iter_mut()) {
            *o = vec![vec![]; xs.len()];
            w.m.matmul(xs, o);
        }
    }
    outs
}

struct Layer<'a> {
    swa: bool,
    head_dim: usize,
    /// Layer whose KV cache this layer reads (itself unless shared).
    kv_src: usize,
    attn_norm: Vec<f32>,
    q: W<'a>,
    k: Option<W<'a>>,
    v: Option<W<'a>>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o: W<'a>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: W<'a>,
    up: W<'a>,
    down: W<'a>,
    post_ffw_norm: Vec<f32>,
    inp_gate: W<'a>,
    proj: W<'a>,
    post_norm: Vec<f32>,
    out_scale: f32,
}

pub struct Model<'a> {
    pub cfg: Config,
    tok_embd: Matrix<'a>,
    /// Packed copy of the (tied) embedding for the output logits.
    lm_head: Option<Packed>,
    /// 4-bit draft of the output head: scores the whole vocabulary reading
    /// ~half the bytes; the best candidates are then recomputed exactly.
    lm_draft: Option<Packed>,
    ple_embd: Matrix<'a>,
    ple_proj: Matrix<'a>,
    /// `ple_proj` requantized to Q8_0 at load when stored as a float type.
    ple_proj_q8: Option<Vec<u8>>,
    ple_proj_packed: Option<Packed>,
    ple_proj_norm: Vec<f32>,
    rope_freqs: Vec<f32>,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
}

fn matrix<'a>(g: &'a Gguf, name: &str) -> Result<Matrix<'a>> {
    let (t, data) = g.tensor(name)?;
    if t.dims.len() != 2 {
        bail!("{name} is not 2-D");
    }
    Ok(Matrix { dtype: t.dtype, cols: t.dims[0], rows: t.dims[1], data })
}

fn vector(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let (t, data) = g.tensor(name)?;
    if t.dtype != DType::F32 {
        bail!("{name}: expected f32");
    }
    Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

impl<'a> Model<'a> {
    pub fn load(g: &'a Gguf) -> Result<Self> {
        if g.get("general.architecture")?.as_str() != Some("gemma4") {
            bail!("not a gemma4 model");
        }
        let n_layer = g.u("gemma4.block_count")?;
        let pattern: Vec<bool> = g
            .get("gemma4.attention.sliding_window_pattern")?
            .as_arr()
            .context("sliding_window_pattern")?
            .iter()
            .map(|v| matches!(v, crate::gguf::Value::Bool(true)))
            .collect();
        let shared = g.u("gemma4.attention.shared_kv_layers").unwrap_or(0);
        let kv_from_start = n_layer - shared;
        let cfg = Config {
            n_embd: g.u("gemma4.embedding_length")?,
            n_layer,
            n_head: g.u("gemma4.attention.head_count")?,
            n_ple: g.u("gemma4.embedding_length_per_layer_input")?,
            eps: g.f("gemma4.attention.layer_norm_rms_epsilon")?,
            rope_base: g.f("gemma4.rope.freq_base")?,
            rope_base_swa: g.f("gemma4.rope.freq_base_swa")?,
            window: g.u("gemma4.attention.sliding_window")?,
            softcap: g.f("gemma4.final_logit_softcapping").unwrap_or(0.0),
            vocab: 0,
        };
        let pack = packed::available();
        let w = |name: &str| -> Result<W<'a>> { Ok(W::new(matrix(g, name)?, pack)) };
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = |s: &str| format!("blk.{l}.{s}.weight");
            let swa = pattern[l];
            let own_kv = l < kv_from_start;
            let q = w(&p("attn_q"))?;
            let q_norm = vector(g, &p("attn_q_norm"))?;
            let head_dim = q_norm.len();
            if q.m.rows != cfg.n_head * head_dim {
                bail!("layer {l}: q is {} rows, expected {} heads × {head_dim}", q.m.rows, cfg.n_head);
            }
            let scale = vector(g, &p("layer_output_scale")).map(|v| v[0]).unwrap_or(1.0);
            layers.push(Layer {
                swa,
                head_dim,
                kv_src: if own_kv { l } else { kv_from_start - if swa { 2 } else { 1 } },
                attn_norm: vector(g, &p("attn_norm"))?,
                q,
                k: if own_kv { Some(w(&p("attn_k"))?) } else { None },
                v: if own_kv { Some(w(&p("attn_v"))?) } else { None },
                q_norm,
                k_norm: if own_kv { vector(g, &p("attn_k_norm"))? } else { vec![] },
                o: w(&p("attn_output"))?,
                post_attn_norm: vector(g, &p("post_attention_norm"))?,
                ffn_norm: vector(g, &p("ffn_norm"))?,
                gate: w(&p("ffn_gate"))?,
                up: w(&p("ffn_up"))?,
                down: w(&p("ffn_down"))?,
                post_ffw_norm: vector(g, &p("post_ffw_norm"))?,
                inp_gate: w(&p("inp_gate"))?,
                proj: w(&p("proj"))?,
                post_norm: vector(g, &p("post_norm"))?,
                out_scale: scale,
            });
        }
        for l in &layers {
            let src = &layers[l.kv_src];
            if src.k.is_none() || src.swa != l.swa || src.head_dim != l.head_dim {
                bail!("bad KV sharing layout");
            }
        }
        let tok_embd = matrix(g, "token_embd.weight")?;
        let lm_draft = if pack && tok_embd.dtype != DType::Q4_0 && std::env::var_os("CATSY_EXACT_LOGITS").is_none() {
            let q4 = crate::quant::requantize_q4(&tok_embd);
            Packed::pack(&Matrix { dtype: DType::Q4_0, data: &q4, ..tok_embd })
        } else {
            None
        };
        let lm_head = if pack && lm_draft.is_none() { Packed::pack(&tok_embd) } else { None };
        let mut cfg = cfg;
        cfg.vocab = tok_embd.rows;
        Ok(Model {
            lm_draft,
            lm_head,
            tok_embd,
            ple_embd: matrix(g, "per_layer_token_embd.weight")?,
            ple_proj_q8: {
                let m = matrix(g, "per_layer_model_proj.weight")?;
                (!matches!(m.dtype, DType::Q4_0 | DType::Q8_0) && m.cols % crate::quant::QK == 0).then(|| crate::quant::requantize_q8(&m))
            },
            ple_proj: matrix(g, "per_layer_model_proj.weight")?,
            ple_proj_packed: None,
            ple_proj_norm: vector(g, "per_layer_proj_norm.weight")?,
            rope_freqs: vector(g, "rope_freqs.weight").unwrap_or_default(),
            output_norm: vector(g, "output_norm.weight")?,
            layers,
            cfg,
        }
        .finish(pack))
    }

    fn finish(mut self, pack: bool) -> Self {
        if pack {
            if let Some(q) = &self.ple_proj_q8 {
                self.ple_proj_packed = Packed::pack(&Matrix { dtype: DType::Q8_0, data: q, ..self.ple_proj });
            }
        }
        self
    }

    pub fn n_layer(&self) -> usize {
        self.cfg.n_layer
    }

    /// Head size of each layer that owns a KV cache (None for shared layers).
    pub fn kv_layout(&self) -> Vec<Option<usize>> {
        self.layers.iter().enumerate().map(|(i, l)| (l.kv_src == i).then_some(l.head_dim)).collect()
    }

    /// Run `tokens` at positions `pos0..`, appending their K/V to `cache`.
    /// Returns the logits of the last token.
    pub fn forward(&self, tokens: &[u32], pos0: usize, cache: &mut KvCache) -> Vec<f32> {
        let c = &self.cfg;
        let nt = tokens.len();
        let e = c.n_embd;

        let mut tm = std::time::Instant::now();
        // ---- embeddings ---------------------------------------------------
        let mut x: Vec<Vec<f32>> = vec![vec![0f32; e]; nt];
        par_each_mut(&mut x, |t, v| {
            self.tok_embd.row_f32(tokens[t] as usize, v);
            let s = (e as f32).sqrt();
            v.iter_mut().for_each(|a| *a *= s);
        });

        // per-layer inputs: (norm(proj(x) / √E) + ple_tok · √P) / √2, as [layer][P]
        let np = c.n_ple;
        let mut proj = vec![vec![]; nt];
        match (&self.ple_proj_packed, &self.ple_proj_q8) {
            (Some(p), _) => packed::matmul_many(&[p], &PairedActs::new(&refs(&x)), &mut [&mut proj]),
            (None, Some(q)) => Matrix { dtype: DType::Q8_0, data: q, ..self.ple_proj }.matmul(&refs(&x), &mut proj),
            (None, None) => self.ple_proj.matmul(&refs(&x), &mut proj),
        }
        par_each_mut(&mut proj, |ti, pr| {
                let mut tok = vec![0f32; c.n_layer * np];
                self.ple_embd.row_f32(tokens[ti] as usize, &mut tok);
                let inv_e = 1.0 / (e as f32).sqrt();
                let st = (np as f32).sqrt();
                let r2 = std::f32::consts::FRAC_1_SQRT_2;
                for l in 0..c.n_layer {
                    let seg = &mut pr[l * np..(l + 1) * np];
                    seg.iter_mut().for_each(|v| *v *= inv_e);
                    rms_norm(seg, Some(&self.ple_proj_norm), c.eps);
                    for (k, v) in seg.iter_mut().enumerate() {
                        *v = (*v + tok[l * np + k] * st) * r2;
                    }
                }
        });
        let ple = proj;

        tick(0, &mut tm);
        // ---- layers ------------------------------------------------------
        let mut buf = vec![vec![]; nt];
        let mut buf2 = vec![vec![]; nt];
        for (li, layer) in self.layers.iter().enumerate() {
            let hd = layer.head_dim;
            // attention
            let mut h = x.clone();
            par_each_mut(&mut h, |_, v| rms_norm(v, Some(&layer.attn_norm), c.eps));
            let hr = refs(&h);
            let (mut q, kv_new) = match (&layer.k, &layer.v) {
                (Some(wk), Some(wv)) => {
                    let mut o = mm(&[&layer.q, wk, wv], &hr).into_iter();
                    let q = o.next().unwrap();
                    (q, Some((o.next().unwrap(), o.next().unwrap())))
                }
                _ => (mm(&[&layer.q], &hr).pop().unwrap(), None),
            };
            let (base, freqs) = if layer.swa { (c.rope_base_swa, None) } else { (c.rope_base, Some(self.rope_freqs.as_slice()).filter(|f| !f.is_empty())) };
            par_each_mut(&mut q, |t, qt| {
                for head in qt.chunks_mut(hd) {
                    rms_norm(head, Some(&layer.q_norm), c.eps);
                    rope(head, pos0 + t, base, freqs);
                }
            });
            if let Some((mut k, mut v)) = kv_new {
                par_each_mut(&mut k, |t, kt| {
                    rms_norm(kt, Some(&layer.k_norm), c.eps);
                    rope(kt, pos0 + t, base, freqs);
                });
                par_each_mut(&mut v, |_, vt| rms_norm(vt, None, c.eps));
                for t in 0..nt {
                    cache.put(li, pos0 + t, &k[t], &v[t]);
                }
            }
            tick(1, &mut tm);
            let kv = &cache.layers[layer.kv_src];
            let window = if layer.swa { c.window } else { usize::MAX };
            let attn = attention(&q, kv, pos0, window, c.n_head, hd);
            tick(2, &mut tm);
            buf = mm(&[&layer.o], &refs(&attn)).pop().unwrap();
            par_each_mut(&mut x, |t, xt| {
                let mut o = buf[t].clone();
                rms_norm(&mut o, Some(&layer.post_attn_norm), c.eps);
                add(xt, &o);
            });

            // feed-forward
            let mut h = x.clone();
            par_each_mut(&mut h, |_, v| rms_norm(v, Some(&layer.ffn_norm), c.eps));
            let mut gu = mm(&[&layer.gate, &layer.up], &refs(&h)).into_iter();
            buf = gu.next().unwrap();
            buf2 = gu.next().unwrap();
            par_each_mut(&mut buf, |t, g| gelu_mul(g, &buf2[t]));
            let ff = mm(&[&layer.down], &refs(&buf)).pop().unwrap();
            par_each_mut(&mut x, |t, xt| {
                let mut f = ff[t].clone();
                rms_norm(&mut f, Some(&layer.post_ffw_norm), c.eps);
                add(xt, &f);
            });

            tick(3, &mut tm);
            // per-layer embedding input
            buf = mm(&[&layer.inp_gate], &refs(&x)).pop().unwrap();
            par_each_mut(&mut buf, |t, g| gelu_mul(g, &ple[t][li * np..(li + 1) * np]));
            buf2 = mm(&[&layer.proj], &refs(&buf)).pop().unwrap();
            par_each_mut(&mut x, |t, xt| {
                let mut p = buf2[t].clone();
                rms_norm(&mut p, Some(&layer.post_norm), c.eps);
                add(xt, &p);
                if layer.out_scale != 1.0 {
                    xt.iter_mut().for_each(|v| *v *= layer.out_scale);
                }
            });
        }
        tick(4, &mut tm);
        cache.len = pos0 + nt;

        // ---- logits (last token only) --------------------------------------
        let last = normed(&x[nt - 1], &self.output_norm, c.eps);
        let mut logits = vec![vec![]];
        match (&self.lm_draft, &self.lm_head) {
            (Some(d), _) => {
                packed::matmul_many(&[d], &PairedActs::new(&[&last]), &mut [&mut logits]);
                // exact scores for the best draft candidates, from the file's own weights
                let l = &mut logits[0];
                let mut idx: Vec<u32> = (0..l.len() as u32).collect();
                let k = LM_RESCORE.min(idx.len());
                idx.select_nth_unstable_by(k - 1, |&a, &b| l[b as usize].total_cmp(&l[a as usize]));
                let mut row = vec![0f32; c.n_embd];
                for &i in &idx[..k] {
                    self.tok_embd.row_f32(i as usize, &mut row);
                    l[i as usize] = dot(&row, &last);
                }
            }
            (None, Some(p)) => packed::matmul_many(&[p], &PairedActs::new(&[&last]), &mut [&mut logits]),
            (None, None) => self.tok_embd.matmul(&[&last], &mut logits),
        }
        let mut logits = logits.pop().unwrap();
        if c.softcap > 0.0 {
            logits.iter_mut().for_each(|v| *v = (*v / c.softcap).tanh() * c.softcap);
        }
        tick(5, &mut tm);
        logits
    }
}

/// K/V for the layers that own one, f32, one KV head.
pub struct KvCache {
    layers: Vec<LayerKv>,
    pub len: usize,
    pub capacity: usize,
}

/// One layer's keys and values, stored as f16 bits: half the memory traffic
/// of f32 in attention and half the size on disk. Keys and values are
/// RMS-normed in Gemma, well inside f16's range.
struct LayerKv {
    dim: usize,
    k: Vec<u16>,
    v: Vec<u16>,
}

impl LayerKv {
    fn k(&self, p: usize) -> &[u16] {
        &self.k[p * self.dim..(p + 1) * self.dim]
    }
    fn v(&self, p: usize) -> &[u16] {
        &self.v[p * self.dim..(p + 1) * self.dim]
    }
}

impl KvCache {
    /// Bytes of one position across all owning layers (K then V, f16).
    pub fn record_size(&self) -> usize {
        self.layers.iter().map(|l| l.dim * 4).sum()
    }

    pub fn write_record(&self, pos: usize, out: &mut Vec<u8>) {
        for l in &self.layers {
            for v in l.k(pos).iter().chain(l.v(pos)) {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    pub fn read_record(&mut self, pos: usize, bytes: &[u8]) {
        let mut it = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]));
        for l in &mut self.layers {
            let d = l.dim;
            for x in &mut l.k[pos * d..(pos + 1) * d] {
                *x = it.next().unwrap_or(0);
            }
            for x in &mut l.v[pos * d..(pos + 1) * d] {
                *x = it.next().unwrap_or(0);
            }
        }
    }

    pub fn new(model: &Model, capacity: usize) -> Self {
        let layers = model
            .kv_layout()
            .into_iter()
            .map(|d| match d {
                Some(dim) => LayerKv { dim, k: vec![0; dim * capacity], v: vec![0; dim * capacity] },
                None => LayerKv { dim: 0, k: vec![], v: vec![] },
            })
            .collect();
        KvCache { layers, len: 0, capacity }
    }

    fn put(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let l = &mut self.layers[layer];
        let d = l.dim;
        l.k[pos * d..(pos + 1) * d].iter_mut().zip(k).for_each(|(h, x)| *h = crate::quant::f32_to_f16(*x));
        l.v[pos * d..(pos + 1) * d].iter_mut().zip(v).for_each(|(h, x)| *h = crate::quant::f32_to_f16(*x));
    }
}

fn refs(v: &[Vec<f32>]) -> Vec<&[f32]> {
    v.iter().map(|x| x.as_slice()).collect()
}


fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}


fn normed(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut v = x.to_vec();
    rms_norm(&mut v, Some(w), eps);
    v
}


/// NEOX-style RoPE over the whole head (pairs i, i + d/2), with optional
/// per-frequency divisors (`rope_freqs`, global layers).
fn rope(x: &mut [f32], pos: usize, base: f32, freqs: Option<&[f32]>) {
    let half = x.len() / 2;
    for i in 0..half {
        // f64: positions reach thousands of radians, f32 would blur them
        let mut theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / x.len() as f64);
        if let Some(f) = freqs {
            theta /= f[i] as f64;
        }
        let (s, c) = theta.sin_cos();
        let (s, c) = (s as f32, c as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Causal attention of `q` (nt tokens × n_head heads of `hd`) over the cache,
/// flash-attention style. All query heads share the single KV head, so a work
/// item takes up to [`ATT_TOKENS`] tokens × every head and reads each K/V row
/// once for all of them, with an online softmax over blocks of [`ATT_BLOCK`]
/// positions. With few tokens (decode) the positions are also split across
/// items and the partial results merged, so every core helps.
fn attention(q: &[Vec<f32>], kv: &LayerKv, pos0: usize, window: usize, nh: usize, hd: usize) -> Vec<Vec<f32>> {
    const ATT_TOKENS: usize = 4;
    const ATT_BLOCK: usize = 128;
    const SPLIT: usize = 256;
    let nt = q.len();
    let lo_of = |t: usize| if window == usize::MAX { 0 } else { (pos0 + t + 1).saturating_sub(window) };
    let groups = nt.div_ceil(ATT_TOKENS);
    let split = groups < 2 * Pool::global().threads();
    // (group, first position, end position)
    let mut items: Vec<(usize, usize, usize)> = vec![];
    let mut gstart = vec![];
    for g in 0..groups {
        gstart.push(items.len());
        let (t0, t1) = (g * ATT_TOKENS, ((g + 1) * ATT_TOKENS).min(nt));
        let (a, b) = (lo_of(t0), pos0 + t1);
        if split {
            let mut s = a;
            while s < b {
                let e = ((s / SPLIT + 1) * SPLIT).min(b);
                items.push((g, s, e));
                s = e;
            }
        } else {
            items.push((g, a, b));
        }
    }
    gstart.push(items.len());
    let qn = ATT_TOKENS * nh;
    let stride = hd + 2; // m, l, acc[hd]
    let mut part = vec![0f32; items.len() * qn * stride];
    let pp = SyncPtr(part.as_mut_ptr());
    Pool::global().run(items.len(), &|it| {
        let (g, a, b) = items[it];
        let t0 = g * ATT_TOKENS;
        let tn = ATT_TOKENS.min(nt - t0);
        // SAFETY: item `it` owns its slice of `part`.
        let p = unsafe { std::slice::from_raw_parts_mut(pp.at(it * qn * stride), qn * stride) };
        for qi in 0..tn * nh {
            p[qi * stride] = f32::NEG_INFINITY;
        }
        let mut sc = vec![0f32; qn * ATT_BLOCK];
        // K/V stay f16 and are widened inside the tiles: converting a block
        // into f32 scratch first measured slower (extra memory traffic)
        let mut bs = a;
        while bs < b {
            let n = ATT_BLOCK.min(b - bs);
            // scores (scale 1: q and k are normed), 4 queries × 4 positions per tile
            let nq = tn * nh;
            let qv = |qi: usize| &q[t0 + qi / nh][(qi % nh) * hd..(qi % nh + 1) * hd];
            let mut qi = 0;
            while qi < nq {
                let qs: [&[f32]; 4] = std::array::from_fn(|i| qv((qi + i).min(nq - 1)));
                let mut j = 0;
                while j < n {
                    let ks: [&[u16]; 4] = std::array::from_fn(|i| kv.k(bs + (j + i).min(n - 1)));
                    let t = crate::math::dot4x4_h(qs, ks);
                    for a in 0..4.min(nq - qi) {
                        for c in 0..4.min(n - j) {
                            sc[(qi + a) * ATT_BLOCK + j + c] = t[a][c];
                        }
                    }
                    j += 4;
                }
                qi += 4;
            }
            for qi in 0..nq {
                let t = t0 + qi / nh;
                let (lo, hi) = (lo_of(t), pos0 + t);
                for j in 0..n {
                    if bs + j < lo || bs + j > hi {
                        sc[qi * ATT_BLOCK + j] = f32::NEG_INFINITY;
                    }
                }
            }
            // online softmax
            for qi in 0..tn * nh {
                let row = &mut sc[qi * ATT_BLOCK..qi * ATT_BLOCK + n];
                let bm = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let st = &mut p[qi * stride..(qi + 1) * stride];
                if bm == f32::NEG_INFINITY {
                    row.iter_mut().for_each(|x| *x = 0.0);
                    continue;
                }
                let m_new = st[0].max(bm);
                if st[0] != f32::NEG_INFINITY && st[0] != m_new {
                    let r = crate::math::exp(st[0] - m_new);
                    st[1] *= r;
                    st[2..].iter_mut().for_each(|x| *x *= r);
                }
                let mut sum = 0f32;
                for x in row.iter_mut() {
                    *x = if *x == f32::NEG_INFINITY { 0.0 } else { crate::math::exp(*x - m_new) };
                    sum += *x;
                }
                st[0] = m_new;
                st[1] += sum;
            }
            // weighted values, 4 queries at a time: each V load feeds 4 accumulators
            let vs: Vec<&[u16]> = (0..n).map(|j| kv.v(bs + j)).collect();
            let mut qi = 0;
            while qi < nq {
                let m = 4.min(nq - qi);
                let ws: [&[f32]; 4] = std::array::from_fn(|i| &sc[(qi + i.min(m - 1)) * ATT_BLOCK..(qi + i.min(m - 1)) * ATT_BLOCK + n]);
                let (head, _) = p.split_at_mut((qi + m) * stride);
                let mut accs: Vec<&mut [f32]> = head[qi * stride..].chunks_mut(stride).map(|c| &mut c[2..]).collect();
                crate::math::weighted_sum4_h(&mut accs, ws, &vs);
                qi += 4;
            }
            bs += n;
        }
    });
    // merge the partial results of each group
    let mut out: Vec<Vec<f32>> = vec![vec![0f32; nh * hd]; nt];
    par_each_mut(&mut out, |t, o| {
        let g = t / ATT_TOKENS;
        let ti = t % ATT_TOKENS;
        for h in 0..nh {
            let qi = ti * nh + h;
            let parts = gstart[g]..gstart[g + 1];
            let m = parts.clone().map(|i| part[(i * qn + qi) * stride]).fold(f32::NEG_INFINITY, f32::max);
            let oh = &mut o[h * hd..(h + 1) * hd];
            let mut den = 0f32;
            for i in parts {
                let st = &part[(i * qn + qi) * stride..(i * qn + qi + 1) * stride];
                if st[0] == f32::NEG_INFINITY {
                    continue;
                }
                let r = crate::math::exp(st[0] - m);
                den += r * st[1];
                axpy(oh, r, &st[2..]);
            }
            if den > 0.0 {
                let inv = 1.0 / den;
                oh.iter_mut().for_each(|x| *x *= inv);
            }
        }
    });
    out
}
