//! Whisper (speech → text) on the same kernels as Gemma: i8mm matrix
//! products, the spinning pool, register-tiled attention.
//!
//! Load a GGUF made by `examples/whisper_convert.rs` from the official
//! weights. Differences from the reference pipeline, all for latency:
//! - [`AudioCtx::Trim`] runs the encoder on the real audio length (plus a
//!   margin) instead of padding every clip to 30 s, which is most of the cost
//!   for short voice commands;
//! - cross-attention K/V of all decoder layers come from one batched product.

use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::gguf::{DType, Gguf};
use crate::math::{dot4x4, gelu, par_each_mut, weighted_sum4};
use crate::model::{W, mm};
use crate::packed;
use crate::pool::Pool;
use crate::quant::Matrix;

const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MELS: usize = 80;
const N_FREQ: usize = N_FFT / 2 + 1;
/// Encoder frames for 30 s (the reference input size).
const FULL_FRAMES: usize = 3000;

struct Ln {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Ln {
    fn apply(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ((v, w), b) in x.iter_mut().zip(&self.w).zip(&self.b) {
            *v = (*v - mean) * inv * w + b;
        }
    }
    fn all(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut h = xs.to_vec();
        par_each_mut(&mut h, |_, v| self.apply(v));
        h
    }
}

struct Lin<'a> {
    w: W<'a>,
    b: Option<Vec<f32>>,
}

/// Several linear layers over the same inputs, in one dispatch when possible.
fn lin(ls: &[&Lin], xs: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
    let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
    let ws: Vec<&W> = ls.iter().map(|l| &l.w).collect();
    let mut outs = mm(&ws, &refs);
    for (l, o) in ls.iter().zip(outs.iter_mut()) {
        if let Some(b) = &l.b {
            par_each_mut(o, |_, y| y.iter_mut().zip(b).for_each(|(v, bb)| *v += bb));
        }
    }
    outs
}

struct EncLayer<'a> {
    ln1: Ln,
    q: Lin<'a>,
    k: Lin<'a>,
    v: Lin<'a>,
    o: Lin<'a>,
    ln2: Ln,
    fc1: Lin<'a>,
    fc2: Lin<'a>,
}

struct DecLayer<'a> {
    ln1: Ln,
    q: Lin<'a>,
    k: Lin<'a>,
    v: Lin<'a>,
    o: Lin<'a>,
    lnx: Ln,
    xq: Lin<'a>,
    xk: Lin<'a>,
    xv: Lin<'a>,
    xo: Lin<'a>,
    ln2: Ln,
    fc1: Lin<'a>,
    fc2: Lin<'a>,
}

/// How much audio the encoder sees.
#[derive(Clone, Copy, Debug)]
pub enum AudioCtx {
    /// Pad every clip to 30 s, like the reference implementation.
    Full,
    /// The real audio plus `margin` seconds of silence (much faster on short clips).
    Trim { margin: f32 },
}

#[derive(Clone, Debug)]
pub struct Options {
    /// ISO code ("fr", "en"); `None` detects the language.
    pub language: Option<String>,
    pub audio_ctx: AudioCtx,
    pub max_tokens: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { language: None, audio_ctx: AudioCtx::Trim { margin: 2.0 }, max_tokens: 224 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Timing {
    pub mel_ms: f64,
    pub encoder_ms: f64,
    pub decoder_ms: f64,
    pub tokens: usize,
    pub frames: usize,
}

pub struct Whisper<'a> {
    d: usize,
    heads: usize,
    mel_filters: Vec<f32>, // [80][201]
    conv1: Lin<'a>,
    conv2: Lin<'a>,
    enc_pos: Vec<f32>,
    enc: Vec<EncLayer<'a>>,
    enc_ln: Ln,
    tok: W<'a>,
    dec_pos: Vec<f32>,
    dec: Vec<DecLayer<'a>>,
    dec_ln: Ln,
    vocab: Vec<Vec<u8>>,
    sot: u32,
    eot: u32,
    transcribe: u32,
    no_timestamps: u32,
    langs: Vec<(String, u32)>,
    suppress: Vec<u32>,
    window: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

fn vecf(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let (t, data) = g.tensor(name)?;
    if t.dtype != DType::F32 {
        bail!("{name}: expected f32");
    }
    Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn mat<'a>(g: &'a Gguf, name: &str) -> Result<Matrix<'a>> {
    let (t, data) = g.tensor(name)?;
    Ok(Matrix { dtype: t.dtype, cols: t.dims[0], rows: t.dims[1], data })
}

/// GPT-2 byte-level BPE: the printable stand-in character for each byte.
fn byte_decoder() -> std::collections::HashMap<char, u8> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter().zip(&cs).map(|(b, c)| (char::from_u32(*c).unwrap(), *b as u8)).collect()
}

impl<'a> Whisper<'a> {
    pub fn load(g: &'a Gguf) -> Result<Self> {
        let pack = packed::available();
        let u = |k: &str| g.u(&format!("whisper.{k}"));
        let d = u("d_model")?;
        let heads = u("heads")?;
        let lin = |p: &str, bias: bool| -> Result<Lin<'a>> {
            Ok(Lin { w: W::new(mat(g, &format!("{p}.weight"))?, pack), b: if bias { Some(vecf(g, &format!("{p}.bias"))?) } else { None } })
        };
        let ln = |p: &str| -> Result<Ln> { Ok(Ln { w: vecf(g, &format!("{p}.weight"))?, b: vecf(g, &format!("{p}.bias"))? }) };
        let mut enc = vec![];
        for i in 0..u("encoder_layers")? {
            let p = format!("model.encoder.layers.{i}");
            enc.push(EncLayer {
                ln1: ln(&format!("{p}.self_attn_layer_norm"))?,
                q: lin(&format!("{p}.self_attn.q_proj"), true)?,
                k: lin(&format!("{p}.self_attn.k_proj"), false)?,
                v: lin(&format!("{p}.self_attn.v_proj"), true)?,
                o: lin(&format!("{p}.self_attn.out_proj"), true)?,
                ln2: ln(&format!("{p}.final_layer_norm"))?,
                fc1: lin(&format!("{p}.fc1"), true)?,
                fc2: lin(&format!("{p}.fc2"), true)?,
            });
        }
        let mut dec = vec![];
        for i in 0..u("decoder_layers")? {
            let p = format!("model.decoder.layers.{i}");
            dec.push(DecLayer {
                ln1: ln(&format!("{p}.self_attn_layer_norm"))?,
                q: lin(&format!("{p}.self_attn.q_proj"), true)?,
                k: lin(&format!("{p}.self_attn.k_proj"), false)?,
                v: lin(&format!("{p}.self_attn.v_proj"), true)?,
                o: lin(&format!("{p}.self_attn.out_proj"), true)?,
                lnx: ln(&format!("{p}.encoder_attn_layer_norm"))?,
                xq: lin(&format!("{p}.encoder_attn.q_proj"), true)?,
                xk: lin(&format!("{p}.encoder_attn.k_proj"), false)?,
                xv: lin(&format!("{p}.encoder_attn.v_proj"), true)?,
                xo: lin(&format!("{p}.encoder_attn.out_proj"), true)?,
                ln2: ln(&format!("{p}.final_layer_norm"))?,
                fc1: lin(&format!("{p}.fc1"), true)?,
                fc2: lin(&format!("{p}.fc2"), true)?,
            });
        }
        let bd = byte_decoder();
        let toks = g.get("whisper.tokens")?.as_arr().context("tokens")?;
        let eot = u("eot")? as u32;
        let vocab = toks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let s = t.as_str().unwrap_or("");
                if (i as u32) < eot { s.chars().map(|c| bd.get(&c).copied().unwrap_or(b'?')).collect() } else { vec![] }
            })
            .collect();
        let names = g.get("whisper.lang_codes")?.as_arr().context("langs")?;
        let ids = g.get("whisper.lang_ids")?.as_arr().context("lang ids")?;
        let langs = names.iter().zip(ids).map(|(n, i)| (n.as_str().unwrap_or("").to_string(), i.as_u64().unwrap_or(0) as u32)).collect();
        let suppress = g.get("whisper.suppress")?.as_arr().context("suppress")?.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect();
        // periodic Hann window and the DFT basis for the 201 bins we need
        let window: Vec<f32> = (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos() as f32).collect();
        let mut cos = vec![0f32; N_FREQ * N_FFT];
        let mut sin = vec![0f32; N_FREQ * N_FFT];
        for k in 0..N_FREQ {
            for n in 0..N_FFT {
                let a = 2.0 * std::f64::consts::PI * (k * n % N_FFT) as f64 / N_FFT as f64;
                cos[k * N_FFT + n] = (a.cos() as f32) * window[n];
                sin[k * N_FFT + n] = (a.sin() as f32) * window[n];
            }
        }
        Ok(Whisper {
            d,
            heads,
            mel_filters: vecf(g, "mel_filters")?,
            conv1: lin("model.encoder.conv1", true)?,
            conv2: lin("model.encoder.conv2", true)?,
            enc_pos: vecf(g, "model.encoder.embed_positions.weight")?,
            enc,
            enc_ln: ln("model.encoder.layer_norm")?,
            tok: W::new(mat(g, "model.decoder.embed_tokens.weight")?, pack),
            dec_pos: vecf(g, "model.decoder.embed_positions.weight")?,
            dec,
            dec_ln: ln("model.decoder.layer_norm")?,
            vocab,
            sot: u("sot")? as u32,
            eot,
            transcribe: u("transcribe")? as u32,
            no_timestamps: u("no_timestamps")? as u32,
            langs,
            suppress,
            window,
            cos,
            sin,
        })
    }

    /// Log-mel spectrogram, `frames` × 80 (audio zero-padded or cut to fit).
    fn log_mel(&self, pcm: &[f32], frames: usize) -> Vec<Vec<f32>> {
        let _ = &self.window;
        let n = frames * HOP;
        let mut x = vec![0f32; n];
        let m = pcm.len().min(n);
        x[..m].copy_from_slice(&pcm[..m]);
        // centre: reflect-pad n_fft/2 on both sides
        let pad = N_FFT / 2;
        let mut p = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            p.push(x[i.min(n - 1)]);
        }
        p.extend_from_slice(&x);
        for i in 0..pad {
            p.push(x[n.saturating_sub(2 + i)]);
        }
        let mut mel: Vec<Vec<f32>> = vec![vec![0f32; N_MELS]; frames];
        par_each_mut(&mut mel, |t, out| {
            let fr = &p[t * HOP..t * HOP + N_FFT];
            let mut power = [0f32; N_FREQ];
            for (k, pw) in power.iter_mut().enumerate() {
                let re = crate::math::dot(&self.cos[k * N_FFT..(k + 1) * N_FFT], fr);
                let im = crate::math::dot(&self.sin[k * N_FFT..(k + 1) * N_FFT], fr);
                *pw = re * re + im * im;
            }
            for (mi, o) in out.iter_mut().enumerate() {
                let f = &self.mel_filters[mi * N_FREQ..(mi + 1) * N_FREQ];
                *o = crate::math::dot(f, &power).max(1e-10).log10();
            }
        });
        let max = mel.iter().flatten().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        for row in &mut mel {
            for v in row.iter_mut() {
                *v = (v.max(max - 8.0) + 4.0) / 4.0;
            }
        }
        mel
    }

    /// Multi-head attention: each query row sees keys `0..limit(i)`.
    fn attend(&self, q: &[Vec<f32>], k: &[Vec<f32>], v: &[Vec<f32>], limit: impl Fn(usize) -> usize + Sync) -> Vec<Vec<f32>> {
        let (nh, d) = (self.heads, self.d);
        let hd = d / nh;
        let (nq, nk) = (q.len(), k.len());
        // per-head contiguous K/V: [h][pos][hd]
        let mut kh = vec![0f32; nh * nk * hd];
        let mut vh = vec![0f32; nh * nk * hd];
        for t in 0..nk {
            for h in 0..nh {
                kh[(h * nk + t) * hd..(h * nk + t + 1) * hd].copy_from_slice(&k[t][h * hd..(h + 1) * hd]);
                vh[(h * nk + t) * hd..(h * nk + t + 1) * hd].copy_from_slice(&v[t][h * hd..(h + 1) * hd]);
            }
        }
        let blocks = nq.div_ceil(4);
        let mut out = vec![0f32; nq * d];
        let op = crate::quant::SyncPtr(out.as_mut_ptr());
        let scale = 1.0 / (hd as f32).sqrt();
        Pool::global().run(nh * blocks, &|it| {
            let (h, b) = (it / blocks, it % blocks);
            let q0 = b * 4;
            let m = 4.min(nq - q0);
            let n = (0..m).map(|i| limit(q0 + i)).max().unwrap_or(0).min(nk);
            let qs: [&[f32]; 4] = std::array::from_fn(|i| &q[q0 + i.min(m - 1)][h * hd..(h + 1) * hd]);
            let krow = |j: usize| &kh[(h * nk + j) * hd..(h * nk + j + 1) * hd];
            let mut sc = vec![0f32; 4 * n];
            let mut j = 0;
            while j < n {
                let ks: [&[f32]; 4] = std::array::from_fn(|c| krow((j + c).min(n - 1)));
                let t = dot4x4(qs, ks);
                for a in 0..4 {
                    for c in 0..4.min(n - j) {
                        sc[a * n + j + c] = t[a][c] * scale;
                    }
                }
                j += 4;
            }
            for a in 0..4 {
                let lim = if a < m { limit(q0 + a).min(n) } else { n };
                let row = &mut sc[a * n..(a + 1) * n];
                row[lim..].iter_mut().for_each(|x| *x = f32::NEG_INFINITY);
                let mx = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let mut s = 0f32;
                for x in row.iter_mut() {
                    *x = if *x == f32::NEG_INFINITY { 0.0 } else { crate::math::exp(*x - mx) };
                    s += *x;
                }
                let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                row.iter_mut().for_each(|x| *x *= inv);
            }
            let vs: Vec<&[f32]> = (0..n).map(|j| &vh[(h * nk + j) * hd..(h * nk + j + 1) * hd]).collect();
            let mut acc = vec![0f32; 4 * hd];
            {
                let mut accs: Vec<&mut [f32]> = acc.chunks_mut(hd).collect();
                let ws: [&[f32]; 4] = std::array::from_fn(|a| &sc[a * n..(a + 1) * n]);
                weighted_sum4(&mut accs, ws, &vs);
            }
            for a in 0..m {
                // SAFETY: item (h, b) owns rows q0..q0+m, columns of head h.
                let dst = unsafe { std::slice::from_raw_parts_mut(op.at((q0 + a) * d + h * hd), hd) };
                dst.copy_from_slice(&acc[a * hd..(a + 1) * hd]);
            }
        });
        out.chunks(d).map(|c| c.to_vec()).collect()
    }

    fn encode(&self, mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let f = mel.len();
        let d = self.d;
        // conv1 (k3, pad 1) as a product over [k][mel] columns
        let cols1: Vec<Vec<f32>> = (0..f)
            .map(|t| {
                let mut c = vec![0f32; self.conv1.w.m.cols];
                for k in 0..3 {
                    let s = t as isize - 1 + k as isize;
                    if s >= 0 && (s as usize) < f {
                        c[k * N_MELS..(k + 1) * N_MELS].copy_from_slice(&mel[s as usize]);
                    }
                }
                c
            })
            .collect();
        let mut x1 = lin(&[&self.conv1], &cols1).pop().unwrap();
        par_each_mut(&mut x1, |_, v| v.iter_mut().for_each(|a| *a = gelu(*a)));
        // conv2 (k3, stride 2, pad 1)
        let t2 = f / 2;
        let cols2: Vec<Vec<f32>> = (0..t2)
            .map(|t| {
                let mut c = vec![0f32; 3 * d];
                for k in 0..3 {
                    let s = 2 * t as isize - 1 + k as isize;
                    if s >= 0 && (s as usize) < f {
                        c[k * d..(k + 1) * d].copy_from_slice(&x1[s as usize]);
                    }
                }
                c
            })
            .collect();
        let mut x = lin(&[&self.conv2], &cols2).pop().unwrap();
        par_each_mut(&mut x, |t, v| {
            let p = &self.enc_pos[t * d..(t + 1) * d];
            v.iter_mut().zip(p).for_each(|(a, b)| *a = gelu(*a) + b);
        });
        for l in &self.enc {
            let h = l.ln1.all(&x);
            let mut o = lin(&[&l.q, &l.k, &l.v], &h).into_iter();
            let (q, k, v) = (o.next().unwrap(), o.next().unwrap(), o.next().unwrap());
            let a = self.attend(&q, &k, &v, |_| usize::MAX);
            let a = lin(&[&l.o], &a).pop().unwrap();
            par_each_mut(&mut x, |t, xt| xt.iter_mut().zip(&a[t]).for_each(|(p, q)| *p += q));
            let h = l.ln2.all(&x);
            let mut f1 = lin(&[&l.fc1], &h).pop().unwrap();
            par_each_mut(&mut f1, |_, v| v.iter_mut().for_each(|a| *a = gelu(*a)));
            let f2 = lin(&[&l.fc2], &f1).pop().unwrap();
            par_each_mut(&mut x, |t, xt| xt.iter_mut().zip(&f2[t]).for_each(|(p, q)| *p += q));
        }
        self.enc_ln.all(&x)
    }

    /// One decoder pass over `tokens` at positions `pos0..`; returns the last logits.
    fn decode(&self, tokens: &[u32], pos0: usize, cache: &mut [(Vec<Vec<f32>>, Vec<Vec<f32>>)], cross: &[(Vec<Vec<f32>>, Vec<Vec<f32>>)]) -> Vec<f32> {
        let d = self.d;
        let mut x: Vec<Vec<f32>> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut v = vec![0f32; d];
                self.tok.m.row_f32(t as usize, &mut v);
                let p = &self.dec_pos[(pos0 + i) * d..(pos0 + i + 1) * d];
                v.iter_mut().zip(p).for_each(|(a, b)| *a += b);
                v
            })
            .collect();
        for (li, l) in self.dec.iter().enumerate() {
            let h = l.ln1.all(&x);
            let mut o = lin(&[&l.q, &l.k, &l.v], &h).into_iter();
            let (q, k, v) = (o.next().unwrap(), o.next().unwrap(), o.next().unwrap());
            cache[li].0.extend(k);
            cache[li].1.extend(v);
            let a = self.attend(&q, &cache[li].0, &cache[li].1, |i| pos0 + i + 1);
            let a = lin(&[&l.o], &a).pop().unwrap();
            x.iter_mut().zip(&a).for_each(|(xt, at)| xt.iter_mut().zip(at).for_each(|(p, q)| *p += q));
            let h = l.lnx.all(&x);
            let q = lin(&[&l.xq], &h).pop().unwrap();
            let a = self.attend(&q, &cross[li].0, &cross[li].1, |_| usize::MAX);
            let a = lin(&[&l.xo], &a).pop().unwrap();
            x.iter_mut().zip(&a).for_each(|(xt, at)| xt.iter_mut().zip(at).for_each(|(p, q)| *p += q));
            let h = l.ln2.all(&x);
            let mut f1 = lin(&[&l.fc1], &h).pop().unwrap();
            par_each_mut(&mut f1, |_, v| v.iter_mut().for_each(|a| *a = gelu(*a)));
            let f2 = lin(&[&l.fc2], &f1).pop().unwrap();
            x.iter_mut().zip(&f2).for_each(|(xt, ft)| xt.iter_mut().zip(ft).for_each(|(p, q)| *p += q));
        }
        let mut last = x.pop().unwrap();
        self.dec_ln.apply(&mut last);
        mm(&[&self.tok], &[last.as_slice()]).pop().unwrap().pop().unwrap()
    }

    pub fn transcribe(&self, pcm: &[f32], opt: &Options) -> Result<(String, Timing)> {
        let mut tm = Timing::default();
        let t = Instant::now();
        let frames = match opt.audio_ctx {
            AudioCtx::Full => FULL_FRAMES,
            AudioCtx::Trim { margin } => {
                let f = ((pcm.len() as f32 / HOP as f32) + margin * 100.0).ceil() as usize;
                (f.div_ceil(2) * 2).clamp(2, FULL_FRAMES)
            }
        };
        let mel = self.log_mel(pcm, frames);
        tm.mel_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let enc = self.encode(&mel);
        tm.frames = enc.len();
        tm.encoder_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        // cross-attention K/V for every layer in one batched product
        let ls: Vec<&Lin> = self.dec.iter().flat_map(|l| [&l.xk, &l.xv]).collect();
        let mut kv = lin(&ls, &enc).into_iter();
        let cross: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)> = self.dec.iter().map(|_| (kv.next().unwrap(), kv.next().unwrap())).collect();
        let mut cache: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)> = self.dec.iter().map(|_| (vec![], vec![])).collect();
        let lang = match &opt.language {
            Some(code) => self.langs.iter().find(|(c, _)| c == code).map(|(_, i)| *i).context("unknown language")?,
            None => {
                let logits = self.decode(&[self.sot], 0, &mut cache, &cross);
                let best = self.langs.iter().max_by(|a, b| logits[a.1 as usize].total_cmp(&logits[b.1 as usize])).context("no languages")?;
                for c in &mut cache {
                    c.0.clear();
                    c.1.clear();
                }
                best.1
            }
        };
        let prompt = [self.sot, lang, self.transcribe, self.no_timestamps];
        let mut logits = self.decode(&prompt, 0, &mut cache, &cross);
        let mut pos = prompt.len();
        let mut out: Vec<u32> = vec![];
        let max_pos = self.dec_pos.len() / self.d;
        while out.len() < opt.max_tokens && pos < max_pos {
            for &s in &self.suppress {
                logits[s as usize] = f32::NEG_INFINITY;
            }
            for v in logits.iter_mut().skip(self.eot as usize + 1) {
                *v = f32::NEG_INFINITY; // specials and timestamps
            }
            if out.is_empty() {
                logits[220] = f32::NEG_INFINITY; // leading space alone
                logits[self.eot as usize] = f32::NEG_INFINITY;
            }
            let (best, _) = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            let best = best as u32;
            if best == self.eot {
                break;
            }
            out.push(best);
            logits = self.decode(&[best], pos, &mut cache, &cross);
            pos += 1;
        }
        tm.tokens = out.len();
        tm.decoder_ms = t.elapsed().as_secs_f64() * 1e3;
        let bytes: Vec<u8> = out.iter().flat_map(|&t| self.vocab[t as usize].iter().copied()).collect();
        Ok((String::from_utf8_lossy(&bytes).trim().to_string(), tm))
    }
}

/// A loaded Whisper that owns its model file.
pub struct Stt {
    // field order: `w` borrows `_g` and must drop first
    w: Whisper<'static>,
    _g: Box<Gguf>,
}

impl Stt {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let g = Box::new(Gguf::open(path)?);
        // SAFETY: the Gguf is boxed (stable address), never moved out, and
        // outlives `w` (dropped first, see field order).
        let gr: &'static Gguf = unsafe { &*(g.as_ref() as *const Gguf) };
        Ok(Stt { w: Whisper::load(gr)?, _g: g })
    }

    pub fn transcribe(&self, pcm: &[f32], opt: &Options) -> Result<(String, Timing)> {
        self.w.transcribe(pcm, opt)
    }
}
