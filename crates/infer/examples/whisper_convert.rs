//! Convert the official Whisper weights (Hugging Face `model.safetensors` +
//! configs) into a GGUF for `catsy_infer::whisper`: linear layers in Q8_0
//! (i8mm-ready), convolutions reshaped to [out][k·in], the rest in f32.
//!
//! `cargo run --release --example whisper_convert -- <hf dir> <out.gguf>`

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use catsy_infer::gguf::{DType, WValue, Writer};
use catsy_infer::quant::quantize_q8;

fn q8_rows(x: &[f32], cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for row in x.chunks(cols) {
        let q = quantize_q8(row);
        for (b, d) in q.d.iter().enumerate() {
            out.extend_from_slice(&catsy_infer::quant::f32_to_f16(*d).to_le_bytes());
            out.extend(q.q[b * 32..(b + 1) * 32].iter().map(|v| *v as u8));
        }
    }
    out
}

fn f32_bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).context("hf dir")?);
    let out = Path::new(args.get(2).context("out.gguf")?);
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let gen_cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("generation_config.json"))?)?;
    let pre: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("preprocessor_config.json"))?)?;
    let vocab: HashMap<String, u32> = serde_json::from_slice(&std::fs::read(dir.join("vocab.json"))?)?;
    let added: HashMap<String, u32> = serde_json::from_slice(&std::fs::read(dir.join("added_tokens.json"))?)?;

    let file = std::fs::File::open(dir.join("model.safetensors"))?;
    // SAFETY: read-only map of a file nobody modifies while we convert.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&map[8..8 + n])?;
    let base = 8 + n;
    let tensor = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
        let h = header.get(name).with_context(|| format!("missing {name}"))?;
        anyhow::ensure!(h["dtype"] == "F32", "{name}: only F32 inputs");
        let shape: Vec<usize> = h["shape"].as_array().context("shape")?.iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let off = h["data_offsets"].as_array().context("offsets")?;
        let (a, b) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
        Ok((shape, map[base + a..base + b].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()))
    };

    let mut w = Writer::default();
    let d = cfg["d_model"].as_u64().context("d_model")? as u32;
    w.meta("general.architecture", WValue::Str("whisper".into()));
    w.meta("whisper.d_model", WValue::U32(d));
    w.meta("whisper.heads", WValue::U32(cfg["encoder_attention_heads"].as_u64().unwrap() as u32));
    w.meta("whisper.encoder_layers", WValue::U32(cfg["encoder_layers"].as_u64().unwrap() as u32));
    w.meta("whisper.decoder_layers", WValue::U32(cfg["decoder_layers"].as_u64().unwrap() as u32));

    // vocabulary (byte-level strings) and special tokens
    let size = cfg["vocab_size"].as_u64().unwrap() as usize;
    let mut toks = vec![String::new(); size];
    for (t, &i) in vocab.iter().chain(added.iter()) {
        if (i as usize) < size {
            toks[i as usize] = t.clone();
        }
    }
    let id = |t: &str| *added.get(t).or_else(|| vocab.get(t)).unwrap_or_else(|| panic!("no token {t}"));
    w.meta("whisper.sot", WValue::U32(id("<|startoftranscript|>")));
    w.meta("whisper.eot", WValue::U32(id("<|endoftext|>")));
    w.meta("whisper.transcribe", WValue::U32(id("<|transcribe|>")));
    w.meta("whisper.no_timestamps", WValue::U32(id("<|notimestamps|>")));
    let mut langs: Vec<(String, u32)> = serde_json::from_value::<HashMap<String, u32>>(gen_cfg["lang_to_id"].clone())?
        .into_iter()
        .map(|(k, v)| (k.trim_start_matches("<|").trim_end_matches("|>").to_string(), v))
        .collect();
    langs.sort_by_key(|l| l.1);
    w.meta("whisper.lang_codes", WValue::Strs(langs.iter().map(|l| l.0.clone()).collect()));
    w.meta("whisper.lang_ids", WValue::U32s(langs.iter().map(|l| l.1).collect()));
    let sup: Vec<u32> = gen_cfg["suppress_tokens"].as_array().context("suppress")?.iter().map(|v| v.as_u64().unwrap() as u32).collect();
    w.meta("whisper.suppress", WValue::U32s(sup));
    w.meta("whisper.tokens", WValue::Strs(toks));

    // mel filterbank [80][201]
    let mf: Vec<f32> = pre["mel_filters"].as_array().context("mel")?.iter().flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>()).collect();
    let nf = mf.len() / 80;
    w.tensor("mel_filters", vec![nf, 80], DType::F32, f32_bytes(&mf));

    let mut names: Vec<&String> = header.keys().filter(|k| *k != "__metadata__").collect();
    names.sort();
    let (mut q8, mut f32n) = (0, 0);
    for name in names {
        let (shape, data) = tensor(name)?;
        if name.contains(".conv") && name.ends_with(".weight") {
            // [out][in][k] → [out][k][in], as a matrix of out rows
            let (o, i, k) = (shape[0], shape[1], shape[2]);
            let mut r = vec![0f32; o * k * i];
            for a in 0..o {
                for b in 0..i {
                    for c in 0..k {
                        r[a * k * i + c * i + b] = data[a * i * k + b * k + c];
                    }
                }
            }
            let cols = k * i;
            if cols % 32 == 0 {
                w.tensor(name, vec![cols, o], DType::Q8_0, q8_rows(&r, cols));
                q8 += 1;
            } else {
                w.tensor(name, vec![cols, o], DType::F32, f32_bytes(&r));
                f32n += 1;
            }
        } else if shape.len() == 2 && !name.contains("embed_positions") && shape[1] % 32 == 0 {
            w.tensor(name, vec![shape[1], shape[0]], DType::Q8_0, q8_rows(&data, shape[1]));
            q8 += 1;
        } else {
            let dims: Vec<usize> = shape.iter().rev().copied().collect();
            w.tensor(name, dims, DType::F32, f32_bytes(&data));
            f32n += 1;
        }
    }
    w.write(out)?;
    eprintln!("wrote {} ({q8} Q8_0 tensors, {f32n} f32), {} MB", out.display(), std::fs::metadata(out)?.len() / 1_000_000);
    Ok(())
}
