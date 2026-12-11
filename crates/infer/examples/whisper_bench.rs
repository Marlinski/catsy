//! Transcribe 16 kHz mono WAV files with catsy's Whisper and time each stage.
//! `catsy-whisper model.gguf [full|trim] a.wav b.wav …` (CATSY_LANG=fr to skip detection)

use anyhow::{Context, Result};
use catsy_infer::gguf::Gguf;
use catsy_infer::whisper::{AudioCtx, Options, Whisper};

fn read_wav(path: &str) -> Result<Vec<f32>> {
    let b = std::fs::read(path)?;
    let mut p = 12;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let n = u32::from_le_bytes(b[p + 4..p + 8].try_into()?) as usize;
        if id == b"data" {
            return Ok(b[p + 8..(p + 8 + n).min(b.len())].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect());
        }
        p += 8 + n;
    }
    anyhow::bail!("{path}: no data chunk")
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let t = std::time::Instant::now();
    let g = Gguf::open(args.get(1).context("model")?.as_ref())?;
    let w = Whisper::load(&g)?;
    eprintln!("loaded in {} ms", t.elapsed().as_millis());
    let ctx = match args.get(2).map(String::as_str) {
        Some("full") => AudioCtx::Full,
        Some(m) if m.starts_with("trim") => AudioCtx::Trim { margin: m.trim_start_matches("trim").parse().unwrap_or(1.0) },
        _ => AudioCtx::Trim { margin: 1.0 },
    };
    let opt = Options { language: std::env::var("CATSY_LANG").ok(), audio_ctx: ctx, ..Default::default() };
    catsy_infer::pool::Pool::global().pin_caller();
    let first = read_wav(&args[3])?;
    let _ = w.transcribe(&first, &opt)?; // warm-up
    for path in &args[3..] {
        let pcm = read_wav(path)?;
        let mut best: Option<(f64, String, catsy_infer::whisper::Timing)> = None;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let (text, tm) = w.transcribe(&pcm, &opt)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if best.as_ref().is_none_or(|b| ms < b.0) {
                best = Some((ms, text, tm));
            }
        }
        let (ms, text, tm) = best.unwrap();
        println!(
            "{path}: {ms:.0} ms for {:.2} s (mel {:.0}, encoder {:.0} over {} frames, decoder {:.0} for {} tokens): {text:?}",
            pcm.len() as f64 / 16000.0,
            tm.mel_ms,
            tm.encoder_ms,
            tm.frames,
            tm.decoder_ms,
            tm.tokens
        );
    }
    Ok(())
}
