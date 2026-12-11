//! Synthesize phoneme strings with catsy's Kokoro, time each stage, write WAVs.
//! `catsy-kokoro model.gguf voice out_dir "phonemes" …`
use anyhow::{Context, Result};
use catsy_infer::kokoro::Kokoro;

fn write_wav(path: &str, x: &[f32], rate: u32) -> Result<()> {
    let mut b = Vec::with_capacity(44 + x.len() * 2);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + x.len() as u32 * 2).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(x.len() as u32 * 2).to_le_bytes());
    for v in x {
        b.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, b)?;
    Ok(())
}

/// 24 kHz → 16 kHz (linear), for Whisper.
fn to16k(x: &[f32]) -> Vec<f32> {
    let n = x.len() * 2 / 3;
    (0..n)
        .map(|i| {
            let p = i as f32 * 1.5;
            let a = p as usize;
            let b = (a + 1).min(x.len() - 1);
            let f = p - a as f32;
            x[a.min(x.len() - 1)] * (1.0 - f) + x[b] * f
        })
        .collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let t = std::time::Instant::now();
    let k = Kokoro::open(a.get(1).context("model")?.as_ref())?;
    eprintln!("loaded in {} ms; voices {:?}", t.elapsed().as_millis(), k.voices());
    let voice = &a[2];
    let out = &a[3];
    catsy_infer::pool::Pool::global().pin_caller();
    for (i, ps) in a[4..].iter().enumerate() {
        let _ = k.synthesize(ps, voice, 1.0)?; // warm-up
        let t = std::time::Instant::now();
        let (audio, tm) = k.synthesize(ps, voice, 1.0)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let secs = audio.len() as f64 / 24000.0;
        let peak = audio.iter().fold(0f32, |m, v| m.max(v.abs()));
        println!(
            "[{i}] {ms:.0} ms for {secs:.2} s (RTF {:.3}; text {:.0}, prosody {:.0}, decoder {:.0}, vocoder {:.0}; {} phonemes, {} frames, peak {peak:.2})",
            ms / 1e3 / secs, tm.text_ms, tm.prosody_ms, tm.decoder_ms, tm.generator_ms, tm.phonemes, tm.frames
        );
        write_wav(&format!("{out}/k{i}.wav"), &audio, 24000)?;
        write_wav(&format!("{out}/k{i}_16k.wav"), &to16k(&audio), 16000)?;
    }
    Ok(())
}
