//! Text → espeak-ng → Kokoro → WAV (24 kHz, plus a 16 kHz copy for Whisper).
//! `say espeak_parent_dir kokoro.gguf voice lang out_dir "text" …`
use anyhow::{Context, Result};
use catsy_infer::kokoro::{Kokoro, from_espeak};

fn write_wav(path: &str, x: &[f32], rate: u32) -> Result<()> {
    let mut b = Vec::with_capacity(44 + x.len() * 2);
    for (tag, v) in [(b"RIFF", 36 + x.len() as u32 * 2)] {
        b.extend_from_slice(tag);
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(b"WAVEfmt ");
    for v in [16u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in [1u16, 1] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    for v in [2u16, 16] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(x.len() as u32 * 2).to_le_bytes());
    for v in x {
        b.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, b)?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let [_, data, model, voice, lang, out, texts @ ..] = a.as_slice() else {
        anyhow::bail!("say espeak_parent_dir kokoro.gguf voice lang out_dir text…")
    };
    catsy_espeak::init(data.as_ref())?;
    let k = Kokoro::open(model.as_ref()).context("model")?;
    catsy_infer::pool::Pool::global().pin_caller();
    for (i, text) in texts.iter().enumerate() {
        let t = std::time::Instant::now();
        let ipa = catsy_espeak::phonemize(text, lang)?;
        let g2p_ms = t.elapsed().as_secs_f64() * 1e3;
        let ps = from_espeak(&ipa);
        let t = std::time::Instant::now();
        let (audio, _) = k.synthesize(&ps, voice, 1.0)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let secs = audio.len() as f64 / 24000.0;
        println!("[{i}] g2p {g2p_ms:.1} ms, tts {ms:.0} ms for {secs:.2} s (RTF {:.3}): {ps}", ms / 1e3 / secs);
        write_wav(&format!("{out}/say{i}.wav"), &audio, 24000)?;
        let n = audio.len() * 2 / 3;
        let a16: Vec<f32> = (0..n).map(|j| {
            let p = j as f32 * 1.5;
            let (i0, f) = (p as usize, p.fract());
            audio[i0] * (1.0 - f) + audio[(i0 + 1).min(audio.len() - 1)] * f
        }).collect();
        write_wav(&format!("{out}/say{i}_16k.wav"), &a16, 16000)?;
    }
    Ok(())
}
