//! Prefill cost at long context: a ~3.4k-token prompt, then a short new turn
//! on top of it (what a cached app turn does).
use catsy_infer::session::{Engine, Sampling};
use std::sync::atomic::Ordering::Relaxed;

fn profile(label: &str) {
    let names = ["embed", "attn-matmul", "attn-core", "o+ffn", "ple", "logits"];
    let prof: Vec<String> = catsy_infer::model::PROFILE.iter().zip(names).map(|(a, n)| format!("{n} {}", a.swap(0, Relaxed) / 1_000_000)).collect();
    let (ns, n) = (catsy_infer::pool::RUN_NS.swap(0, Relaxed), catsy_infer::pool::RUNS.swap(0, Relaxed));
    eprintln!("  {label}: [{}] ms; parallel {} ms in {n} dispatches", prof.join(", "), ns / 1_000_000);
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).expect("model.gguf");
    let mut e = Engine::open(path.as_ref(), 8192)?;
    let mut sys = String::from("<|turn>system\nYou are a helpful assistant. Reference notes follow.\n");
    for i in 0..170 {
        sys.push_str(&format!("Note {i}: the tool number {i} sets option {} to value {}.\n", i * 7 % 13, i * 31 % 97));
    }
    sys.push_str("<turn|>\n");
    let s = Sampling::default();
    let p1 = format!("{sys}<|turn>user\nSay hi.<turn|>\n<|turn>model\n");
    let (_, st) = e.session().generate(&p1, &["<turn|>"], 1, &s, |_| true)?;
    eprintln!("cold: {} tokens, prefill {} ms ({:.1} tok/s)", st.prompt_tokens, st.prefill_ms, st.prompt_tokens as f64 * 1000.0 / st.prefill_ms as f64);
    profile("cold");
    let turn = "<context>\ntime 10:14 (say \"10h14\") Fri 11 Dec 2026\nmood happy · energy 60 · affection 80 · away 2 min\nbattery 100% · wifi · user is in Catsy\n</context>\net la batterie, il m'en reste combien maintenant ?";
    let p2 = format!("{sys}<|turn>user\nSay hi.<turn|>\n<|turn>model\nhi<turn|>\n<|turn>user\n{turn}<turn|>\n<|turn>model\n");
    let (out, st) = e.session().generate(&p2, &["<turn|>"], 8, &s, |_| true)?;
    eprintln!("turn: {} tokens ({} cached), prefill {} ms for {} new; {} tokens in {} ms: {out:?}", st.prompt_tokens, st.reused_tokens, st.prefill_ms, st.prompt_tokens - st.reused_tokens, st.generated_tokens, st.decode_ms);
    profile("turn");
    Ok(())
}
