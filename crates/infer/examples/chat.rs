//! cargo run --release -p catsy-infer --example chat -- model.gguf "question" ["second question"...]
use std::io::Write;

use catsy_infer::session::{Engine, Sampling};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t = std::time::Instant::now();
    let mut engine = Engine::open(args[0].as_ref(), 4096)?;
    eprintln!("loaded in {} ms", t.elapsed().as_millis());
    let s = engine.session();
    let mut convo = String::from("<|turn>system\nYou are a concise assistant.<turn|>\n");
    for q in &args[1..] {
        convo.push_str(&format!("<|turn>user\n{q}<turn|>\n<|turn>model\n"));
        print!("> {q}\n< ");
        let (reply, st) = s.generate(&convo, &["<turn|>"], 64, &Sampling::default(), |d| {
            print!("{d}");
            std::io::stdout().flush().ok();
            true
        })?;
        println!();
        eprintln!(
            "  [{} prompt tokens, {} reused, prefill {} ms; {} tokens in {} ms]",
            st.prompt_tokens, st.reused_tokens, st.prefill_ms, st.generated_tokens, st.decode_ms
        );
        let names = ["embed", "attn-matmul", "attn-core", "o+ffn", "ple", "logits"];
        let prof: Vec<String> = catsy_infer::model::PROFILE.iter().zip(names).map(|(a, n)| format!("{n} {} ms", a.swap(0, std::sync::atomic::Ordering::Relaxed) / 1_000_000)).collect();
        eprintln!("  [{}]", prof.join(", "));
        let (ns, n) = (catsy_infer::pool::RUN_NS.swap(0, std::sync::atomic::Ordering::Relaxed), catsy_infer::pool::RUNS.swap(0, std::sync::atomic::Ordering::Relaxed));
        eprintln!("  [parallel: {} ms in {n} dispatches]", ns / 1_000_000);
        convo.push_str(&format!("{reply}<turn|>\n"));
    }
    Ok(())
}
