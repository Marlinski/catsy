//! Needs the GGUF model: CATSY_GGUF=/path/to/gemma-4-E2B-it-Q4_0.gguf (skips otherwise).

use catsy_infer::gguf::Gguf;
use catsy_infer::tokenizer::Tokenizer;

fn tok() -> Option<Tokenizer> {
    let p = std::env::var("CATSY_GGUF").ok()?;
    Some(Tokenizer::from_gguf(&Gguf::open(p.as_ref()).unwrap()).unwrap())
}

#[test]
fn round_trips_and_keeps_digits() {
    let Some(t) = tok() else { return eprintln!("CATSY_GGUF not set, skipping") };
    for s in ["Batterie : 97 % (en charge).", "Il est 09:05, vendredi 11 décembre 2026.", "Hello world\n\n  indented 🙂 ünïcödé", "8, 9, 10, 11, 12"] {
        let ids = t.encode(s);
        assert_eq!(t.decode(&ids), s, "round trip of {s:?}: {ids:?}");
    }
    let ids = t.encode("97");
    let pieces: Vec<_> = ids.iter().map(|&i| t.decode(&[i])).collect();
    eprintln!("97 → {pieces:?}");
}

#[test]
fn chat_tokens_are_single_tokens() {
    let Some(t) = tok() else { return };
    let ids = t.encode("<|turn>user\nsalut<turn|>\n<|turn>model\n");
    let turn = t.id("<|turn>").expect("<|turn> in vocab");
    let end = t.id("<turn|>").expect("<turn|> in vocab");
    assert_eq!(ids[0], turn);
    assert!(ids.contains(&end));
    eprintln!("{ids:?}");
}

#[test]
fn cache_survives_a_restart() {
    use catsy_infer::session::{Engine, Sampling};
    let Ok(p) = std::env::var("CATSY_GGUF") else { return };
    if std::env::var_os("CATSY_SLOW_TESTS").is_none() {
        return eprintln!("set CATSY_SLOW_TESTS=1 to run the model");
    }
    let dir = tempfile::tempdir().unwrap();
    let id = Engine::model_id(p.as_ref());
    let prompt = "<|turn>user\nSay OK.<turn|>\n<|turn>model\n";
    let first = {
        let mut e = Engine::open(p.as_ref(), 256).unwrap();
        let (out, _) = e.session().generate(prompt, &["<turn|>"], 4, &Sampling::default(), |_| true).unwrap();
        e.session().persist(dir.path(), id).unwrap();
        out
    };
    let mut e = Engine::open(p.as_ref(), 256).unwrap();
    assert!(e.session().restore(dir.path(), id).unwrap() > 5);
    let (again, st) = e.session().generate(prompt, &["<turn|>"], 4, &Sampling::default(), |_| true).unwrap();
    assert_eq!(first, again);
    assert!(st.reused_tokens + 1 >= st.prompt_tokens, "{st:?}");
}
