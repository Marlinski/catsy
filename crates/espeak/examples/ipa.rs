//! Print espeak's IPA for each argument: `ipa espeak_parent_dir lang "text" …`
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    catsy_espeak::init(a[1].as_ref())?;
    for t in &a[3..] {
        println!("{}", catsy_espeak::phonemize(t, &a[2])?);
    }
    Ok(())
}
