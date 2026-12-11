//! Links the static espeak-ng built by `scripts/build-espeak.sh`
//! (`.models/espeak/<target>/`, or `$CATSY_ESPEAK_DIR/<target>/`). Without
//! it the crate still builds, as a stub whose calls return an error.
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(espeak)");
    println!("cargo::rerun-if-env-changed=CATSY_ESPEAK_DIR");
    let target = std::env::var("TARGET").unwrap();
    let root = std::env::var("CATSY_ESPEAK_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../.models/espeak")
    });
    let dir = root.join(&target);
    let lib = dir.join("libespeak-ng.a");
    println!("cargo::rerun-if-changed={}", lib.display());
    if !lib.exists() {
        println!("cargo::warning=espeak-ng not built for {target} (run scripts/build-espeak.sh); phonemization disabled");
        return;
    }
    println!("cargo::rustc-cfg=espeak");
    println!("cargo::rustc-link-search=native={}", dir.display());
    println!("cargo::rustc-link-lib=static=espeak-ng");
    println!("cargo::rustc-link-lib=static=ucd");
    println!("cargo::rustc-link-lib=m");
}
