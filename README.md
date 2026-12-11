# Catsy 🐱

An always-on phone companion: a lazy, bubbly, affectionate cat that can actually use your phone. It has one continuous session, persistent state, background helpers, voice, a home-screen widget, and it sulks if you ignore it.

| Path | What |
|---|---|
| `crates/harness` | Rust agent harness. It's event-sourced (SQLite + files) and plugin-based, with background agents, hooks, approvals, and a decision model slot (Laya/Jev) |
| `crates/phone` | Phone tools over a host contract. Includes an ADB dev host, a fake host and web tools |
| `crates/infer` | Catsy's own inference engine for Gemma 4 (GGUF, Q4_0/Q8_0): NEON/i8mm kernels, pinned spinning thread pool, KV cache reused across turns and saved to disk |
| `crates/ffi` | UniFFI bindings for the Android app |
| `crates/cli` | `catsy`, a terminal companion. `catsy --adb` drives a USB-connected phone |
| `android/` | Kotlin/Compose app: service, host implementation, on-device Gemma through `crates/infer`, sherpa-onnx voice, animated cat, widget |
| `docs/ARCHITECTURE.md` | How it fits together |

## Try it

```sh
cargo test --workspace                 # harness + phone + ffi tests

# Terminal companion against any OpenAI-compatible server
# (e.g. llama-server with Gemma, or an online API):
CATSY_LLM_URL=http://127.0.0.1:8080/v1 cargo run -p catsy
CATSY_LLM_URL=... cargo run -p catsy -- --adb       # control a USB-debugging phone

# Optional decision model (gate + triggers):
CATSY_DECIDE_URL=http://localhost:8000   # laya-serve
TYPESAFE_API_KEY=...                     # or Jev

# Android
scripts/build-android.sh                 # Rust .so + Kotlin bindings
cd android && ./gradlew assembleDebug    # needs JAVA_HOME (JDK 17+) and the Android SDK
```

On the phone, open Settings in Catsy:
- import or download a Gemma 4 `.gguf` model (Q4_0), or set an online API;
- install a voice;
- enable accessibility and notification access;
- grant the permissions.
