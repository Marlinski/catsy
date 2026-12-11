//! Text → IPA phonemes with espeak-ng, the front end Kokoro was trained on.
//!
//! espeak-ng keeps global state and is not thread-safe, so every call goes
//! through one lock. Initialise once with the directory that *contains*
//! `espeak-ng-data` (see `scripts/build-espeak.sh` for a French-only set).
//!
//! Licence: espeak-ng is GPL-3.0-or-later and is linked statically.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Result, bail};

/// Clause punctuation espeak consumes; it is put back after each clause's
/// phonemes (Kokoro uses it for pauses and intonation).
const PUNCT: &[char] = &['.', ',', '!', '?', ';', ':', '…', '—', '«', '»', '“', '”', '(', ')'];

static STATE: Mutex<Option<String>> = Mutex::new(None); // current voice

#[cfg(espeak)]
mod ffi {
    use std::ffi::{c_char, c_int, c_void};
    pub const AUDIO_OUTPUT_SYNCHRONOUS: c_int = 2;
    pub const CHARS_UTF8: c_int = 1;
    pub const PHONEMES_IPA: c_int = 0x02;
    pub const PHONEMES_TIE: c_int = 0x80;
    unsafe extern "C" {
        pub fn espeak_Initialize(output: c_int, buflength: c_int, path: *const c_char, options: c_int) -> c_int;
        pub fn espeak_SetVoiceByName(name: *const c_char) -> c_int;
        pub fn espeak_TextToPhonemes(textptr: *mut *const c_void, textmode: c_int, phonememode: c_int) -> *const c_char;
    }
}

/// Whether this build has espeak-ng linked in.
pub fn available() -> bool {
    cfg!(espeak)
}

/// Load the data (once per process; later calls are no-ops).
pub fn init(data_parent: &Path) -> Result<()> {
    let mut st = STATE.lock().unwrap();
    if st.is_some() {
        return Ok(());
    }
    #[cfg(espeak)]
    {
        if !data_parent.join("espeak-ng-data").is_dir() {
            bail!("no espeak-ng-data in {}", data_parent.display());
        }
        let p = std::ffi::CString::new(data_parent.to_string_lossy().as_bytes())?;
        // SAFETY: valid C string; called under the lock.
        let rate = unsafe { ffi::espeak_Initialize(ffi::AUDIO_OUTPUT_SYNCHRONOUS, 0, p.as_ptr(), 0) };
        if rate <= 0 {
            bail!("espeak-ng failed to initialise from {}", data_parent.display());
        }
        *st = Some(String::new());
        Ok(())
    }
    #[cfg(not(espeak))]
    {
        let _ = data_parent;
        bail!("espeak-ng is not linked in this build")
    }
}

/// IPA phonemes for `text` in `voice` (e.g. "fr"), with stress marks, '^'
/// tying multi-letter phonemes, words separated by spaces and clause
/// punctuation kept — the format misaki feeds Kokoro.
pub fn phonemize(text: &str, voice: &str) -> Result<String> {
    let mut st = STATE.lock().unwrap();
    let Some(current) = st.as_mut() else { bail!("espeak-ng not initialised") };
    #[cfg(espeak)]
    {
        if current != voice {
            let v = std::ffi::CString::new(voice)?;
            // SAFETY: valid C string; under the lock.
            if unsafe { ffi::espeak_SetVoiceByName(v.as_ptr()) } != 0 {
                bail!("espeak-ng has no voice {voice}");
            }
            *current = voice.to_string();
        }
        let c = std::ffi::CString::new(text.replace('\0', " "))?;
        let base = c.as_ptr();
        let end = c.as_bytes().len();
        let mut ptr: *const std::ffi::c_void = base.cast();
        let mode = ffi::PHONEMES_IPA | ffi::PHONEMES_TIE | ((b'^' as i32) << 8);
        let mut out = String::new();
        while !ptr.is_null() {
            let start = ptr as usize - base as usize;
            // SAFETY: `ptr` points into `c` (or is advanced by espeak within it); under the lock.
            let ps = unsafe { ffi::espeak_TextToPhonemes(&mut ptr, ffi::CHARS_UTF8, mode) };
            let stop = if ptr.is_null() { end } else { ptr as usize - base as usize };
            if !ps.is_null() {
                // SAFETY: espeak returns a NUL-terminated buffer valid until the next call.
                let s = unsafe { std::ffi::CStr::from_ptr(ps) }.to_string_lossy();
                let s = s.trim();
                if !s.is_empty() {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(s);
                }
            }
            // the punctuation that closed this clause (mid-text, espeak's
            // pointer is one character past the clause: it read ahead)
            let consumed = &text.as_bytes()[start.min(text.len())..stop.min(text.len())];
            let mut consumed: Vec<char> = String::from_utf8_lossy(consumed).chars().collect();
            if !ptr.is_null() {
                consumed.pop();
            }
            if let Some(&p) = consumed.iter().rev().find(|c| !c.is_whitespace()).filter(|ch| PUNCT.contains(ch)) {
                out.push(p);
            }
        }
        Ok(out)
    }
    #[cfg(not(espeak))]
    {
        let _ = (text, voice, current);
        bail!("espeak-ng is not linked in this build")
    }
}
