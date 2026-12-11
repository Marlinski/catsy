//! One long-lived conversation over the model: the KV cache survives between
//! calls, and each call only computes the tokens after the longest prefix it
//! shares with what is already cached.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;

use crate::gguf::Gguf;
use crate::model::{KvCache, Model};
use crate::tokenizer::Tokenizer;

pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.0, top_k: 40, top_p: 0.95, seed: 0x5eed }
    }
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub prefill_ms: u128,
    pub generated_tokens: usize,
    pub decode_ms: u128,
}

/// Owns the mapped model file; the model borrows from it.
pub struct Engine {
    // field order: `session` (borrowing) drops before `gguf`
    session: Session<'static>,
    _gguf: Box<Gguf>,
}

impl Engine {
    pub fn open(path: &Path, context: usize) -> Result<Self> {
        let gguf = Box::new(Gguf::open(path)?);
        // SAFETY: the Gguf lives in a Box owned by Engine and is dropped after
        // the session that borrows it (field order); it is never moved out.
        let g: &'static Gguf = unsafe { &*(gguf.as_ref() as *const Gguf) };
        let session = Session::new(g, context)?;
        Ok(Engine { session, _gguf: gguf })
    }

    pub fn session(&mut self) -> &mut Session<'static> {
        &mut self.session
    }

    /// Size + modification time of the model file: a cache saved for another file is ignored.
    pub fn model_id(path: &Path) -> u64 {
        let m = std::fs::metadata(path).ok();
        let len = m.as_ref().map(|m| m.len()).unwrap_or(0);
        let mtime = m.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        len ^ mtime.rotate_left(32)
    }
}

pub struct Session<'a> {
    pub model: Model<'a>,
    pub tok: Tokenizer,
    cache: KvCache,
    /// Tokens whose K/V are in the cache, in order.
    cached: Vec<u32>,
    /// Tokens whose K/V are on disk (see [`Session::persist`]).
    persisted: Vec<u32>,
    eog: Vec<u32>,
    rng: u64,
}

impl<'a> Session<'a> {
    pub fn new(g: &'a Gguf, context: usize) -> Result<Self> {
        let model = Model::load(g)?;
        let tok = Tokenizer::from_gguf(g)?;
        let cache = KvCache::new(&model, context);
        let eog = ["<eos>", "<turn|>", "<|tool_response>"].iter().filter_map(|t| tok.id(t)).chain([tok.eos]).collect();
        Ok(Session { model, tok, cache, cached: vec![], persisted: vec![], eog, rng: 0x5eed })
    }

    pub fn context(&self) -> usize {
        self.cache.capacity
    }

    /// Save the cache next to `dir` incrementally: only positions that changed
    /// since the last save are written (a turn appends a few dozen records).
    pub fn persist(&mut self, dir: &Path, model_id: u64) -> Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        std::fs::create_dir_all(dir)?;
        let n = self.cached.len().min(self.cache.len);
        let common = self.persisted.iter().zip(&self.cached[..n]).take_while(|(a, b)| a == b).count();
        let rs = self.cache.record_size();
        let mut kv = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(dir.join("kv.bin"))?;
        kv.set_len((common * rs) as u64)?;
        kv.seek(SeekFrom::Start((common * rs) as u64))?;
        let mut buf = Vec::with_capacity((n - common) * rs);
        for p in common..n {
            self.cache.write_record(p, &mut buf);
        }
        kv.write_all(&buf)?;
        kv.sync_data()?;
        // tokens last: a crash leaves a valid (shorter) cache
        let mut t = Vec::with_capacity(16 + n * 4);
        t.extend_from_slice(b"CKV1");
        t.extend_from_slice(&model_id.to_le_bytes());
        t.extend_from_slice(&(rs as u32).to_le_bytes());
        for id in &self.cached[..n] {
            t.extend_from_slice(&id.to_le_bytes());
        }
        let tmp = dir.join("tokens.tmp");
        std::fs::write(&tmp, &t)?;
        std::fs::rename(&tmp, dir.join("tokens.bin"))?;
        self.persisted = self.cached[..n].to_vec();
        Ok(())
    }

    /// Load a cache saved by [`Session::persist`]; returns how many positions were restored.
    pub fn restore(&mut self, dir: &Path, model_id: u64) -> Result<usize> {
        let Ok(t) = std::fs::read(dir.join("tokens.bin")) else { return Ok(0) };
        let rs = self.cache.record_size();
        if t.len() < 16 || &t[..4] != b"CKV1" || u64::from_le_bytes(t[4..12].try_into()?) != model_id || u32::from_le_bytes(t[12..16].try_into()?) as usize != rs {
            return Ok(0);
        }
        let tokens: Vec<u32> = t[16..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let kv = std::fs::read(dir.join("kv.bin")).unwrap_or_default();
        let n = tokens.len().min(kv.len() / rs).min(self.cache.capacity);
        for p in 0..n {
            self.cache.read_record(p, &kv[p * rs..(p + 1) * rs]);
        }
        self.cached = tokens[..n].to_vec();
        self.persisted = self.cached.clone();
        self.cache.len = n;
        Ok(n)
    }

    /// Forget everything (the next call recomputes the whole prompt).
    pub fn reset(&mut self) {
        self.cached.clear();
        self.cache.len = 0;
    }

    /// Generate a continuation of `prompt` (full text, chat template included).
    /// `on_text` receives decoded text as it is produced and returns false to stop.
    pub fn generate(
        &mut self,
        prompt: &str,
        stops: &[&str],
        max_tokens: usize,
        sampling: &Sampling,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<(String, Stats)> {
        let mut ids = vec![self.tok.bos];
        ids.extend(self.tok.encode(prompt));
        if ids.len() + max_tokens > self.cache.capacity {
            anyhow::bail!("prompt of {} tokens + {max_tokens} does not fit the {}-token context", ids.len(), self.cache.capacity);
        }
        // reuse the common prefix; always recompute at least the last prompt token for its logits
        let common = self.cached.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        self.cached.truncate(common);
        let mut stats = Stats { prompt_tokens: ids.len(), reused_tokens: common, ..Default::default() };
        self.rng = sampling.seed;

        crate::pool::Pool::global().pin_caller();
        let t0 = Instant::now();
        let mut logits = vec![];
        for chunk in ids[common..].chunks(64) {
            let pos = self.cached.len();
            logits = self.model.forward(chunk, pos, &mut self.cache);
            self.cached.extend_from_slice(chunk);
        }
        stats.prefill_ms = t0.elapsed().as_millis();

        let t1 = Instant::now();
        let mut bytes: Vec<u8> = vec![];
        let mut text = String::new();
        let mut emitted = 0usize; // bytes of `text` already given to on_text
        let hold = stops.iter().map(|s| s.len()).max().unwrap_or(1).saturating_sub(1);
        for _ in 0..max_tokens {
            let next = self.sample(&logits, sampling);
            if self.eog.contains(&next) {
                break;
            }
            stats.generated_tokens += 1;
            bytes.extend(self.tok.token_bytes(next));
            // only valid UTF-8 goes out; keep a partial character for the next token
            let valid = match std::str::from_utf8(&bytes) {
                Ok(s) => s.len(),
                Err(e) => e.valid_up_to(),
            };
            text.push_str(std::str::from_utf8(&bytes[..valid]).unwrap());
            bytes.drain(..valid);
            if let Some(cut) = stops.iter().filter_map(|s| text.find(s)).min() {
                text.truncate(cut);
                if cut > emitted {
                    on_text(&text[emitted..]);
                }
                emitted = text.len();
                // the stop token itself is in the cache; drop it so the next turn re-renders cleanly
                self.cached.push(next);
                break;
            }
            let safe = floor_char(&text, text.len().saturating_sub(hold)).max(emitted);
            if safe > emitted {
                if !on_text(&text[emitted..safe]) {
                    emitted = safe;
                    self.cached.push(next);
                    break;
                }
                emitted = safe;
            }
            let pos = self.cached.len();
            if pos + 1 >= self.cache.capacity {
                break;
            }
            self.cached.push(next);
            logits = self.model.forward(&[next], pos, &mut self.cache);
        }
        if text.len() > emitted {
            on_text(&text[emitted..]);
        }
        stats.decode_ms = t1.elapsed().as_millis();
        // the cache holds the prompt + what was generated; the next prompt
        // usually starts with exactly that, so only its new tail is computed
        self.cached.truncate(self.cache.len.min(self.cached.len()));
        Ok((text, stats))
    }

    fn sample(&mut self, logits: &[f32], s: &Sampling) -> u32 {
        if s.temperature <= 0.0 {
            return argmax(logits);
        }
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        let k = s.top_k.clamp(1, logits.len());
        idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(k);
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let max = logits[idx[0]];
        let mut p: Vec<f32> = idx.iter().map(|&i| ((logits[i] - max) / s.temperature).exp()).collect();
        let sum: f32 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= sum);
        let mut cum = 0.0;
        let mut n = p.len();
        for (i, v) in p.iter().enumerate() {
            cum += v;
            if cum >= s.top_p {
                n = i + 1;
                break;
            }
        }
        // xorshift
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let r = (self.rng >> 11) as f32 / (1u64 << 53) as f32 * p[..n].iter().sum::<f32>();
        let mut acc = 0.0;
        for i in 0..n {
            acc += p[i];
            if r < acc {
                return idx[i] as u32;
            }
        }
        idx[n - 1] as u32
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0)
}

fn floor_char(s: &str, mut i: usize) -> usize {
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}
