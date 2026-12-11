//! Gemma 4 tokenizer: SPM-style BPE (spaces → '▁', merges over whole lines,
//! `<0xXX>` byte fallback). Control tokens like `<|turn>` written in the text
//! become single tokens, so chat templates are real tokens, never strings.

use std::collections::{BinaryHeap, HashMap};
use std::cmp::Reverse;

use anyhow::{Context, Result};

use crate::gguf::{Gguf, Value};

const SPACE: char = '▁';

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Normal,
    Control,
    Byte,
    Other,
}

pub struct Tokenizer {
    tokens: Vec<String>,
    kinds: Vec<Kind>,
    ids: HashMap<String, u32>,
    /// (left, right) → (rank, merged)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens matched verbatim in input text, grouped by first char.
    specials: HashMap<char, Vec<(String, u32)>>,
    bytes: [u32; 256],
    pub bos: u32,
    pub eos: u32,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let list = g.get("tokenizer.ggml.tokens")?.as_arr().context("tokens")?;
        let tokens: Vec<String> = list.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let kinds: Vec<Kind> = types
            .iter()
            .map(|v| match v.as_u64().unwrap_or(1) {
                1 => Kind::Normal,
                3 | 4 => Kind::Control,
                6 => Kind::Byte,
                _ => Kind::Other,
            })
            .collect();
        let ids: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();

        let mut merges = HashMap::new();
        for (rank, m) in g.get("tokenizer.ggml.merges")?.as_arr().context("merges")?.iter().enumerate() {
            let Some(m) = m.as_str() else { continue };
            // the separator is the first space after the first char (a token may be a lone space-like char)
            let first = m.chars().next().map(char::len_utf8).unwrap_or(0);
            let Some(sp) = m[first..].find(' ').map(|i| i + first) else { continue };
            let (l, r) = (&m[..sp], &m[sp + 1..]);
            if let (Some(&a), Some(&b), Some(&c)) = (ids.get(l), ids.get(r), ids.get(&format!("{l}{r}"))) {
                merges.entry((a, b)).or_insert((rank as u32, c));
            }
        }

        let mut specials: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            if kinds[i] == Kind::Control && !t.is_empty() {
                specials.entry(t.chars().next().unwrap()).or_default().push((t.clone(), i as u32));
            }
        }
        for v in specials.values_mut() {
            v.sort_by(|a, b| b.0.len().cmp(&a.0.len())); // longest match first
        }

        let mut bytes = [0u32; 256];
        for (b, slot) in bytes.iter_mut().enumerate() {
            *slot = *ids.get(&format!("<0x{b:02X}>")).with_context(|| format!("missing byte token {b:02X}"))?;
        }
        let id = |k: &str, d: u32| g.meta.get(k).and_then(Value::as_u64).map(|v| v as u32).unwrap_or(d);
        Ok(Tokenizer { bos: id("tokenizer.ggml.bos_token_id", 2), eos: id("tokenizer.ggml.eos_token_id", 1), tokens, kinds, ids, merges, specials, bytes })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    pub fn kind(&self, id: u32) -> Kind {
        self.kinds.get(id as usize).copied().unwrap_or(Kind::Other)
    }

    /// Encode text; control tokens written in it (`<|turn>`, `<turn|>`...) become single tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut plain_start = 0;
        let mut i = 0;
        while i < text.len() {
            let c = text[i..].chars().next().unwrap();
            if let Some(cands) = self.specials.get(&c) {
                if let Some((s, id)) = cands.iter().find(|(s, _)| text[i..].starts_with(s.as_str())) {
                    self.encode_plain(&text[plain_start..i], &mut out);
                    out.push(*id);
                    i += s.len();
                    plain_start = i;
                    continue;
                }
            }
            i += c.len_utf8();
        }
        self.encode_plain(&text[plain_start..], &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let norm: String = text.chars().map(|c| if c == ' ' { SPACE } else { c }).collect();
        // pre-split: runs of newlines and runs of everything else
        let mut start = 0;
        let b = norm.as_bytes();
        while start < b.len() {
            let nl = b[start] == b'\n';
            let mut end = start;
            while end < b.len() && (b[end] == b'\n') == nl {
                end += 1;
            }
            self.encode_word(&norm[start..end], out);
            start = end;
        }
    }

    fn encode_word(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.ids.get(word) {
            if word.bytes().all(|c| c == b'\n') {
                out.push(id);
                return;
            }
        }
        // symbols: (token id or None, text range), doubly linked
        struct Sym {
            id: Option<u32>,
            start: usize,
            len: usize,
            prev: usize,
            next: usize,
        }
        const NONE: usize = usize::MAX;
        let mut syms: Vec<Sym> = Vec::new();
        for (i, (pos, c)) in word.char_indices().enumerate() {
            let len = c.len_utf8();
            syms.push(Sym { id: self.ids.get(&word[pos..pos + len]).copied(), start: pos, len, prev: if i == 0 { NONE } else { i - 1 }, next: i + 1 });
        }
        if let Some(last) = syms.last_mut() {
            last.next = NONE;
        }
        // min-heap of (rank, left index, left id, right id) — stale entries are skipped
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>, syms: &[Sym], l: usize| {
            let r = syms[l].next;
            if r == NONE {
                return;
            }
            if let (Some(a), Some(b)) = (syms[l].id, syms[r].id) {
                if let Some(&(rank, _)) = self.merges.get(&(a, b)) {
                    heap.push(Reverse((rank, l, a, b)));
                }
            }
        };
        for l in 0..syms.len() {
            push(&mut heap, &syms, l);
        }
        while let Some(Reverse((_, l, a, b))) = heap.pop() {
            let r = syms[l].next;
            if syms[l].len == 0 || r == NONE || syms[l].id != Some(a) || syms[r].id != Some(b) {
                continue; // stale
            }
            let merged = self.merges[&(a, b)].1;
            syms[l].id = Some(merged);
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            let rn = syms[r].next;
            syms[l].next = rn;
            if rn != NONE {
                syms[rn].prev = l;
            }
            let p = syms[l].prev;
            if p != NONE {
                push(&mut heap, &syms, p);
            }
            push(&mut heap, &syms, l);
        }
        let mut i = if syms.is_empty() { NONE } else { 0 };
        while i != NONE {
            let s = &syms[i];
            match s.id {
                Some(id) => out.push(id),
                None => out.extend(word[s.start..s.start + s.len].bytes().map(|b| self.bytes[b as usize])),
            }
            i = s.next;
        }
    }

    /// Raw bytes of one token (byte tokens → their byte, '▁' → space).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return vec![] };
        if self.kind(id) == Kind::Byte {
            if let Ok(b) = u8::from_str_radix(t.trim_start_matches("<0x").trim_end_matches('>'), 16) {
                return vec![b];
            }
        }
        t.replace(SPACE, " ").into_bytes()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
