//! Minimal GGUF v3 reader: metadata + tensor directory over a memory map.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use memmap2::Mmap;

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U(v) => Some(*v),
            Value::I(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F(v) => Some(*v),
            Value::U(v) => Some(*v as f64),
            Value::I(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// ggml tensor types we know about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    BF16,
}

impl DType {
    fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::Q4_0,
            8 => DType::Q8_0,
            30 => DType::BF16,
            _ => bail!("unsupported ggml tensor type {id}"),
        })
    }
    /// (elements per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        match self {
            DType::F32 => (1, 4),
            DType::F16 | DType::BF16 => (1, 2),
            DType::Q4_0 => (32, 18),
            DType::Q8_0 => (32, 34),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// ggml order: dims[0] is the contiguous (row) length.
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub offset: usize,
}

impl TensorInfo {
    pub fn elements(&self) -> usize {
        self.dims.iter().product()
    }
    pub fn bytes(&self) -> usize {
        let (be, bb) = self.dtype.block();
        self.elements() / be * bb
    }
}

pub struct Gguf {
    map: Mmap,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    data_start: usize,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.b.get(self.p..self.p + n).context("truncated gguf")?;
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U(self.take(1)?[0] as u64),
            1 => Value::I(self.take(1)?[0] as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.take(2)?.try_into()?) as u64),
            3 => Value::I(i16::from_le_bytes(self.take(2)?.try_into()?) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_le_bytes(self.take(4)?.try_into()?) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_le_bytes(self.take(8)?.try_into()?)),
            _ => bail!("bad gguf value type {t}"),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the model file is read-only for the lifetime of the engine.
        let map = unsafe { Mmap::map(&file)? };
        let mut c = Cursor { b: &map, p: 0 };
        if c.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = c.u32()?;
        if version < 2 {
            bail!("GGUF v{version} not supported");
        }
        let nt = c.u64()? as usize;
        let nk = c.u64()? as usize;
        let mut meta = HashMap::new();
        for _ in 0..nk {
            let k = c.string()?;
            let t = c.u32()?;
            meta.insert(k, c.value(t)?);
        }
        let mut tensors = HashMap::new();
        for _ in 0..nt {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()? as usize);
            }
            let dtype = DType::from_id(c.u32()?)?;
            let offset = c.u64()? as usize;
            tensors.insert(name, TensorInfo { dims, dtype, offset });
        }
        let align = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32) as usize;
        let data_start = c.p.div_ceil(align) * align;
        let g = Gguf { map, meta, tensors, data_start };
        for (n, t) in &g.tensors {
            if g.data_start + t.offset + t.bytes() > g.map.len() {
                bail!("tensor {n} runs past the end of the file");
            }
        }
        Ok(g)
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        let start = self.data_start + t.offset;
        Ok((t, &self.map[start..start + t.bytes()]))
    }

    pub fn get(&self, key: &str) -> Result<&Value> {
        self.meta.get(key).with_context(|| format!("missing metadata {key}"))
    }
    pub fn u(&self, key: &str) -> Result<usize> {
        Ok(self.get(key)?.as_u64().with_context(|| format!("{key} is not an integer"))? as usize)
    }
    pub fn f(&self, key: &str) -> Result<f32> {
        Ok(self.get(key)?.as_f64().with_context(|| format!("{key} is not a number"))? as f32)
    }
}

/// Values the [`Writer`] can store.
pub enum WValue {
    U32(u32),
    F32(f32),
    Str(String),
    U32s(Vec<u32>),
    Strs(Vec<String>),
}

/// Minimal GGUF v3 writer (what our converters need).
#[derive(Default)]
pub struct Writer {
    meta: Vec<(String, WValue)>,
    tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
}

impl Writer {
    pub fn meta(&mut self, key: &str, v: WValue) {
        self.meta.push((key.to_string(), v));
    }

    /// `dims` in GGUF order (fastest first: [cols, rows]).
    pub fn tensor(&mut self, name: &str, dims: Vec<usize>, dtype: DType, data: Vec<u8>) {
        let id = match dtype {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::Q4_0 => 2,
            DType::Q8_0 => 8,
            DType::BF16 => 30,
        };
        self.tensors.push((name.to_string(), dims, id, data));
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        const ALIGN: usize = 32;
        let mut h: Vec<u8> = vec![];
        let s = |h: &mut Vec<u8>, x: &str| {
            h.extend_from_slice(&(x.len() as u64).to_le_bytes());
            h.extend_from_slice(x.as_bytes());
        };
        h.extend_from_slice(b"GGUF");
        h.extend_from_slice(&3u32.to_le_bytes());
        h.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        h.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
        for (k, v) in &self.meta {
            s(&mut h, k);
            match v {
                WValue::U32(x) => {
                    h.extend_from_slice(&4u32.to_le_bytes());
                    h.extend_from_slice(&x.to_le_bytes());
                }
                WValue::F32(x) => {
                    h.extend_from_slice(&6u32.to_le_bytes());
                    h.extend_from_slice(&x.to_le_bytes());
                }
                WValue::Str(x) => {
                    h.extend_from_slice(&8u32.to_le_bytes());
                    s(&mut h, x);
                }
                WValue::U32s(xs) => {
                    h.extend_from_slice(&9u32.to_le_bytes());
                    h.extend_from_slice(&4u32.to_le_bytes());
                    h.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        h.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WValue::Strs(xs) => {
                    h.extend_from_slice(&9u32.to_le_bytes());
                    h.extend_from_slice(&8u32.to_le_bytes());
                    h.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        s(&mut h, x);
                    }
                }
            }
        }
        let mut off = 0usize;
        for (name, dims, id, data) in &self.tensors {
            s(&mut h, name);
            h.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                h.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            h.extend_from_slice(&id.to_le_bytes());
            h.extend_from_slice(&(off as u64).to_le_bytes());
            off = (off + data.len()).div_ceil(ALIGN) * ALIGN;
        }
        h.resize(h.len().div_ceil(ALIGN) * ALIGN, 0);
        let mut f = std::io::BufWriter::new(File::create(path)?);
        f.write_all(&h)?;
        for (_, _, _, data) in &self.tensors {
            f.write_all(data)?;
            let pad = data.len().div_ceil(ALIGN) * ALIGN - data.len();
            f.write_all(&vec![0u8; pad])?;
        }
        f.flush()?;
        Ok(())
    }
}
