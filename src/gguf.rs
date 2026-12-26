//! Models in the GGUF of llama.cpp: weights, tokenizer and chat template in one file, and numbers
//! that tell which network to build.

mod network;
mod small;
mod tokenizer;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use tokenizers::Tokenizer;
use tract_nnef::prelude::*;

/// A value of the metadata.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    Integer(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Integers(Vec<i64>),
    Floats(Vec<f64>),
    Strings(Vec<String>),
}

/// Where a tensor is, and how it is written.
#[derive(Clone, Debug)]
struct Info {
    /// As in tract, the rows first: GGUF has it the other way around.
    shape: Vec<usize>,
    kind: u32,
    /// The file it is in, among those of the model.
    part: usize,
    offset: u64,
    /// Whether the network has used it.
    read: bool,
}

/// What the file says of itself, and the rest for reading later.
pub(crate) struct Gguf<R> {
    parts: Vec<Part<R>>,
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, Info>,
}

/// One of the files that a model may be cut into.
struct Part<R> {
    from: R,
    /// Where tensors start, and where the file ends.
    data: u64,
    end: u64,
}

/// What is needed besides the network.
pub(crate) struct Loaded {
    pub(crate) model: TypedModel,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) template: Option<Template>,
    /// Tokens that end an answer.
    pub(crate) end: Vec<u32>,
}

/// A chat template, and the tokens it may ask for.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "template"), allow(dead_code))]
pub(crate) struct Template {
    pub(crate) source: String,
    pub(crate) bos: String,
    pub(crate) eos: String,
}

pub(crate) fn load(path: &Path) -> Result<Loaded> {
    let open = |path: &Path| {
        let file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
        Gguf::open(BufReader::with_capacity(1 << 20, file))
            .with_context(|| format!("Loading {}", path.display()))
    };
    let mut file = open(path)?;
    let count = file.count_of_parts();
    if count > 1 {
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        let end = format!("-00001-of-{count:05}.gguf");
        let start = name.strip_suffix(&end).with_context(|| {
            format!("{name} is one of {count} parts: load the first, whose name ends with {end}")
        })?;
        for ix in 2..=count {
            file.join(open(&path.with_file_name(format!("{start}-{ix:05}-of-{count:05}.gguf")))?)?;
        }
    }
    file.load().with_context(|| format!("Loading {}", path.display()))
}

pub(crate) fn load_from<R: Read + Seek>(from: R) -> Result<Loaded> {
    Gguf::open(from)?.load()
}
impl<R: Read + Seek> Gguf<R> {
    fn load(mut self) -> Result<Loaded> {
        let (count, tensors) = (self.count_of_parts(), self.integer("split.tensors.count"));
        ensure!(self.parts.len() == count, "{} of the {count} parts are there", self.parts.len());
        ensure!(
            count == 1 || tensors.is_none_or(|n| n == self.tensors.len() as i64),
            "The parts hold {} tensors rather than {tensors:?}",
            self.tensors.len()
        );
        let tokenizer = self.tokenizer()?;
        let template = self.template();
        let end = self.ends();
        Ok(Loaded { model: self.network()?, tokenizer, template, end })
    }

    fn count_of_parts(&self) -> usize {
        self.integer("split.count").map_or(1, |count| count.max(1) as usize)
    }

    /// Adds the tensors of the part that comes next.
    fn join(&mut self, next: Gguf<R>) -> Result<()> {
        let ix = self.parts.len();
        let said = next.integer("split.no");
        ensure!(said == Some(ix as i64), "Part {ix}, from 0, says it is {said:?}");
        for (name, info) in next.tensors {
            let twice = self.tensors.insert(name.clone(), Info { part: ix, ..info }).is_some();
            ensure!(!twice, "{name} is in two parts");
        }
        self.parts.extend(next.parts);
        Ok(())
    }

    pub(crate) fn open(mut from: R) -> Result<Gguf<R>> {
        let end = from.seek(SeekFrom::End(0))?;
        from.rewind()?;
        let mut read = Reader { from: &mut from, left: end };
        ensure!(&read.bytes::<4>()? == b"GGUF", "Not a GGUF file");
        let version = read.u32()?;
        ensure!((2..=3).contains(&version), "GGUF version {version}: 2 and 3 are known");
        // Entries take 8 bytes at least: a count past that is wrong, and would take all memory.
        let tensor_count = read.count(8)?;
        let metadata_count = read.count(8)?;
        let mut metadata = HashMap::new();
        for _ in 0..metadata_count {
            let key = read.string()?;
            let kind = read.u32()?;
            let value = read.value(kind).with_context(|| format!("Reading {key}"))?;
            metadata.insert(key, value);
        }
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = read.string()?;
            let rank = read.u32()?;
            ensure!((1..=4).contains(&rank), "{name} has {rank} axes");
            let mut shape = vec![];
            for _ in 0..rank {
                shape.insert(0, usize::try_from(read.u64()?)?);
            }
            let (kind, offset) = (read.u32()?, read.u64()?);
            tensors.insert(name, Info { shape, kind, part: 0, offset, read: false });
        }
        let at = end - read.left;
        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(Value::Integer(n)) if *n > 0 && *n % 8 == 0 => *n as u64,
            Some(other) => bail!("Wrong alignment: {other:?}"),
        };
        let part = Part { from, data: at.next_multiple_of(alignment), end };
        Ok(Gguf { parts: vec![part], metadata, tensors })
    }

    fn string(&self, key: &str) -> Result<&str> {
        match self.metadata.get(key) {
            Some(Value::String(value)) => Ok(value),
            other => Err(anyhow!("{key} should be text, it is {other:?}")),
        }
    }

    fn strings(&self, key: &str) -> Result<&[String]> {
        match self.metadata.get(key) {
            Some(Value::Strings(value)) => Ok(value),
            _ => Err(anyhow!("{key} is missing, or no list of texts")),
        }
    }

    fn integer(&self, key: &str) -> Option<i64> {
        match self.metadata.get(key)? {
            Value::Integer(value) => Some(*value),
            _ => None,
        }
    }

    fn float(&self, key: &str) -> Option<f64> {
        match self.metadata.get(key)? {
            Value::Integer(value) => Some(*value as f64),
            Value::Float(value) => Some(*value),
            _ => None,
        }
    }

    fn bool(&self, key: &str) -> Option<bool> {
        match self.metadata.get(key)? {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The token that plays a role: `bos`, `eos`...
    fn special(&self, role: &str) -> Option<u32> {
        self.integer(&format!("tokenizer.ggml.{role}_token_id"))?.try_into().ok()
    }

    /// The tokens that end an answer. Files often give one only: others are known by their text.
    fn ends(&self) -> Vec<u32> {
        let given = ["eos", "eot", "eom"].iter().filter_map(|name| self.special(name));
        let mut ends: Vec<u32> = given.collect();
        let known =
            ["<end_of_turn>", "<|eot_id|>", "<|eom_id|>", "<|im_end|>", "<|end|>", "<|endoftext|>"];
        let tokens = self.strings("tokenizer.ggml.tokens").unwrap_or_default();
        ends.extend((0..).zip(tokens).filter(|(_, t)| known.contains(&&***t)).map(|(id, _)| id));
        ends.sort();
        ends.dedup();
        ends
    }

    fn template(&self) -> Option<Template> {
        let source = self.string("tokenizer.chat_template").ok()?.to_string();
        let tokens = self.strings("tokenizer.ggml.tokens").ok()?;
        let text = |role| Some(tokens.get(self.special(role)? as usize)?.clone());
        let [bos, eos] = ["bos", "eos"].map(|role| text(role).unwrap_or_default());
        Some(Template { source, bos, eos })
    }
}

/// Reads the head of a file, never past its end nor more in memory than it has.
struct Reader<R> {
    from: R,
    left: u64,
}

impl<R: Read> Reader<R> {
    fn take(&mut self, bytes: u64) -> Result<()> {
        self.left = self.left.checked_sub(bytes).context("The file is cut short")?;
        Ok(())
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N as u64)?;
        let mut bytes = [0; N];
        self.from.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    /// A number of things that take `size` bytes at least.
    fn count(&mut self, size: u64) -> Result<usize> {
        let count = self.u64()?;
        ensure!(count <= self.left / size, "{count} entries do not fit in the file");
        Ok(count as usize)
    }

    fn string(&mut self) -> Result<String> {
        let len = self.count(1)?;
        self.take(len as u64)?;
        let mut bytes = vec![0; len];
        self.from.read_exact(&mut bytes)?;
        String::from_utf8(bytes).context("A text is not in UTF-8")
    }

    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            6 | 12 => Value::Float(self.float(kind)?),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::String(self.string()?),
            9 => {
                let kind = self.u32()?;
                let size = match kind {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    _ => bail!("A list of values of kind {kind}"),
                };
                let count = self.count(size)?;
                let all = 0..count;
                match kind {
                    6 | 12 => Value::Floats(all.map(|_| self.float(kind)).collect::<Result<_>>()?),
                    8 => Value::Strings(all.map(|_| self.string()).collect::<Result<_>>()?),
                    _ => Value::Integers(all.map(|_| self.integer(kind)).collect::<Result<_>>()?),
                }
            }
            _ => Value::Integer(self.integer(kind)?),
        })
    }

    fn float(&mut self, kind: u32) -> Result<f64> {
        Ok(match kind {
            6 => f32::from_le_bytes(self.bytes()?) as f64,
            _ => f64::from_le_bytes(self.bytes()?),
        })
    }

    fn integer(&mut self, kind: u32) -> Result<i64> {
        Ok(match kind {
            0 | 7 => self.bytes::<1>()?[0] as i64,
            1 => self.bytes::<1>()?[0] as i8 as i64,
            2 => u16::from_le_bytes(self.bytes()?) as i64,
            3 => i16::from_le_bytes(self.bytes()?) as i64,
            4 => u32::from_le_bytes(self.bytes()?) as i64,
            5 => i32::from_le_bytes(self.bytes()?) as i64,
            10 => i64::try_from(self.u64()?)?,
            11 => i64::from_le_bytes(self.bytes()?),
            _ => bail!("A value of kind {kind}"),
        })
    }
}

#[cfg(test)]
mod tests;
