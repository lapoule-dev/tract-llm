//! The network that the metadata of a GGUF file describes, with its weights.
//!
//! Those of Llama and of its many descendants: blocks of an attention that rotates queries and keys
//! by their position, and of a gated feed-forward, which may be one of several experts. What the
//! tensors of a file tell is not asked to the family: weights in one or several tensors, norms after
//! the attention or not, experts.

use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use tract_linalg::block_quant::{BlockQuant, BlockQuantFact, BlockQuantStorage};
use tract_linalg::block_quant::{Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0};
use tract_nnef::internal::*;
use tract_nnef::tract_core::ops::array::{self, Gather, Slice, TypedConcat};
use tract_nnef::tract_core::ops::cast::cast;
use tract_nnef::tract_core::ops::einsum::EinSum;
use tract_nnef::tract_core::ops::konst::Const;
use tract_nnef::tract_core::ops::math::{add, cos, mul, sin};
use tract_nnef::tract_core::ops::nn::RmsNorm;
use tract_nnef::tract_core::ops::nn::gelu_approximate::gelu_approximate;
use tract_nnef::tract_core::ops::nn::silu::silu;
use tract_transformers::ops::apply_rope::ApplyRope;
use tract_transformers::ops::dyn_kv_cache::DynKeyValueCache;
use tract_transformers::ops::moe_ffn::{ExpertLayout, GateMode, MoeFfn};
use tract_transformers::ops::sdpa::Sdpa;
use tract_transformers::ops::window_sdpa::WindowSdpa;

use super::{Gguf, Info, Value, small};

/// What differs between the families that this file knows, and is not told by the tensors.
struct Family {
    /// Whether the weights of queries and keys are in the order of Meta, which rotates numbers next
    /// to each other, where others rotate the first half with the second.
    pairs: bool,
    /// The gate of the feed-forward, SiLU otherwise.
    gelu: bool,
    /// What the numbers of tokens, of what each block adds, and of the output are multiplied by.
    embedded: f32,
    added: f32,
    scores: f32,
    /// What the products of queries by keys are multiplied by, rather than one over the square root
    /// of their length.
    attention: Option<f32>,
    /// How far back some layers look, which ones, and how much their positions turn.
    window: Option<Window>,
}

struct Window {
    len: usize,
    /// Whether the layers have it, all of them.
    layers: Vec<bool>,
    turning: Turning,
}

const FAMILIES: [&str; 9] =
    ["llama", "qwen2", "qwen3", "qwen3moe", "gemma", "gemma3", "phi3", "granite", "granitemoe"];

/// How queries and keys tell their positions.
pub(super) struct Turning {
    /// Of each pair of numbers, from a position to the next.
    pub(super) frequencies: Vec<f32>,
    /// What those that turn are multiplied by on the way.
    pub(super) size: f32,
    /// How many numbers of a head turn, the others staying as they are: all of them, often.
    turned: usize,
}

/// Numbers of the network.
struct Shape {
    layers: usize,
    width: usize,
    heads: usize,
    /// Heads of the keys and values, which several heads of queries may share.
    shared: usize,
    head: usize,
    epsilon: f32,
    /// How many experts each token goes through.
    experts: usize,
}

impl<R: Read + Seek> Gguf<R> {
    pub(super) fn network(&mut self) -> Result<TypedModel> {
        let name = self.string("general.architecture")?.to_string();
        ensure!(
            FAMILIES.contains(&name.as_str()),
            "Networks of the family \"{name}\" are not known: {} are",
            FAMILIES.join(", ")
        );
        let number = |key: &str| {
            let value = self.integer(&format!("{name}.{key}"));
            value.map(|n| usize::try_from(n).with_context(|| format!("{key} is {n}"))).transpose()
        };
        let must = |key: &str| number(key)?.with_context(|| format!("No {name}.{key}"));
        let (width, heads) = (must("embedding_length")?, must("attention.head_count")?);
        ensure!(heads > 0 && width > 0, "{heads} heads over {width} numbers");
        let shape = Shape {
            layers: must("block_count")?,
            width,
            heads,
            shared: number("attention.head_count_kv")?.unwrap_or(heads),
            head: number("attention.key_length")?.unwrap_or(width / heads),
            experts: number("expert_used_count")?.unwrap_or(0),
            epsilon: self
                .float(&format!("{name}.attention.layer_norm_rms_epsilon"))
                .with_context(|| format!("No {name}.attention.layer_norm_rms_epsilon"))?
                as f32,
        };
        ensure!(shape.shared > 0 && shape.heads.is_multiple_of(shape.shared));
        ensure!(shape.head > 0 && shape.head.is_multiple_of(2));
        let values = number("attention.value_length")?.unwrap_or(shape.head);
        ensure!(values == shape.head, "Values of {values} numbers for keys of {}", shape.head);
        let turning = self.turning(&name, shape.head)?;
        let family = self.family(&name, &shape)?;

        let mut builder = Builder { model: TypedModel::default(), file: self, shape };
        let model = builder.build(&family, turning)?;
        // What a network leaves out would make its answers wrong, with nothing to tell it.
        let known = ["rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight"];
        let mut tensors = self.tensors.iter().filter(|(name, _)| !known.contains(&name.as_str()));
        if let Some((name, _)) = tensors.find(|(_, info)| !info.read) {
            bail!("The file has {name}, which is not known what for");
        }
        Ok(model)
    }

    fn family(&mut self, name: &str, shape: &Shape) -> Result<Family> {
        let number = |key: &str| self.float(&format!("{name}.{key}")).map(|x| x as f32);
        let plain = Family {
            pairs: false,
            gelu: false,
            embedded: 1.,
            added: 1.,
            scores: 1.,
            attention: None,
            window: None,
        };
        let family = match name {
            "llama" => Family { pairs: true, ..plain },
            "qwen2" | "qwen3" | "qwen3moe" => plain,
            // Its files give a window, that llama.cpp does not follow either.
            "phi3" => return Ok(plain),
            "granite" | "granitemoe" => Family {
                pairs: true,
                embedded: number("embedding_scale").unwrap_or(1.),
                added: number("residual_scale").unwrap_or(1.),
                scores: 1. / number("logit_scale").unwrap_or(1.),
                attention: number("attention.scale"),
                ..plain
            },
            "gemma" | "gemma3" => Family {
                gelu: true,
                embedded: (shape.width as f32).sqrt(),
                // The largest one is made otherwise, and its file does not say so.
                attention: (name == "gemma3" && shape.layers == 62)
                    .then(|| ((shape.width / shape.heads) as f32).sqrt().recip()),
                window: self.window(name, shape)?,
                ..plain
            },
            _ => unreachable!("{name} is among the families"),
        };
        for key in ["final_logit_softcapping", "attn_logit_softcapping"] {
            let cap = number(key).unwrap_or(0.);
            ensure!(cap == 0., "{name}.{key} is not known how to build");
        }
        let window = self.integer(&format!("{name}.attention.sliding_window")).unwrap_or(0);
        ensure!(
            window == 0 || family.window.is_some(),
            "{name}.attention.sliding_window is not known how to build"
        );
        Ok(family)
    }

    fn window(&self, name: &str, shape: &Shape) -> Result<Option<Window>> {
        let Some(len) = self.integer(&format!("{name}.attention.sliding_window")) else {
            return Ok(None);
        };
        let len = usize::try_from(len)?;
        if len == 0 {
            return Ok(None);
        }
        let pattern = format!("{name}.attention.sliding_window_pattern");
        let layers: Vec<bool> = match self.metadata.get(&pattern) {
            Some(Value::Integers(layers)) => layers.iter().map(|layer| *layer != 0).collect(),
            // One layer out of so many sees everything.
            other => {
                let every = match other {
                    None => 6,
                    Some(Value::Integer(every)) if *every > 0 => *every as usize,
                    Some(other) => bail!("{pattern} is {other:?}"),
                };
                (0..shape.layers).map(|layer| layer % every < every - 1).collect()
            }
        };
        ensure!(layers.len() >= shape.layers, "{pattern} is for {} layers", layers.len());
        // Their positions are never stretched.
        let base = self.float(&format!("{name}.rope.freq_base_swa")).unwrap_or(10000.);
        let frequency = |i| base.powf(-2. * i as f64 / shape.head as f64) as f32;
        let frequencies = (0..shape.head / 2).map(frequency).collect();
        let turning = Turning { frequencies, size: 1., turned: shape.head };
        Ok(Some(Window { len, layers, turning }))
    }

    /// How much each pair of numbers turns from a position to the next.
    pub(super) fn turning(&mut self, name: &str, head: usize) -> Result<Turning> {
        let turned = self.integer(&format!("{name}.rope.dimension_count"));
        let turned = turned.map(usize::try_from).transpose()?.unwrap_or(head);
        ensure!(
            turned > 0 && turned <= head && turned.is_multiple_of(2),
            "{turned} of {head} numbers turn"
        );
        let base = self.float(&format!("{name}.rope.freq_base")).unwrap_or(10000.);
        let of = |key: &str| self.float(&format!("{name}.rope.scaling.{key}"));
        let kind = self.string(&format!("{name}.rope.scaling.type")).unwrap_or("linear");
        let factor = if kind == "none" { 1. } else { of("factor").unwrap_or(1.) };
        ensure!(factor > 0. && base > 1., "Positions stretched {factor} times, from {base}");
        let mut size = of("attn_factor").unwrap_or(1.);
        // How much of its own speed each pair keeps, the rest being slowed down by the factor.
        let mut kept: Box<dyn Fn(usize) -> f64> = Box::new(|_| 0.);
        match kind {
            "none" | "linear" => (),
            "yarn" => {
                let context = of("original_context_length");
                let context = context.or_else(|| self.float(&format!("{name}.context_length")));
                let context =
                    context.context("YaRN does not say from which length it stretches")?;
                // The pair that makes this many turns over the length the model was made for.
                let pair = |turns: f64| {
                    let ratio = (context / (turns * std::f64::consts::TAU)).ln() / base.ln();
                    turned as f64 / 2. * ratio
                };
                let first = pair(of("yarn_beta_fast").unwrap_or(32.)).floor().max(0.);
                let last = pair(of("yarn_beta_slow").unwrap_or(1.)).ceil().min(turned as f64 - 1.);
                let span = (last - first).max(0.001);
                kept = Box::new(move |i| 1. - ((i as f64 - first) / span).clamp(0., 1.));
                // Attention is made sharper, by the lengths of queries and keys.
                let sharper = |by: f64| if factor <= 1. { 1. } else { 0.1 * by * factor.ln() + 1. };
                size *= sharper(1.) / sharper(of("yarn_log_multiplier").unwrap_or(0.));
            }
            // Each by a factor of its own, that the file gives, up to the length that the model was
            // first made for. There are others past it, which would change what was read before.
            "longrope" => (),
            other => bail!("Positions are stretched in a way that is not known: {other}"),
        }
        let frequency = |i: usize| {
            let own = base.powf(-2. * i as f64 / turned as f64);
            (own * kept(i) + own / factor * (1. - kept(i))) as f32
        };
        let mut frequencies: Vec<f32> = (0..turned / 2).map(frequency).collect();
        // Llama 3.1 and later: each by a factor of its own.
        let factors = ["rope_freqs.weight", "rope_factors_short.weight"];
        if let Some(name) = factors.into_iter().find(|name| self.tensors.contains_key(*name)) {
            let factors = self.floats(name, &[turned / 2])?;
            for (frequency, factor) in frequencies.iter_mut().zip(factors) {
                *frequency /= factor;
            }
        }
        Ok(Turning { frequencies, size: size as f32, turned })
    }

    fn info(&mut self, name: &str) -> Result<Info> {
        let info = self.tensors.get_mut(name);
        let info = info.with_context(|| format!("The file has no {name}"))?;
        info.read = true;
        Ok(info.clone())
    }

    /// Reads the bytes of a tensor into `to`, which is as long as they should be.
    fn bytes(&mut self, info: &Info, to: &mut [u8]) -> Result<()> {
        let part = &mut self.parts[info.part];
        let start = part.data.checked_add(info.offset).context("Wrong offset")?;
        part.from.seek(SeekFrom::Start(start))?;
        part.from.read_exact(to).context("The file is cut short")
    }

    /// A tensor of floats, whatever their precision.
    fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let info = self.info(name)?;
        ensure!(info.shape == shape, "{name} is {:?} rather than {shape:?}", info.shape);
        let len = volume(shape)?;
        let size = match info.kind {
            0 => 4,
            1 | 30 => 2,
            kind => bail!("{name} is of kind {kind} rather than floats"),
        };
        let bytes = len.checked_mul(size).context("Too large")?;
        ensure!(bytes as u64 <= self.parts[info.part].end, "The file is cut short");
        let mut buffer = vec![0; bytes];
        self.bytes(&info, &mut buffer)?;
        let halves = buffer.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b));
        Ok(match info.kind {
            0 => buffer.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            1 => halves.map(|bits| f16::from_bits(bits).to_f32()).collect(),
            _ => halves.map(|bits| f32::from_bits((bits as u32) << 16)).collect(),
        })
    }

    /// Weights as they are written, some of the `rows` of a tensor, of `k` numbers, `order` telling
    /// which comes at each place. The experts are one after the other: `[experts, m, k]`.
    fn weights(&mut self, name: &str, part: &Part) -> Result<Const> {
        let info = self.info(name)?;
        let Part { of, rows, k, experts, order } = part;
        let (of, k, m) = (*of, *k, rows.len());
        let stored: TVec<usize> = experts.iter().copied().chain([of, k]).collect();
        ensure!(info.shape == *stored, "{name} is {:?} rather than {stored:?}", info.shape);
        ensure!(experts.is_none() || rows.len() == of && order.is_none(), "Part of an expert");
        let (count, of) = (experts.unwrap_or(1), volume(&[experts.unwrap_or(1), of])?);
        let shape: TVec<usize> = experts.iter().copied().chain([m, k]).collect();
        let rows = if experts.is_some() { 0..of } else { rows.clone() };
        let format: Box<dyn BlockQuant> = match info.kind {
            0 | 1 | 30 => {
                let mut values = self.floats(name, &stored)?;
                values = values[rows.start * k..rows.end * k].to_vec();
                if let Some(order) = order {
                    values = ordered(&values, order);
                }
                return Const::new(Tensor::from_shape(&shape, &values)?.into_arc_tensor());
            }
            2 => Box::new(Q4_0),
            3 => Box::new(Q4_1),
            8 => Box::new(Q8_0),
            12 => Box::new(Q4_K),
            13 => Box::new(Q5_K),
            14 => Box::new(Q6_K),
            kind if small::block(kind).is_some() => {
                let values = self.small(&info, name, rows.clone(), k)?;
                let values = order.as_ref().map(|order| ordered(&values, order)).unwrap_or(values);
                return in_blocks(Box::new(Q8_0), count * m, k, &shape, &Q8_0.quant_f32(&values)?);
            }
            kind => bail!("{name} is of kind {kind}, which is not known how to read"),
        };
        let bytes = block_bytes(&*format, of, k)?;
        ensure!(bytes as u64 <= self.parts[info.part].end, "The file is cut short");
        let row = bytes / of.max(1);
        let mut blob = vec![0; rows.len() * row];
        let info = Info { offset: info.offset.saturating_add((rows.start * row) as u64), ..info };
        self.bytes(&info, &mut blob)?;
        if let Some(order) = order {
            blob = ordered(&blob, order);
        }
        in_blocks(format, count * m, k, &shape, &blob)
    }
}

impl<R: Read + Seek> Gguf<R> {
    /// Rows of weights in a format that is read as numbers.
    fn small(&mut self, info: &Info, name: &str, rows: Range<usize>, k: usize) -> Result<Vec<f32>> {
        let (len, bytes) = small::block(info.kind).context("Not such a format")?;
        ensure!(k.is_multiple_of(len), "{name} has rows of {k}, in blocks of {len}");
        let row = k / len * bytes;
        let size = rows.len().checked_mul(row).context("Too large")?;
        ensure!(size as u64 <= self.parts[info.part].end, "The file is cut short");
        let mut blocks = vec![0; size];
        let offset = info.offset.saturating_add((rows.start * row) as u64);
        self.bytes(&Info { offset, ..info.clone() }, &mut blocks)?;
        let mut values = vec![0.; volume(&[rows.len(), k])?];
        for (from, to) in blocks.chunks_exact(bytes).zip(values.chunks_exact_mut(len)) {
            small::read(info.kind, from, to);
        }
        Ok(values)
    }
}

/// What to read of a tensor of weights.
struct Part {
    /// How many rows it has, and which ones are wanted.
    of: usize,
    rows: Range<usize>,
    k: usize,
    experts: Option<usize>,
    order: Option<Vec<usize>>,
}

impl Part {
    fn whole(m: usize, k: usize) -> Part {
        Part { of: m, rows: 0..m, k, experts: None, order: None }
    }
}

fn volume(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).context("Too large")
}

fn block_bytes(format: &dyn BlockQuant, m: usize, k: usize) -> Result<usize> {
    ensure!(k.is_multiple_of(format.block_len()), "Rows of {k} do not fit blocks of {format}");
    volume(&[m, k / format.block_len(), format.block_bytes()])
}

/// `m` rows of `k` in all, whatever axes `shape` gives them.
fn in_blocks(
    format: Box<dyn BlockQuant>,
    m: usize,
    k: usize,
    shape: &[usize],
    bytes: &[u8],
) -> Result<Const> {
    let fact = BlockQuantFact::new(format.clone(), shape.into());
    let blob = Blob::from_bytes_alignment(bytes, 128)?;
    let storage = BlockQuantStorage::new(format, m, k, Arc::new(blob))?;
    let tensor = storage.into_tensor_with_shape(f32::datum_type(), shape);
    Const::new_with_exotic_fact(tensor.into_arc_tensor(), Box::new(fact))
}

/// Where the numbers of a head come from, for those that turn together to be half a head apart, the
/// first `turned / 2` of each half. They are next to each other in a file if `pairs`, and half of
/// those that turn apart otherwise, followed by those that do not. `None` if they are in place.
fn places(head: usize, turned: usize, pairs: bool) -> Option<Vec<usize>> {
    let (half, turning) = (head / 2, turned / 2);
    let mut still = turned..head;
    let mut places = vec![0; head];
    for i in 0..half {
        (places[i], places[i + half]) = match i < turning {
            true if pairs => (2 * i, 2 * i + 1),
            true => (i, i + turning),
            false => (still.next()?, still.next()?),
        };
    }
    places.iter().enumerate().any(|(to, from)| to != *from).then_some(places)
}

/// Rows in the order given, for each run of as many of them.
fn ordered<T: Copy>(rows: &[T], order: &[usize]) -> Vec<T> {
    let row = rows.len() / order.len();
    order.iter().flat_map(|from| rows[from * row..][..row].iter().copied()).collect()
}

struct Builder<'a, R> {
    model: TypedModel,
    file: &'a mut Gguf<R>,
    shape: Shape,
}

impl<R: Read + Seek> Builder<'_, R> {
    fn wire(
        &mut self,
        name: impl Into<String>,
        op: impl Into<Box<dyn TypedOp>>,
        inputs: &[OutletId],
    ) -> Result<OutletId> {
        Ok(self.model.wire_node(name.into(), op, inputs)?[0])
    }

    fn build(&mut self, family: &Family, turning: Turning) -> Result<TypedModel> {
        let [new, past] = ["S", "P"].map(|name| self.model.symbols.sym(name));
        for known in ["S >= 1", "P >= 0"] {
            self.model.symbols.add_assertion(known)?;
        }
        let (new, past) = (new.to_dim(), past.to_dim());
        let fact = i64::datum_type().fact([1.to_dim(), new.clone()]);
        let tokens = self.model.add_source("tokens", fact)?;

        let vocabulary = self.file.info("token_embd.weight")?.shape[0];
        let width = self.shape.width;
        let table = self.file.weights("token_embd.weight", &Part::whole(vocabulary, width))?;
        let table = self.wire("token_embd", table, &[])?;
        let gather = Gather { axis: 0, output_type: Some(f32::datum_type()) };
        let mut hidden = self.wire("embedded", gather, &[table, tokens])?;

        hidden = self.scaled("embedded.scaled", hidden, family.embedded)?;

        let order = places(self.shape.head, turning.turned, family.pairs);
        let turns = self.turns("", &turning, &new, &past)?;
        let window = family.window.as_ref();
        let near = window.map(|window| self.turns("near.", &window.turning, &new, &past));
        let near = near.transpose()?;
        for layer in 0..self.shape.layers {
            let window = window.filter(|window| window.layers[layer]).map(|window| window.len);
            let turns = near.filter(|_| window.is_some()).unwrap_or(turns);
            let name = format!("blk.{layer}");
            let normed = self.norm(&format!("{name}.attn_norm"), hidden, 2)?;
            let sight = Sight { order: order.as_deref(), scale: family.attention, window };
            let read = self.attention(&name, &sight, normed, turns, [&new, &past])?;
            let read = self.norm_if_any(&format!("{name}.post_attention_norm"), read)?;
            let read = self.scaled(&format!("{name}.attn_scaled"), read, family.added)?;
            hidden = self.wire(format!("{name}.attn_out"), add(), &[hidden, read])?;
            let normed = self.norm(&format!("{name}.ffn_norm"), hidden, 2)?;
            let changed = match self.has(&format!("{name}.ffn_gate_inp.weight")) {
                true => self.experts(&name, family, normed)?,
                false => self.feed_forward(&name, "", family, normed)?,
            };
            let changed = self.norm_if_any(&format!("{name}.post_ffw_norm"), changed)?;
            let changed = self.scaled(&format!("{name}.ffn_scaled"), changed, family.added)?;
            hidden = self.wire(format!("{name}.ffn_out"), add(), &[hidden, changed])?;
        }
        let normed = self.norm("output_norm", hidden, 2)?;
        // Only the scores that follow the last token are wanted, as in models made for tract.
        let last = Slice::new(1, new.clone() - 1, new);
        let last = self.wire("last", last, &[normed])?;
        // Models may use the table of the tokens the other way around.
        let output = match self.has("output.weight") {
            true => self.linear("output", last, vocabulary, width)?,
            false => self.wire("output", by_weights()?, &[table, last])?,
        };
        let output = self.scaled("output.scaled", output, family.scores)?;
        self.model.select_output_outlets(&[output])?;
        Ok(std::mem::take(&mut self.model))
    }

    fn has(&self, name: &str) -> bool {
        self.file.tensors.contains_key(name)
    }

    fn scaled(&mut self, name: &str, input: OutletId, by: f32) -> Result<OutletId> {
        if by == 1. {
            return Ok(input);
        }
        let by = self.model.add_const(format!("{name}.by"), tensor3(&[[[by]]]))?;
        self.wire(name, mul(), &[input, by])
    }

    /// The cosines and sines of the positions, `[1, 1, S, head]`.
    fn turns(
        &mut self,
        prefix: &str,
        turning: &Turning,
        new: &TDim,
        past: &TDim,
    ) -> Result<[OutletId; 2]> {
        let Turning { frequencies, size, turned } = turning;
        let half = self.shape.head / 2;
        // Those that do not turn have an angle of 0 all along.
        let mut frequencies = frequencies.clone();
        frequencies.resize(half, 0.);
        let sizes = (0..2 * half).map(|i| if i % half < turned / 2 { *size } else { 1. });
        let sizes = Tensor::from_shape(&[1, 1, 1, 2 * half], &sizes.collect::<Vec<_>>())?;
        let named = |name: &str| format!("{prefix}{name}");
        let from = self.model.add_const(named("positions.start"), tensor0(past.clone()))?;
        let to = self.model.add_const(named("positions.end"), tensor0(new.clone() + past))?;
        let step = self.model.add_const(named("positions.step"), tensor0(1.to_dim()))?;
        let range = array::Range::new(new.clone());
        let positions = self.wire(named("positions.range"), range, &[from, to, step])?;
        let positions = self.wire(named("positions.f32"), cast(f32::datum_type()), &[positions])?;
        let frequencies = self.model.add_const(named("frequencies"), tensor1(&frequencies))?;
        let angles = EinSum::new("f,s->absf".parse()?, f32::datum_type());
        let angles = self.wire(named("angles"), angles, &[frequencies, positions])?;
        let angles = self.wire(named("angles.twice"), TypedConcat::new(3), &[angles, angles])?;
        let cos = self.wire(named("cos"), cos(), &[angles])?;
        let sin = self.wire(named("sin"), sin(), &[angles])?;
        if *size == 1. {
            return Ok([cos, sin]);
        }
        let sizes = self.model.add_const(named("turns.sizes"), sizes)?;
        Ok([
            self.wire(named("cos.sized"), mul(), &[cos, sizes])?,
            self.wire(named("sin.sized"), mul(), &[sin, sizes])?,
        ])
    }

    /// The product by weights, `m` numbers from `k`, and what is added to it if the file has it.
    fn linear(&mut self, name: &str, input: OutletId, m: usize, k: usize) -> Result<OutletId> {
        self.linear_from(name, name, input, &Part::whole(m, k))
    }

    /// The same, by a part of the weights that the file has under the name `from`.
    fn linear_from(
        &mut self,
        name: &str,
        from: &str,
        input: OutletId,
        part: &Part,
    ) -> Result<OutletId> {
        let weights = self.file.weights(&format!("{from}.weight"), part)?;
        let weights = self.wire(format!("{name}.weight"), weights, &[])?;
        let mut output = self.wire(name, by_weights()?, &[weights, input])?;
        let bias = format!("{from}.bias");
        if self.has(&bias) {
            let mut values = self.file.floats(&bias, &[part.of])?[part.rows.clone()].to_vec();
            if let Some(order) = &part.order {
                values = ordered(&values, order);
            }
            let values = Tensor::from_shape(&[1, 1, values.len()], &values)?;
            let values = self.model.add_const(format!("{name}.bias"), values)?;
            output = self.wire(format!("{name}.biased"), add(), &[output, values])?;
        }
        Ok(output)
    }

    fn norm_if_any(&mut self, name: &str, input: OutletId) -> Result<OutletId> {
        if self.has(&format!("{name}.weight")) { self.norm(name, input, 2) } else { Ok(input) }
    }

    /// Scales the numbers along the last axis, of `axis`, to a mean square of 1, then by weights.
    fn norm(&mut self, name: &str, input: OutletId, axis: usize) -> Result<OutletId> {
        let width = self.model.outlet_fact(input)?.shape[axis].to_usize()?;
        let weights = self.file.floats(&format!("{name}.weight"), &[width])?;
        let mut shape = vec![1; axis];
        shape.push(width);
        let weights = Tensor::from_shape(&shape, &weights)?;
        let weights = self.model.add_const(format!("{name}.weight"), weights)?;
        let norm = RmsNorm { axis, eps: tensor0(self.shape.epsilon).into_arc_tensor() };
        let normed = self.wire(format!("{name}.rms"), norm, &[input])?;
        self.wire(name, mul(), &[normed, weights])
    }

    fn attention(
        &mut self,
        name: &str,
        sight: &Sight,
        input: OutletId,
        [cos, sin]: [OutletId; 2],
        [new, past]: [&TDim; 2],
    ) -> Result<OutletId> {
        let Shape { width, heads, shared, head, .. } = self.shape;
        let mut inputs = tvec!();
        // Some have the three in one tensor, one after the other.
        let whole = format!("{name}.attn_qkv");
        let together = self.has(&format!("{whole}.weight"));
        let mut start = 0;
        for (what, heads) in [("q", heads), ("k", shared), ("v", shared)] {
            let name = format!("{name}.attn_{what}");
            let mut part = Part::whole(heads * head, width);
            if let Some(order) = sight.order.filter(|_| what != "v") {
                let order = (0..heads).flat_map(|n| order.iter().map(move |ix| n * head + ix));
                part.order = Some(order.collect());
            }
            if together {
                part.of = (self.shape.heads + 2 * shared) * head;
                part.rows = start..start + heads * head;
                start = part.rows.end;
            }
            let from = if together { &whole } else { &name };
            let mut wire = self.linear_from(&name, from, input, &part)?;
            let split = AxisOp::Reshape(
                2,
                tvec!((heads * head).to_dim()),
                tvec!(heads.to_dim(), head.to_dim()),
            );
            wire = self.wire(format!("{name}.heads"), split, &[wire])?;
            if self.has(&format!("{name}_norm.weight")) {
                ensure!(sight.order.is_none(), "{name}_norm with numbers in another order");
                wire = self.norm(&format!("{name}_norm"), wire, 3)?;
            }
            wire = self.wire(format!("{name}.by_head"), AxisOp::Move(1, 2), &[wire])?;
            if what != "v" {
                wire = self.wire(format!("{name}.turned"), ApplyRope, &[wire, cos, sin])?;
            }
            if what != "q" {
                let fact = |len: &TDim| {
                    f32::datum_type().fact([
                        1.to_dim(),
                        shared.to_dim(),
                        len.clone(),
                        head.to_dim(),
                    ])
                };
                let cache = DynKeyValueCache {
                    name: format!("{name}.cache"),
                    axis: 2,
                    past_sequence_fact: fact(past),
                    input_sequence_fact: fact(new),
                };
                wire = self.wire(format!("{name}.cache"), cache, &[wire])?;
            }
            inputs.push(wire);
        }
        let attention: Box<dyn TypedOp> = match sight.window {
            Some(window) => Box::new(WindowSdpa { window, scale: sight.scale }),
            None => Box::new(Sdpa {
                scale: sight.scale.map(tensor0),
                out_dt: f32::datum_type(),
                compute_dt: Some(f32::datum_type()),
                is_causal: true,
            }),
        };
        let read = self.wire(format!("{name}.attention"), attention, &inputs)?;
        let read = self.wire(format!("{name}.by_token"), AxisOp::Move(2, 1), &[read])?;
        let join = AxisOp::Reshape(
            2,
            tvec!(heads.to_dim(), head.to_dim()),
            tvec!((heads * head).to_dim()),
        );
        let read = self.wire(format!("{name}.joined"), join, &[read])?;
        self.linear(&format!("{name}.attn_output"), read, width, heads * head)
    }

    /// `kind` ends the names of the tensors.
    fn feed_forward(
        &mut self,
        name: &str,
        kind: &str,
        family: &Family,
        input: OutletId,
    ) -> Result<OutletId> {
        let width = self.shape.width;
        let [gate, up, down] =
            ["gate", "up", "down"].map(|what| format!("{name}.ffn_{what}{kind}"));
        let rows = self.file.info(&format!("{up}.weight"))?.shape[0];
        // Some have both in one tensor, the gate first.
        let together = !self.has(&format!("{gate}.weight"));
        ensure!(!together || rows.is_multiple_of(2), "A gate and more of {rows} rows");
        let inner = if together { rows / 2 } else { rows };
        let part = |rows: Range<usize>, of: usize| Part { rows, ..Part::whole(of, width) };
        let (gated, raised) = match together {
            true => (
                self.linear_from(&gate, &up, input, &part(0..inner, rows))?,
                self.linear_from(&up, &up, input, &part(inner..rows, rows))?,
            ),
            false => {
                (self.linear(&gate, input, inner, width)?, self.linear(&up, input, inner, width)?)
            }
        };
        let act: Box<dyn TypedOp> =
            if family.gelu { Box::new(gelu_approximate(false)) } else { Box::new(silu()) };
        let gated = self.wire(format!("{name}.ffn_act{kind}"), act, &[gated])?;
        let gated = self.wire(format!("{name}.ffn_gated{kind}"), mul(), &[gated, raised])?;
        self.linear(&down, gated, width, inner)
    }

    /// Feed-forwards of which each token goes through those that suit it best, and one more for
    /// all tokens in some models.
    fn experts(&mut self, name: &str, family: &Family, input: OutletId) -> Result<OutletId> {
        let Shape { width, experts: k, .. } = self.shape;
        ensure!(!family.gelu, "Experts with another gate than SiLU");
        let gates = self.file.info(&format!("{name}.ffn_gate_exps.weight"))?.shape;
        let [count, inner, _] = gates[..] else { bail!("The gates of experts are {gates:?}") };
        ensure!(k > 0 && k <= count, "{k} experts out of {count} for each token");
        let part = |m, k| Part { experts: Some(count), ..Part::whole(m, k) };
        let mut inputs = tvec!(input);
        for (what, part) in [
            ("gate_inp", Part::whole(count, width)),
            ("gate_exps", part(inner, width)),
            ("down_exps", part(width, inner)),
            ("up_exps", part(inner, width)),
        ] {
            let name = format!("{name}.ffn_{what}.weight");
            let weights = self.file.weights(&name, &part)?;
            inputs.push(self.wire(name, weights, &[])?);
        }
        let experts = MoeFfn {
            k,
            activation: "silu".into(),
            gate: GateMode::SoftmaxTopk,
            has_w3: true,
            has_wg_bias: false,
            has_w1_bias: false,
            has_w3_bias: false,
            has_w2_bias: false,
            act_alpha_bits: None,
            act_limit_bits: None,
            expert_layout: ExpertLayout::Linear,
            compute_dt: None,
            out_dt: None,
        };
        let output = self.wire(format!("{name}.ffn_experts"), experts, &inputs)?;
        if !self.has(&format!("{name}.ffn_up_shexp.weight")) {
            return Ok(output);
        }
        let shared = self.feed_forward(name, "_shexp", family, input)?;
        self.wire(format!("{name}.ffn_all"), add(), &[output, shared])
    }
}

/// How an attention reads.
struct Sight<'a> {
    /// See [`places`].
    order: Option<&'a [usize]>,
    scale: Option<f32>,
    window: Option<usize>,
}

/// Weights, a row for each output, by the numbers of each token.
fn by_weights() -> Result<EinSum> {
    Ok(EinSum::new("mk,ank->anm".parse()?, f32::datum_type()))
}
