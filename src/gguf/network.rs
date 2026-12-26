//! The network that the metadata of a GGUF file describes, with its weights.
//!
//! Those of Llama and of its many descendants: blocks of an attention that rotates queries and keys
//! by their position, and of a gated feed-forward.

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use tract_linalg::block_quant::{BlockQuant, BlockQuantFact, BlockQuantStorage};
use tract_linalg::block_quant::{Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0};
use tract_nnef::internal::*;
use tract_nnef::tract_core::ops::array::{Gather, Range, Slice, TypedConcat};
use tract_nnef::tract_core::ops::cast::cast;
use tract_nnef::tract_core::ops::einsum::EinSum;
use tract_nnef::tract_core::ops::konst::Const;
use tract_nnef::tract_core::ops::math::{add, cos, mul, sin};
use tract_nnef::tract_core::ops::nn::RmsNorm;
use tract_nnef::tract_core::ops::nn::silu::silu;
use tract_transformers::ops::apply_rope::ApplyRope;
use tract_transformers::ops::dyn_kv_cache::DynKeyValueCache;
use tract_transformers::ops::sdpa::Sdpa;

use super::{Gguf, Info};

/// What differs between the families that this file knows.
struct Family {
    /// Whether the weights of queries and keys are in the order of Meta, which rotates numbers next
    /// to each other, where tract rotates the first half with the second.
    pairs: bool,
}

/// How queries and keys tell their positions.
pub(super) struct Turning {
    /// Of each pair of numbers, from a position to the next.
    pub(super) frequencies: Vec<f32>,
    /// What they are multiplied by on the way.
    pub(super) size: f32,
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
}

impl<R: Read + Seek> Gguf<R> {
    pub(super) fn network(&mut self) -> Result<TypedModel> {
        let name = self.string("general.architecture")?.to_string();
        let family = match name.as_str() {
            "llama" => Family { pairs: true },
            "qwen2" | "qwen3" => Family { pairs: false },
            _ => bail!("Networks of the family \"{name}\" are not known: llama, qwen2, qwen3 are"),
        };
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
            epsilon: self
                .float(&format!("{name}.attention.layer_norm_rms_epsilon"))
                .with_context(|| format!("No {name}.attention.layer_norm_rms_epsilon"))?
                as f32,
        };
        ensure!(shape.shared > 0 && shape.heads.is_multiple_of(shape.shared));
        ensure!(shape.head > 0 && shape.head.is_multiple_of(2));
        let values = number("attention.value_length")?.unwrap_or(shape.head);
        ensure!(values == shape.head, "Values of {values} numbers for keys of {}", shape.head);
        for key in ["expert_count", "attention.sliding_window"] {
            ensure!(number(key)?.unwrap_or(0) == 0, "{name}.{key} is not known how to build");
        }
        let turning = self.turning(&name, shape.head)?;

        let mut builder = Builder { model: TypedModel::default(), file: self, shape };
        builder.build(&family, turning)
    }

    /// How much each pair of numbers turns from a position to the next.
    pub(super) fn turning(&mut self, name: &str, head: usize) -> Result<Turning> {
        let turned = self.integer(&format!("{name}.rope.dimension_count"));
        ensure!(turned.is_none_or(|n| n == head as i64), "Only {turned:?} of {head} numbers turn");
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
                    head as f64 * (context / (turns * std::f64::consts::TAU)).ln()
                        / (2. * base.ln())
                };
                let first = pair(of("yarn_beta_fast").unwrap_or(32.)).floor().max(0.);
                let last = pair(of("yarn_beta_slow").unwrap_or(1.)).ceil().min(head as f64 - 1.);
                let span = (last - first).max(0.001);
                kept = Box::new(move |i| 1. - ((i as f64 - first) / span).clamp(0., 1.));
                // Attention is made sharper, by the lengths of queries and keys.
                let sharper = |by: f64| if factor <= 1. { 1. } else { 0.1 * by * factor.ln() + 1. };
                size *= sharper(1.) / sharper(of("yarn_log_multiplier").unwrap_or(0.));
            }
            other => bail!("Positions are stretched in a way that is not known: {other}"),
        }
        let frequency = |i: usize| {
            let own = base.powf(-2. * i as f64 / head as f64);
            (own * kept(i) + own / factor * (1. - kept(i))) as f32
        };
        let mut frequencies: Vec<f32> = (0..head / 2).map(frequency).collect();
        // Llama 3.1 and later: each by a factor of its own.
        if self.tensors.contains_key("rope_freqs.weight") {
            let factors = self.floats("rope_freqs.weight", &[head / 2])?;
            for (frequency, factor) in frequencies.iter_mut().zip(factors) {
                *frequency /= factor;
            }
        }
        Ok(Turning { frequencies, size: size as f32 })
    }

    fn info(&self, name: &str) -> Result<Info> {
        self.tensors.get(name).cloned().with_context(|| format!("The file has no {name}"))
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

    /// Weights, `m` rows of `k`, as they are written. `pairs` gives for how many heads their rows
    /// are in the order of Meta.
    fn weights(&mut self, name: &str, m: usize, k: usize, pairs: Option<usize>) -> Result<Const> {
        let info = self.info(name)?;
        ensure!(info.shape == [m, k], "{name} is {:?} rather than {:?}", info.shape, [m, k]);
        let format: Box<dyn BlockQuant> = match info.kind {
            0 | 1 | 30 => {
                let mut values = self.floats(name, &[m, k])?;
                if let Some(heads) = pairs {
                    values = apart(&values, m, heads);
                }
                return Const::new(Tensor::from_shape(&[m, k], &values)?.into_arc_tensor());
            }
            2 => Box::new(Q4_0),
            3 => Box::new(Q4_1),
            8 => Box::new(Q8_0),
            12 => Box::new(Q4_K),
            13 => Box::new(Q5_K),
            14 => Box::new(Q6_K),
            kind => bail!(
                "{name} is of kind {kind}: F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K and Q6_K \
                 are known"
            ),
        };
        let bytes = block_bytes(&*format, m, k)?;
        ensure!(bytes as u64 <= self.parts[info.part].end, "The file is cut short");
        let mut blob = vec![0; bytes];
        self.bytes(&info, &mut blob)?;
        if let Some(heads) = pairs {
            blob = apart(&blob, m, heads);
        }
        in_blocks(format, m, k, &blob)
    }
}

fn volume(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).context("Too large")
}

fn block_bytes(format: &dyn BlockQuant, m: usize, k: usize) -> Result<usize> {
    ensure!(k.is_multiple_of(format.block_len()), "Rows of {k} do not fit blocks of {format}");
    volume(&[m, k / format.block_len(), format.block_bytes()])
}

fn in_blocks(format: Box<dyn BlockQuant>, m: usize, k: usize, bytes: &[u8]) -> Result<Const> {
    let fact = BlockQuantFact::new(format.clone(), tvec!(m, k));
    let blob = Blob::from_bytes_alignment(bytes, 128)?;
    let storage = BlockQuantStorage::new(format, m, k, Arc::new(blob))?;
    let tensor = storage.into_tensor_with_shape(f32::datum_type(), &[m, k]);
    Const::new_with_exotic_fact(tensor.into_arc_tensor(), Box::new(fact))
}

/// Puts the `m` rows of the weights of `heads` heads back in the order where the numbers that turn
/// together are half a head apart, from the one where they are next to each other.
fn apart<T: Copy>(rows: &[T], m: usize, heads: usize) -> Vec<T> {
    let (row, head) = (rows.len() / m, m / heads);
    let order = (0..m).map(|ix| {
        let (in_head, half) = (ix % head, head / 2);
        ix - in_head + in_head % half * 2 + in_head / half
    });
    order.flat_map(|from| rows[from * row..][..row].iter().copied()).collect()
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
        let table = self.file.weights("token_embd.weight", vocabulary, width, None)?;
        let table = self.wire("token_embd", table, &[])?;
        let gather = Gather { axis: 0, output_type: Some(f32::datum_type()) };
        let mut hidden = self.wire("embedded", gather, &[table, tokens])?;

        let turns = self.turns(&turning, &new, &past)?;
        for layer in 0..self.shape.layers {
            let name = format!("blk.{layer}");
            let normed = self.norm(&format!("{name}.attn_norm"), hidden, 2)?;
            let read = self.attention(&name, family, normed, turns, [&new, &past])?;
            hidden = self.wire(format!("{name}.attn_out"), add(), &[hidden, read])?;
            let normed = self.norm(&format!("{name}.ffn_norm"), hidden, 2)?;
            let changed = self.feed_forward(&name, normed)?;
            hidden = self.wire(format!("{name}.ffn_out"), add(), &[hidden, changed])?;
        }
        let normed = self.norm("output_norm", hidden, 2)?;
        // Only the scores that follow the last token are wanted, as in models made for tract.
        let last = Slice::new(1, new.clone() - 1, new);
        let last = self.wire("last", last, &[normed])?;
        // Models may use the table of the tokens the other way around.
        let output = match self.file.tensors.contains_key("output.weight") {
            true => self.linear("output", last, vocabulary, width, None)?,
            false => self.wire("output", by_weights()?, &[table, last])?,
        };
        self.model.select_output_outlets(&[output])?;
        Ok(std::mem::take(&mut self.model))
    }

    /// The cosines and sines of the positions, `[1, 1, S, head]`.
    fn turns(&mut self, turning: &Turning, new: &TDim, past: &TDim) -> Result<[OutletId; 2]> {
        let from = self.model.add_const("positions.start", tensor0(past.clone()))?;
        let to = self.model.add_const("positions.end", tensor0(new.clone() + past))?;
        let step = self.model.add_const("positions.step", tensor0(1.to_dim()))?;
        let positions = self.wire("positions.range", Range::new(new.clone()), &[from, to, step])?;
        let positions = self.wire("positions.f32", cast(f32::datum_type()), &[positions])?;
        let frequencies = self.model.add_const("frequencies", tensor1(&turning.frequencies))?;
        let angles = EinSum::new("f,s->absf".parse()?, f32::datum_type());
        let angles = self.wire("angles", angles, &[frequencies, positions])?;
        let angles = self.wire("angles.twice", TypedConcat::new(3), &[angles, angles])?;
        let turns = [self.wire("cos", cos(), &[angles])?, self.wire("sin", sin(), &[angles])?];
        if turning.size == 1. {
            return Ok(turns);
        }
        let size = self.model.add_const("turns.size", tensor4(&[[[[turning.size]]]]))?;
        let [cos, sin] = turns;
        Ok([
            self.wire("cos.sized", mul(), &[cos, size])?,
            self.wire("sin.sized", mul(), &[sin, size])?,
        ])
    }

    /// The product by weights, `m` numbers from `k`, and what is added to it if the file has it.
    fn linear(
        &mut self,
        name: &str,
        input: OutletId,
        m: usize,
        k: usize,
        pairs: Option<usize>,
    ) -> Result<OutletId> {
        let weights = self.file.weights(&format!("{name}.weight"), m, k, pairs)?;
        let weights = self.wire(format!("{name}.weight"), weights, &[])?;
        let mut output = self.wire(name, by_weights()?, &[weights, input])?;
        let bias = format!("{name}.bias");
        if self.file.tensors.contains_key(&bias) {
            let mut values = self.file.floats(&bias, &[m])?;
            if let Some(heads) = pairs {
                values = apart(&values, m, heads);
            }
            let values = Tensor::from_shape(&[1, 1, m], &values)?;
            let values = self.model.add_const(bias, values)?;
            output = self.wire(format!("{name}.biased"), add(), &[output, values])?;
        }
        Ok(output)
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
        family: &Family,
        input: OutletId,
        [cos, sin]: [OutletId; 2],
        [new, past]: [&TDim; 2],
    ) -> Result<OutletId> {
        let Shape { width, heads, shared, head, .. } = self.shape;
        let mut inputs = tvec!();
        for (what, heads) in [("q", heads), ("k", shared), ("v", shared)] {
            let name = format!("{name}.attn_{what}");
            let pairs = (family.pairs && what != "v").then_some(heads);
            let mut wire = self.linear(&name, input, heads * head, width, pairs)?;
            let split = AxisOp::Reshape(
                2,
                tvec!((heads * head).to_dim()),
                tvec!(heads.to_dim(), head.to_dim()),
            );
            wire = self.wire(format!("{name}.heads"), split, &[wire])?;
            if self.file.tensors.contains_key(&format!("{name}_norm.weight")) {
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
        let attention = Sdpa {
            scale: None,
            out_dt: f32::datum_type(),
            compute_dt: Some(f32::datum_type()),
            is_causal: true,
        };
        let read = self.wire(format!("{name}.attention"), attention, &inputs)?;
        let read = self.wire(format!("{name}.by_token"), AxisOp::Move(2, 1), &[read])?;
        let join = AxisOp::Reshape(
            2,
            tvec!(heads.to_dim(), head.to_dim()),
            tvec!((heads * head).to_dim()),
        );
        let read = self.wire(format!("{name}.joined"), join, &[read])?;
        self.linear(&format!("{name}.attn_output"), read, width, heads * head, None)
    }

    fn feed_forward(&mut self, name: &str, input: OutletId) -> Result<OutletId> {
        let width = self.shape.width;
        let inner = self.file.info(&format!("{name}.ffn_gate.weight"))?.shape[0];
        let gate = self.linear(&format!("{name}.ffn_gate"), input, inner, width, None)?;
        let gate = self.wire(format!("{name}.ffn_act"), silu(), &[gate])?;
        let up = self.linear(&format!("{name}.ffn_up"), input, inner, width, None)?;
        let gated = self.wire(format!("{name}.ffn_gated"), mul(), &[gate, up])?;
        self.linear(&format!("{name}.ffn_down"), gated, width, inner, None)
    }
}

/// Weights, a row for each output, by the numbers of each token.
fn by_weights() -> Result<EinSum> {
    Ok(EinSum::new("mk,ank->anm".parse()?, f32::datum_type()))
}
