//! A model ready to run, with its tokenizer.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use tokenizers::Tokenizer;
use tract_linalg::multithread::Executor;
use tract_nnef::internal::DimLike;
use tract_nnef::prelude::*;
use tract_nnef::tract_core::internal::TypedFact;
use tract_nnef::tract_core::knobs::KnobScope;
use tract_nnef::tract_core::ops::konst::Const;
use tract_nnef::tract_core::transform::get_transform;
use tract_transformers::WithTractTransformers;
use tract_transformers::ops::inplace_kv_cache::InPlaceKvSdpa;
use tract_transformers::ops::moe_ffn::OptMoeFfn;

use crate::gguf;

/// How to load a model.
#[derive(Clone, Debug)]
pub struct Options {
    /// Threads to compute on. All the cores by default.
    pub threads: usize,
    /// Multiply weights in 4 to 8 bits in integers, by activations rounded to 8 bits, where the processor
    /// has the instructions: several times as fast, and slightly less precise.
    pub int8: bool,
    /// Compute in 32 bits what the model says to compute in 16. Processors with no arithmetic in 16
    /// bits, most of those of PCs, spend more time converting than computing.
    pub f32: bool,
    /// Hold keys and values in 16 bits rather than 32: half the memory to keep, and to read again
    /// for each token.
    pub half_caches: bool,
    /// Tokens of a prompt that go through the model together.
    pub chunk: usize,
}

impl Default for Options {
    fn default() -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        Options { threads, int8: true, f32: true, half_caches: true, chunk: 512 }
    }
}

pub struct Model {
    pub tokenizer: Tokenizer,
    /// From tokens to scores, or to what `head` takes.
    pub(crate) plan: Arc<TypedRunnableModel>,
    /// The end of the model, which gives the scores of the tokens it is asked for only.
    pub(crate) head: Option<Arc<TypedRunnableModel>>,
    pub(crate) executor: Executor,
    pub(crate) chunk: usize,
    /// Whether several sequences can go through it together: it then takes the positions of the
    /// tokens beside them.
    pub(crate) shares: bool,
    /// Bytes of keys and values that a token takes at work.
    pub(crate) position_bytes: usize,
    /// The type the model computes its keys and values in, by attention. Past prompts are kept in
    /// it: rounding them further would change the answers.
    pub(crate) cache_types: Vec<DatumType>,
    token_type: DatumType,
    vocabulary: usize,
    end: Vec<u32>,
    /// The chat template that came with the model.
    #[cfg_attr(not(feature = "template"), allow(dead_code))]
    pub(crate) template: Option<gguf::Template>,
    #[cfg(feature = "json")]
    parsers: std::sync::OnceLock<crate::grammar::Parsers>,
}

/// The names under which the end of an answer goes, in the families of models we know of.
const ENDS: [&str; 6] =
    ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "</s>"];

impl Model {
    /// Loads a model in the NNEF of tract, and the `tokenizer.json` that goes with it.
    pub fn load(
        model: impl AsRef<Path>,
        tokenizer: impl AsRef<Path>,
        options: &Options,
    ) -> Result<Arc<Model>> {
        let tokenizer = Tokenizer::from_file(tokenizer).map_err(|e| anyhow!(e))?;
        Self::build(nnef().model_for_path(model)?, tokenizer, options)
    }

    /// The same, for files that are already in memory.
    pub fn from_bytes(model: &[u8], tokenizer: &[u8], options: &Options) -> Result<Arc<Model>> {
        let tokenizer = Tokenizer::from_bytes(tokenizer).map_err(|e| anyhow!(e))?;
        Self::build(nnef().model_for_read(&mut &*model)?, tokenizer, options)
    }

    /// Loads a model in the GGUF of llama.cpp, which holds its tokenizer and its chat template too.
    ///
    /// The network is built here, from the numbers of the file: those of the families of Llama and
    /// of Qwen are known.
    pub fn load_gguf(model: impl AsRef<Path>, options: &Options) -> Result<Arc<Model>> {
        Self::build_gguf(gguf::load(model.as_ref())?, options)
    }

    /// The same, for a file that is already in memory.
    pub fn from_gguf_bytes(model: &[u8], options: &Options) -> Result<Arc<Model>> {
        Self::build_gguf(gguf::load_from(std::io::Cursor::new(model))?, options)
    }

    fn build_gguf(loaded: gguf::Loaded, options: &Options) -> Result<Arc<Model>> {
        let gguf::Loaded { mut model, tokenizer, template, end } = loaded;
        if !options.f32 {
            get_transform("f32_to_f16")?.context("No such transform")?.transform(&mut model)?;
        }
        let mut model = Self::build(model, tokenizer, options)?;
        let just_made = Arc::get_mut(&mut model).context("Just made")?;
        just_made.template = template;
        for token in end {
            if !just_made.end.contains(&token) {
                just_made.end.push(token);
            }
        }
        Ok(model)
    }

    /// Takes a model whose first input is tokens, `[1, S]`, and first output scores, `[1, _, V]`.
    pub fn build(
        mut model: TypedModel,
        tokenizer: Tokenizer,
        options: &Options,
    ) -> Result<Arc<Model>> {
        ensure!(options.threads > 0 && options.chunk > 0);
        let vocabulary = model
            .output_fact(0)?
            .shape
            .last()
            .and_then(|v| v.to_usize().ok())
            .context("The size of the vocabulary is not in the model")?;
        let head = cut_head(&mut model)?;
        let (model, shares) = prepare(model, options, head.is_some())?;
        ensure!(
            model.input_outlets()?.len() == 1 + shares as usize,
            "Only the tokens may be left to give to the model once its caches are found: {:?}",
            model.input_outlets()?.iter().map(|i| &model.node(i.node).name).collect::<Vec<_>>()
        );
        let (cache_types, position_bytes) = caches(&model)?;
        let token_type = model.input_fact(0)?.datum_type;
        let head = head.map(|head| prepare(head, options, false)?.0.into_runnable()).transpose()?;
        let executor = match options.threads {
            1 => Executor::SingleThread,
            n => Executor::multithread_with_name(n, "tract-llm"),
        };
        let end = ENDS.iter().filter_map(|name| tokenizer.token_to_id(name)).collect();
        Ok(Arc::new(Model {
            tokenizer,
            plan: model.into_runnable()?,
            head,
            executor,
            chunk: options.chunk,
            shares,
            position_bytes,
            cache_types,
            token_type,
            vocabulary,
            end,
            template: None,
            #[cfg(feature = "json")]
            parsers: Default::default(),
        }))
    }

    /// Whether several sequences can go through the model together. If not, an [`crate::Engine`]
    /// answers one request after the other.
    pub fn shares(&self) -> bool {
        self.shares
    }

    /// Scores the model gives, which may be more than the tokenizer has tokens.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The tokens that end an answer.
    pub fn end_tokens(&self) -> &[u32] {
        &self.end
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode_fast(text, true).map_err(|e| anyhow!(e))?.get_ids().to_vec())
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer.decode(tokens, true).map_err(|e| anyhow!(e))
    }

    /// Made on the first use: it goes over the whole vocabulary.
    #[cfg(feature = "json")]
    pub(crate) fn parsers(&self) -> Result<&crate::grammar::Parsers> {
        if self.parsers.get().is_none() {
            let _ = self.parsers.set(crate::grammar::Parsers::new(
                &self.tokenizer,
                &self.end,
                self.vocabulary,
            )?);
        }
        self.parsers.get().context("Just made")
    }

    /// Tells whether answers can be held to a grammar. It is then ready for those to come.
    #[cfg(feature = "json")]
    pub fn check(&self, grammar: &crate::Grammar) -> Result<()> {
        self.parsers()?.guide(grammar, false, "").map(|_| ())
    }

    pub(crate) fn input(&self, tokens: &[u32]) -> Result<TValue> {
        let tokens: Vec<i64> = tokens.iter().map(|t| *t as i64).collect();
        let tensor = Tensor::from_shape(&[1, tokens.len()], &tokens)?;
        Ok(tensor.cast_to_dt(self.token_type)?.into_owned().into_tvalue())
    }

    pub(crate) fn positions(&self, positions: Vec<i64>) -> Result<TValue> {
        let dt = self.plan.model().input_fact(1)?.datum_type;
        Ok(tensor1(&positions).cast_to_dt(dt)?.into_owned().into_tvalue())
    }
}

/// Optimizes a model for this processor, and to take several sequences together if `share` is asked
/// and it can: tells whether it does.
fn prepare(mut model: TypedModel, options: &Options, share: bool) -> Result<(TypedModel, bool)> {
    model.declutter()?;
    get_transform("transformers_detect_all")?
        .context("No such transform")?
        .transform(&mut model)?;
    let halves = model.nodes().iter().flat_map(|n| &n.outputs);
    let halves = halves.into_iter().any(|o| o.fact.datum_type == f16::datum_type());
    if options.f32 && halves {
        get_transform("f16_to_f32")?.context("No such transform")?.transform(&mut model)?;
        model.declutter()?;
    }
    let mut shares = false;
    if share {
        // A model whose attention does not look at all that comes before cannot, and stays as it is.
        let mut several = model.clone();
        let transform = get_transform("several_sequences")?.context("No such transform")?;
        if transform.transform(&mut several).is_ok() {
            (model, shares) = (several, true);
        }
    }
    let knobs = [("TRACT_Q40_INT8", options.int8), ("TRACT_KV_CACHE_F16", options.half_caches)];
    let knobs = knobs.map(|(knob, on)| (knob, if on { "true" } else { "false" }));
    let model = KnobScope::for_prepare(knobs)?.enter(|| model.into_optimized())?;
    Ok((model, shares))
}

/// Models made to write token by token drop all but the last one before the scores, which are
/// most of the work of their end. Takes what follows out of the model, to run it on the tokens
/// whose scores are wanted. `None`, and nothing done, if the model is not made this way.
fn cut_head(model: &mut TypedModel) -> Result<Option<TypedModel>> {
    let output = model.output_outlets()?[0];
    let mut after = vec![];
    let mut at = output;
    let hidden = loop {
        let node = model.node(at.node);
        let mut inputs = node.inputs.iter().filter(|i| !comes_from_weights(model, **i));
        let (Some(input), None) = (inputs.next(), inputs.next()) else { return Ok(None) };
        let (from, to) = (&model.outlet_fact(*input)?.shape, &model.outlet_fact(at)?.shape);
        if from.rank() == 3 && to.rank() == 3 && to[1].is_one() && !from[1].is_one() {
            if from[0] != to[0] || from[2] != to[2] {
                return Ok(None);
            }
            break *input;
        }
        after.push(node.id);
        at = *input;
    };
    let mut head = TypedModel { symbols: model.symbols.clone(), ..Default::default() };
    let mut fact = model.outlet_fact(hidden)?.without_value();
    fact.shape.set(1, model.symbols.sym("WANTED").to_dim());
    let source = head.add_source("hidden", fact)?;
    let mut known = HashMap::from([(at, source)]);
    for id in after.into_iter().rev() {
        let to = copy(model, &mut head, OutletId::new(id, 0), &mut known)?;
        known.insert(OutletId::new(id, 0), to);
    }
    head.select_output_outlets(&[known[&output]])?;
    // The others are the caches.
    let mut outputs = model.output_outlets()?.to_vec();
    outputs[0] = hidden;
    model.select_output_outlets(&outputs)?;
    Ok(Some(head))
}

fn comes_from_weights(model: &TypedModel, outlet: OutletId) -> bool {
    let node = model.node(outlet.node);
    node.op_is::<Const>()
        || !node.inputs.is_empty() && node.inputs.iter().all(|i| comes_from_weights(model, *i))
}

/// Wires what gives `outlet` in another model, from what is already known there.
fn copy(
    from: &TypedModel,
    to: &mut TypedModel,
    outlet: OutletId,
    known: &mut HashMap<OutletId, OutletId>,
) -> Result<OutletId> {
    if let Some(known) = known.get(&outlet) {
        return Ok(*known);
    }
    let node = from.node(outlet.node);
    let inputs =
        node.inputs.iter().map(|i| copy(from, to, *i, known)).collect::<Result<TVec<_>>>()?;
    let wires = to.wire_node(&node.name, node.op.clone(), &inputs)?;
    for (slot, wire) in wires.iter().enumerate() {
        known.insert(OutletId::new(node.id, slot), *wire);
    }
    Ok(known[&outlet])
}

fn nnef() -> tract_nnef::framework::Nnef {
    tract_nnef::nnef().with_tract_resource().with_tract_transformers()
}

/// Checks that every state of the model is a cache we can cut, copy and extend. Tells the types of
/// their keys and values, and the bytes that each position takes in all.
fn caches(model: &TypedModel) -> Result<(Vec<DatumType>, usize)> {
    let (mut types, mut bytes) = (vec![], 0);
    for node in model.nodes() {
        if let Some(op) = node.op_as::<InPlaceKvSdpa>() {
            let keys: &TypedFact = model.outlet_fact(node.inputs[1])?;
            // What is held in 16 bits has nothing more to give in 32.
            types.push(if op.cache_dt.size_of() == 2 { op.cache_dt } else { keys.datum_type });
            let width = keys.shape.iter().enumerate().filter(|(axis, _)| *axis != op.axis);
            let width = width.map(|(_, dim)| Ok(dim.to_usize()?)).product::<Result<usize>>()?;
            bytes += 2 * width * op.cache_dt.size_of();
        } else if node.op_is::<OptMoeFfn>() {
            // Its state is room to work in: it keeps nothing of the tokens.
        } else if node.op.state(&tract_nnef::internal::EvalContext::out_of_plan())?.is_some() {
            anyhow::bail!("{node} has a state that is not the cache of an attention");
        }
    }
    ensure!(!types.is_empty(), "No attention with a cache was found in the model");
    Ok((types, bytes))
}
