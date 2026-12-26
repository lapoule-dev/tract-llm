//! Several sequences of tokens that go through the model together, and what it remembers of each.
//!
//! Tokens make one row, whoever they belong to. The weights are read once for all of them, which is
//! what takes a processor its time; only attention looks at whose they are.

use std::ops::Range;
use std::sync::Arc;

use anyhow::{Result, ensure};
use tract_linalg::multithread::multithread_tract_scope;
use tract_nnef::prelude::*;
use tract_nnef::tract_core::ops::OpState;
use tract_nnef::tract_core::plan::{EvalContext, eval};
use tract_transformers::ops::inplace_kv_cache::{InPlaceKvSdpaState, KeysValues, Sequences};

use crate::Model;
use crate::prefix::Piece;

/// Tokens that go on with a sequence.
pub(crate) struct Turn<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    /// How many of the last ones to give the scores of.
    pub scored: usize,
}

/// The scores of all the tokens that may come next.
pub(crate) type Scores = Vec<f32>;

pub(crate) struct Batch {
    model: Arc<Model>,
    state: TypedSimpleState,
    head: Option<TypedSimpleState>,
    /// The tokens that the caches hold, for each sequence.
    held: Vec<Vec<u32>>,
}

/// What evaluates an operator, for a caller that measures it.
pub(crate) type Eval<'a> = dyn FnMut(
        &EvalContext,
        Option<&mut (dyn OpState + 'static)>,
        &TypedNode,
        TVec<TValue>,
    ) -> TractResult<TVec<TValue>>
    + 'a;

/// The positions of `[1, S, D]` in `ranges`, one after the other.
fn pick(hidden: &Tensor, ranges: impl Iterator<Item = Range<usize>>) -> TractResult<TValue> {
    let parts = ranges.map(|r| hidden.slice(1, r.start, r.end)).collect::<TractResult<Vec<_>>>()?;
    Ok(match <[Tensor; 1]>::try_from(parts) {
        Ok([one]) => one,
        Err(parts) => Tensor::stack_tensors(1, &parts)?,
    }
    .into_tvalue())
}

impl Batch {
    pub fn new(model: &Arc<Model>, slots: usize) -> Result<Batch> {
        ensure!(slots == 1 || slots > 1 && model.shares, "The model takes one sequence at a time");
        let head = model.head.as_ref().map(|head| head.spawn()).transpose()?;
        let state = model.plan.spawn()?;
        Ok(Batch { model: model.clone(), state, head, held: vec![vec![]; slots] })
    }

    /// The tokens of a sequence that went through the model.
    pub fn held(&self, slot: usize) -> &[u32] {
        &self.held[slot]
    }

    pub fn slots(&self) -> usize {
        self.held.len()
    }

    fn caches(&mut self, slot: usize) -> impl Iterator<Item = &mut KeysValues> {
        let states = self.state.op_states.iter_mut().flatten();
        states.filter_map(move |s| Some(s.downcast_mut::<InPlaceKvSdpaState>()?.sequence(slot)))
    }

    /// Goes back to the first `len` tokens of a sequence.
    pub fn truncate(&mut self, slot: usize, len: usize) {
        if len < self.held[slot].len() {
            self.held[slot].truncate(len);
            self.caches(slot).for_each(|cache| cache.truncate(len));
        }
    }

    /// Forgets a sequence, and gives its memory back.
    pub fn clear(&mut self, slot: usize) {
        self.held[slot] = vec![];
        self.caches(slot).for_each(|cache| cache.clear());
    }

    /// Runs the tokens of these sequences through the model. Returns the scores asked for, in the
    /// same order.
    pub fn run(&mut self, turns: &[Turn]) -> Result<Vec<Vec<Scores>>> {
        self.run_with(turns, &mut |turn, state, node, input| eval(turn, state, node, input))
    }

    pub fn run_with(&mut self, turns: &[Turn], eval: &mut Eval) -> Result<Vec<Vec<Scores>>> {
        let scores = self.compute(turns, eval);
        for Turn { slot, tokens, .. } in turns {
            if scores.is_ok() {
                self.held[*slot].extend(*tokens);
            } else {
                // Some of the caches may have grown.
                let len = self.held[*slot].len();
                self.caches(*slot).for_each(|cache| cache.truncate(len));
            }
        }
        scores
    }

    fn compute(&mut self, turns: &[Turn], eval: &mut Eval) -> Result<Vec<Vec<Scores>>> {
        ensure!(turns.iter().all(|t| !t.tokens.is_empty() && t.scored <= t.tokens.len()));
        ensure!(turns.len() == 1 || turns.len() > 1 && self.model.shares);
        let tokens: Vec<u32> = turns.iter().flat_map(|t| t.tokens).copied().collect();
        let mut inputs = tvec!(self.model.input(&tokens)?);
        if self.model.shares {
            let positions = turns.iter().flat_map(|t| {
                let held = self.held[t.slot].len();
                (held..held + t.tokens.len()).map(|at| at as i64)
            });
            inputs.push(self.model.positions(positions.collect())?);
            let sequences = turns.iter().map(|t| (t.slot, t.tokens.len())).collect();
            self.state.turn_state.shared.insert(Sequences(sequences));
        }
        let wanted: usize = turns.iter().map(|t| t.scored).sum();
        ensure!(
            self.model.head.is_some() || wanted <= 1,
            "The model gives the scores of its last token only"
        );
        let output = multithread_tract_scope(self.model.executor.clone(), || {
            let output = self.state.run_plan_with_eval(inputs, &mut *eval)?.swap_remove(0);
            match &mut self.head {
                Some(head) if wanted > 0 => {
                    let mut end = 0;
                    let ranges = turns.iter().filter_map(|t| {
                        end += t.tokens.len();
                        (t.scored > 0).then_some(end - t.scored..end)
                    });
                    let hidden = pick(&output, ranges)?;
                    Ok(head.run_plan_with_eval(tvec!(hidden), &mut *eval)?.swap_remove(0))
                }
                _ => TractResult::Ok(output),
            }
        })?;
        if wanted == 0 {
            return Ok(turns.iter().map(|_| vec![]).collect());
        }
        let output = output.cast_to::<f32>()?;
        let output = output.try_as_plain_ram()?.as_slice::<f32>()?;
        let vocabulary = self.model.vocabulary();
        let from = output.len() - wanted * vocabulary;
        let mut scores = output[from..].chunks_exact(vocabulary).map(|scores| scores.to_vec());
        Ok(turns.iter().map(|t| scores.by_ref().take(t.scored).collect()).collect())
    }

    /// Copies what the caches hold of the tokens of `range`.
    pub fn copy_out(&mut self, slot: usize, range: Range<usize>) -> Result<Vec<[Tensor; 2]>> {
        let model = self.model.clone();
        self.caches(slot)
            .zip(&model.cache_types)
            .map(|(cache, dt)| {
                // What the model computed in f16 takes half of it, whatever the caches are in.
                let [k, v] = cache.range(range.clone())?;
                Ok([k.cast_to_dt(*dt)?.into_owned(), v.cast_to_dt(*dt)?.into_owned()])
            })
            .collect()
    }

    /// Adds tokens that went through the model after the same ones as those of this sequence.
    pub fn copy_in(&mut self, slot: usize, piece: &Piece) -> Result<()> {
        ensure!(piece.caches.len() == self.model.cache_types.len());
        for (cache, [k, v]) in self.caches(slot).zip(&piece.caches) {
            cache.append([k, v])?;
        }
        self.held[slot].extend(&piece.tokens);
        Ok(())
    }

    /// Goes on with a sequence as another did, up to its first `len` tokens.
    pub fn copy(&mut self, from: usize, to: usize, len: usize) -> Result<()> {
        let start = self.held[to].len();
        ensure!(self.held[from].get(..start) == Some(&self.held[to]) && start <= len);
        ensure!(len <= self.held[from].len());
        for state in self.state.op_states.iter_mut().flatten() {
            if let Some(state) = state.downcast_mut::<InPlaceKvSdpaState>() {
                let [k, v] = state.sequence(from).range(start..len)?;
                state.sequence(to).append([&k, &v])?;
            }
        }
        let tokens = self.held[from][start..len].to_vec();
        self.held[to].extend(tokens);
        Ok(())
    }
}
