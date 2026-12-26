//! One sequence of tokens, and what the model remembers of it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use tract_nnef::tract_core::plan::eval;

use crate::Model;
use crate::batch::{Batch, Turn};

pub struct Session {
    batch: Batch,
    chunk: usize,
}

/// Length of the common start of two sequences.
pub(crate) fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

impl Session {
    pub fn new(model: &Arc<Model>) -> Result<Session> {
        Ok(Session { batch: Batch::new(model, 1)?, chunk: model.chunk })
    }

    /// Several sequences that go through the model together, for a caller that chooses the tokens
    /// itself. The methods that do not say which speak of the first.
    pub fn several(model: &Arc<Model>, count: usize) -> Result<Session> {
        Ok(Session { batch: Batch::new(model, count)?, chunk: model.chunk })
    }

    /// Runs `tokens` in the sequence `ix`, like [`Session::feed`].
    pub fn feed_one(&mut self, ix: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        self.score(ix, tokens, 1)?.pop().context("No scores")
    }

    /// Runs tokens of each of the sequences, all at once. Returns the scores of what comes next in
    /// each.
    pub fn feed_all(&mut self, tokens: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        ensure!(tokens.len() == self.batch.slots(), "Tokens of {} sequences", tokens.len());
        let turns = tokens.iter().enumerate();
        let turns = turns.map(|(slot, tokens)| Turn { slot, tokens, scored: 1 });
        Ok(self.batch.run(&turns.collect::<Vec<_>>())?.into_iter().flatten().collect())
    }

    /// The tokens that went through the model.
    pub fn tokens(&self) -> &[u32] {
        self.batch.held(0)
    }

    /// Goes back to the first `len` tokens.
    pub fn truncate(&mut self, len: usize) {
        self.batch.truncate(0, len);
    }

    /// Forgets the tokens of all the sequences.
    pub fn clear(&mut self) {
        (0..self.batch.slots()).for_each(|slot| self.batch.clear(slot));
    }

    /// Runs `tokens` through the model, after those it has seen. Returns the scores of the token
    /// that comes next.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.feed_and_score(tokens, 1)?.pop().context("No scores")
    }

    /// The same, with the scores of what comes after each of the `last` tokens, in their order.
    pub fn feed_and_score(&mut self, tokens: &[u32], last: usize) -> Result<Vec<Vec<f32>>> {
        self.score(0, tokens, last)
    }

    fn score(&mut self, slot: usize, tokens: &[u32], last: usize) -> Result<Vec<Vec<f32>>> {
        ensure!(last > 0 && last <= tokens.len(), "Scores of {last} tokens of {}", tokens.len());
        let mut scores = vec![];
        let mut left = tokens.len();
        for tokens in tokens.chunks(self.chunk) {
            left -= tokens.len();
            let scored = last.saturating_sub(left).min(tokens.len());
            scores.extend(self.batch.run(&[Turn { slot, tokens, scored }])?.remove(0));
        }
        Ok(scores)
    }

    /// Runs tokens like [`Session::feed_all`], and tells how long each kind of operator took, the
    /// longest first, with how many of them there are.
    pub fn profile(&mut self, tokens: &[Vec<u32>]) -> Result<Vec<(String, Duration, usize)>> {
        let mut times: HashMap<String, (Duration, usize)> = HashMap::new();
        let turns = tokens.iter().enumerate();
        let turns = turns.map(|(slot, tokens)| Turn { slot, tokens, scored: 1 });
        self.batch.run_with(&turns.collect::<Vec<_>>(), &mut |turn, state, node, input| {
            let start = Instant::now();
            let output = eval(turn, state, node, input);
            let time = times.entry(node.op.name().to_string()).or_default();
            *time = (time.0 + start.elapsed(), time.1 + 1);
            output
        })?;
        let mut times: Vec<_> = times.into_iter().map(|(op, (time, n))| (op, time, n)).collect();
        times.sort_by_key(|t| std::cmp::Reverse(t.1));
        Ok(times)
    }
}
