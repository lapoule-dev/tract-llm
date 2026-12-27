//! The choice of one text among several, by how likely the model finds each.
//!
//! Nothing is written: each text is read after the prompt, itself read once. The ways to compare
//! texts of several lengths are those of SGLang.

use std::sync::mpsc::channel;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::scheduler::{Event, Job};
use crate::session::common;
use crate::{Engine, Request};

/// How to compare texts that do not have as many tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// The best mean over its tokens. A long text whose end can only follow its start does well.
    #[default]
    TokenLengthNormalized,
    /// The best first token, then the best second among those left, and so on. A text that is over
    /// goes on with its mean.
    GreedyTokenSelection,
    /// The best mean of what the prompt adds to each token: a text likely everywhere gets nothing
    /// for it. Reads each text a second time, alone.
    UnconditionalLikelihoodNormalized,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    /// The place of the text chosen.
    pub index: usize,
    /// For each text, the logarithms of the probabilities of its tokens.
    pub logprobs: Vec<Vec<f32>>,
    /// What the texts were compared by. With a greedy selection, their means, which do not decide.
    pub scores: Vec<f32>,
}

impl Engine {
    /// Chooses what best follows a prompt. The texts must differ, and none may be empty.
    pub fn choose(&self, prompt: &str, texts: &[&str], method: Method) -> Result<Decision> {
        ensure!(!texts.is_empty(), "A choice among nothing");
        ensure!(texts.iter().all(|text| !text.is_empty()), "An empty text to choose");
        let alone = self.model().encode(prompt)?;
        let whole = texts.iter().map(|text| self.model().encode(&format!("{prompt}{text}")));
        let whole = whole.collect::<Result<Vec<_>>>()?;
        // The end of the prompt and the start of a text may make one token: compare from there.
        let from = whole.iter().map(|tokens| common(tokens, &alone)).min().unwrap_or(0);
        ensure!(from > 0, "An empty prompt");
        let logprobs = self.score(whole.iter().map(|tokens| (tokens.clone(), from)))?;
        let scores: Vec<f32> = match method {
            Method::UnconditionalLikelihoodNormalized => {
                // Nothing comes before the first token to tell how likely it is.
                let texts = whole.iter().map(|tokens| (tokens[from..].to_vec(), 1));
                let without = self.score(texts)?;
                let gains = logprobs.iter().zip(&without).map(|(with, without)| {
                    (with.iter().sum::<f32>() - without.iter().sum::<f32>()) / with.len() as f32
                });
                gains.collect()
            }
            _ => logprobs.iter().map(|logprobs| mean(logprobs)).collect(),
        };
        let index = match method {
            Method::GreedyTokenSelection => greedy(&logprobs),
            _ => best(&scores, &(0..texts.len()).collect::<Vec<_>>()),
        };
        Ok(Decision { index, logprobs, scores })
    }

    /// For each list of tokens, the logarithms of the probabilities of those from some place on.
    fn score(&self, texts: impl Iterator<Item = (Vec<u32>, usize)>) -> Result<Vec<Vec<f32>>> {
        // All at once, for the engine to read together what it can.
        let jobs = texts.map(|(prompt, from)| {
            if prompt.len() <= from {
                return Ok(None);
            }
            let (events, received) = channel();
            let stop = std::sync::Arc::default();
            self.send(Job {
                request: Request { max_tokens: 0, guesses: 0, ..Request::new(String::new()) },
                prompt,
                score_from: Some(from),
                #[cfg(feature = "json")]
                guide: None,
                start: Instant::now(),
                events,
                cancelled: std::sync::Arc::downgrade(&stop),
            })?;
            Ok(Some((received, stop)))
        });
        let jobs = jobs.collect::<Result<Vec<_>>>()?;
        let scores = jobs.into_iter().map(|job| {
            let Some((received, _stop)) = job else { return Ok(vec![]) };
            match received.recv().context("The engine stopped")? {
                Event::Scored(logprobs) => Ok(logprobs),
                Event::End(end) => end.and_then(|_| anyhow::bail!("No scores")),
                Event::Text(..) => anyhow::bail!("A text rather than scores"),
            }
        });
        scores.collect()
    }
}

fn mean(all: &[f32]) -> f32 {
    all.iter().sum::<f32>() / all.len() as f32
}

/// The first of the best among `left`.
fn best(scores: &[f32], left: &[usize]) -> usize {
    left.iter().copied().reduce(|a, b| if scores[b] > scores[a] { b } else { a }).unwrap_or(0)
}

fn greedy(logprobs: &[Vec<f32>]) -> usize {
    let mut left: Vec<usize> = (0..logprobs.len()).collect();
    for at in 0..logprobs.iter().map(Vec::len).max().unwrap_or(0) {
        let here = logprobs.iter().map(|l| l.get(at).copied().unwrap_or_else(|| mean(l)));
        let here: Vec<f32> = here.collect();
        let top = here[best(&here, &left)];
        left.retain(|ix| here[*ix] == top);
        if left.len() == 1 {
            break;
        }
    }
    left[0]
}

/// The logarithm of the probability of a token.
pub(crate) fn logprob(scores: &[f32], token: u32) -> f32 {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // In 64 bits: there are many of them, most of which are small.
    let total: f64 = scores.iter().map(|score| ((score - top) as f64).exp()).sum();
    scores.get(token as usize).map_or(f32::NEG_INFINITY, |s| s - top - total.ln() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities() {
        let ln = |p: f32| p.ln();
        let scores = [ln(1.) + 50., ln(2.) + 50., ln(5.) + 50., f32::NEG_INFINITY];
        for (token, p) in [(0, 0.125), (1, 0.25), (2, 0.625)] {
            assert!((logprob(&scores, token) - ln(p)).abs() < 1e-5);
        }
        assert_eq!(logprob(&scores, 3), f32::NEG_INFINITY);
        assert_eq!(logprob(&scores, 9), f32::NEG_INFINITY);
    }

    #[test]
    fn token_after_token() {
        // The best mean is that of the last, the best start that of the first two.
        let all = [vec![-1., -3.], vec![-1., -2., -9.], vec![-1.5, -0.1]];
        assert_eq!(greedy(&all), 1);
        assert_eq!(best(&all.iter().map(|l| mean(l)).collect::<Vec<_>>(), &[0, 1, 2]), 2);
        // One that is over goes on with its mean.
        assert_eq!(greedy(&[vec![-1.], vec![-1., -2.]]), 0);
        assert_eq!(greedy(&[vec![-1.], vec![-1., -0.5]]), 1);
        assert_eq!(greedy(&[vec![-1., -2.], vec![-1., -2.]]), 0);
    }
}
