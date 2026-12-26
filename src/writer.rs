//! One answer as it is written: from the scores the model gives to the tokens to give it next.

use anyhow::{Result, anyhow};
use tokenizers::{
    DecodeStream, DecoderWrapper, ModelWrapper, NormalizerWrapper, PostProcessorWrapper,
    PreTokenizerWrapper,
};

use crate::batch::Scores;
use crate::draft::{Guess, Lookup};
use crate::sampler::Sampler;
use crate::session::common;
use crate::{Finish, Model, Request};

type Decoder<'m> = DecodeStream<
    'm,
    ModelWrapper,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

pub(crate) struct Writer<'m> {
    model: &'m Model,
    sampler: Sampler,
    decoder: Decoder<'m>,
    #[cfg(feature = "json")]
    guide: Option<crate::grammar::Guide>,
    lookup: Lookup,
    guess: Guess,
    guesses: usize,
    max_tokens: usize,
    pub text: String,
    pub tokens: Vec<u32>,
    pub guessed: usize,
    pub right: usize,
}

/// What to do once scores were read.
pub(crate) enum Next {
    /// Give the model these tokens, which it has not seen.
    Run(Vec<u32>),
    End(Finish),
}

impl<'m> Writer<'m> {
    pub fn new(
        model: &'m Model,
        request: &Request,
        prompt: &[u32],
        #[cfg(feature = "json")] guide: Option<crate::grammar::Guide>,
    ) -> Writer<'m> {
        Writer {
            model,
            sampler: Sampler::new(&request.sampling),
            decoder: model.tokenizer.decode_stream(!request.special),
            #[cfg(feature = "json")]
            guide,
            lookup: Lookup::new(prompt),
            guess: Guess::default(),
            guesses: if model.head.is_some() { request.guesses } else { 0 },
            max_tokens: request.max_tokens,
            text: String::new(),
            tokens: vec![],
            guessed: 0,
            right: 0,
        }
    }

    /// Guesses what comes after the tokens that go in the next turn, of `others` tokens without
    /// these guesses.
    pub fn guess(&mut self, others: usize) -> &[u32] {
        let left = self.max_tokens - self.tokens.len();
        self.guess = self.lookup.guess(self.guesses.min(left.saturating_sub(1)), others);
        self.guessed += self.guess.tokens.len();
        &self.guess.tokens
    }

    /// Reads the scores of what comes after the known tokens, then after each guess. `on_text` gets
    /// the text as it comes, and may stop it.
    ///
    /// Returns how many guesses were right, and what is next.
    pub fn read(
        &mut self,
        mut scores: Vec<Scores>,
        on_text: impl FnMut(&str, usize) -> bool,
    ) -> Result<(usize, Next)> {
        let guess = std::mem::take(&mut self.guess);
        let mut right = 0;
        let next = self.read_after(&guess.tokens, &mut right, &mut scores, on_text)?;
        self.right += right;
        self.lookup.learn(&guess, right);
        Ok((right, next))
    }

    fn read_after(
        &mut self,
        guess: &[u32],
        right: &mut usize,
        scores: &mut [Scores],
        mut on_text: impl FnMut(&str, usize) -> bool,
    ) -> Result<Next> {
        while self.tokens.len() < self.max_tokens {
            let scores = &mut scores[*right];
            #[cfg(feature = "json")]
            if let Some(guide) = &mut self.guide {
                guide.mask(scores)?;
            }
            let token = self
                .sampler
                .sample(scores, self.lookup.tokens())
                .ok_or_else(|| anyhow!("The model gave no token a score"))?;
            if self.model.end_tokens().contains(&token) {
                return Ok(Next::End(Finish::Stop));
            }
            #[allow(unused_mut)]
            let mut next = vec![token];
            #[cfg(feature = "json")]
            if let Some(guide) = &mut self.guide {
                next.extend(guide.accept(token)?);
            }
            next.truncate(self.max_tokens - self.tokens.len());
            for token in &next {
                self.tokens.push(*token);
                if let Some(text) = self.decoder.step(*token).map_err(|e| anyhow!(e))? {
                    self.text.push_str(&text);
                    if !on_text(&text, self.tokens.len()) {
                        return Ok(Next::End(Finish::Cancelled));
                    }
                }
            }
            if self.tokens.len() == self.max_tokens {
                break;
            }
            #[cfg(feature = "json")]
            if self.guide.as_ref().is_some_and(|g| g.is_over()) {
                return Ok(Next::End(Finish::Stop));
            }
            self.lookup.extend(&next);
            let taken = common(&next, &guess[*right..]);
            *right += taken;
            if taken < next.len() {
                // Wrong from there on, or past the guesses.
                next.drain(..taken);
                return Ok(Next::Run(next));
            }
        }
        Ok(Next::End(Finish::Length))
    }
}
