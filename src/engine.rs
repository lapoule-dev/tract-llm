//! Prompts in, answers out, several at once.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};

use crate::scheduler::{Event, Job, Scheduler};
use crate::{Model, Sampling};

/// What to answer to, and how.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub sampling: Sampling,
    pub max_tokens: usize,
    /// Tokens guessed ahead at most, for the model to check them at once: the answer is the same,
    /// sooner when it takes up the prompt or repeats itself. 0 writes the tokens one by one.
    pub guesses: usize,
    #[cfg(feature = "json")]
    pub grammar: Option<crate::Grammar>,
    /// Let the model reason first, between `<think>` and `</think>`, where the grammar does not
    /// hold. The prompt may have opened this reasoning.
    #[cfg(feature = "json")]
    pub think: bool,
    /// Tell the special tokens in the text. Some models write their calls to tools with them.
    pub special: bool,
}

impl Request {
    pub fn new(prompt: impl Into<String>) -> Request {
        Request {
            prompt: prompt.into(),
            sampling: Sampling::default(),
            max_tokens: 1024,
            guesses: 31,
            #[cfg(feature = "json")]
            grammar: None,
            #[cfg(feature = "json")]
            think: false,
            special: false,
        }
    }
}

/// Why an answer ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model said so, or its grammar did.
    Stop,
    /// It has as many tokens as were asked for.
    Length,
    /// The caller stopped it.
    Cancelled,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Tokens of the prompt.
    pub prompt: usize,
    /// Those of them that did not have to go through the model again.
    pub reused: usize,
    /// Tokens guessed while writing.
    pub guessed: usize,
    /// Those of them that were right.
    pub right: usize,
    /// From the request to the scores of the first token.
    pub reading: Duration,
    /// From there to the end.
    pub writing: Duration,
}

#[derive(Clone, Debug)]
pub struct Answer {
    pub text: String,
    pub tokens: Vec<u32>,
    pub finish: Finish,
    pub stats: Stats,
}

/// What an engine may take on.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Answers written at the same time. More requests wait for one of them to end.
    pub sequences: usize,
    /// Bytes of keys and values of the sequences at work and of the last ones, at most. A request
    /// that does not fit waits, unless it is alone.
    pub caches: usize,
    /// Bytes of keys and values of past prompts kept beside these.
    pub prefixes: usize,
    /// Tokens of a prompt read in one turn while answers are written: more of them read it sooner,
    /// and hold the answers longer.
    pub share: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { sequences: 16, caches: 2 << 30, prefixes: 512 << 20, share: 64 }
    }
}

/// A model at work on a thread of its own, and what it remembers from a request to the next.
///
/// Requests may come from several threads. They go through the model together.
pub struct Engine {
    model: Arc<Model>,
    jobs: Option<Sender<Job>>,
    worker: Option<JoinHandle<()>>,
}

impl Engine {
    pub fn new(model: Arc<Model>) -> Result<Engine> {
        Engine::with_limits(model, &Limits::default())
    }

    pub fn with_limits(model: Arc<Model>, limits: &Limits) -> Result<Engine> {
        let (jobs, received) = channel::<Job>();
        let (ready, is_ready) = channel();
        let (shared, limits) = (model.clone(), limits.clone());
        let worker = std::thread::Builder::new().name("tract-llm".into()).spawn(move || {
            let mut scheduler = match Scheduler::new(&shared, &limits) {
                Ok(scheduler) => scheduler,
                Err(e) => return drop(ready.send(Err(e))),
            };
            let _ = ready.send(Ok(()));
            // Until the engine is dropped.
            while let Ok(job) = received.recv() {
                scheduler.add(job);
                while !scheduler.is_idle() {
                    received.try_iter().for_each(|job| scheduler.add(job));
                    scheduler.step();
                }
            }
        })?;
        is_ready.recv().context("The engine did not start")??;
        Ok(Engine { model, jobs: Some(jobs), worker: Some(worker) })
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub(crate) fn send(&self, job: Job) -> Result<()> {
        let jobs = self.jobs.as_ref().expect("Until it is dropped");
        jobs.send(job).ok().context("The engine stopped")
    }

    /// Answers a request. `on_text` gets the text as it comes, and may stop it.
    pub fn generate(
        &self,
        request: &Request,
        mut on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Answer> {
        let start = Instant::now();
        let prompt = self.model.encode(&request.prompt)?;
        ensure!(!prompt.is_empty(), "An empty prompt");
        #[cfg(feature = "json")]
        let guide = request
            .grammar
            .as_ref()
            .map(|g| self.model.parsers()?.guide(g, request.think, &request.prompt))
            .transpose()?;
        let (events, received) = channel();
        // Should `on_text` panic, this goes, and the answer ends.
        let stop = Arc::new(AtomicBool::new(false));
        let job = Job {
            request: request.clone(),
            prompt,
            score_from: None,
            #[cfg(feature = "json")]
            guide,
            start,
            events,
            cancelled: Arc::downgrade(&stop),
        };
        self.send(job)?;
        // The text and the tokens the caller had when it stopped the answer: some more may come
        // before the engine knows.
        let (mut text, mut stopped) = (String::new(), None);
        loop {
            match received.recv().context("The engine stopped")? {
                Event::Text(new, tokens) if stopped.is_none() => {
                    text += &new;
                    if on_text(&new).is_break() {
                        stop.store(true, Ordering::Relaxed);
                        stopped = Some(tokens);
                    }
                }
                Event::Text(..) | Event::Scored(_) => (),
                Event::End(answer) => {
                    let mut answer = answer?;
                    if let Some(tokens) = stopped {
                        answer.tokens.truncate(tokens);
                        answer.text = text;
                        answer.finish = Finish::Cancelled;
                    }
                    return Ok(answer);
                }
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
