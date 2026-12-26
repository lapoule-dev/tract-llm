//! Who goes through the model at each turn.
//!
//! A request joins as soon as there is room, and leaves once answered: nobody waits for the
//! longest answer of a group. This is the continuous batching of Orca (Yu et al., 2022). Prompts
//! are read by parts beside the answers being written, which then never stop for long, as in
//! Sarathi-Serve (Agrawal et al., 2024).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};

use crate::batch::{Batch, Scores, Turn};
use crate::choices::logprob;
use crate::prefix::PrefixCache;
use crate::session::common;
use crate::writer::{Next, Writer};
use crate::{Answer, Finish, Limits, Model, Request, Stats};

/// A request on its way, with what tells its caller.
pub(crate) struct Job {
    pub request: Request,
    pub prompt: Vec<u32>,
    /// Write nothing: tell how likely the tokens of the prompt are, from this one on.
    pub score_from: Option<usize>,
    #[cfg(feature = "json")]
    pub guide: Option<crate::grammar::Guide>,
    pub start: Instant,
    pub events: Sender<Event>,
    /// The caller holds the other end: it is over once set, or once nobody has it.
    pub cancelled: Weak<AtomicBool>,
}

impl Job {
    /// The start of the prompt that need not go through the model if it is known. What comes after
    /// it is told by the output of a token, which has to run whatever happens.
    fn may_be_known(&self) -> &[u32] {
        &self.prompt[..self.score_from.unwrap_or(self.prompt.len()) - 1]
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.upgrade().is_none_or(|told| told.load(Ordering::Relaxed))
    }
}

pub(crate) enum Event {
    /// Some text, and how many tokens the answer has with it.
    Text(String, usize),
    /// The logarithms of the probabilities that were asked for: there is no more to come.
    Scored(Vec<f32>),
    End(Result<Answer>),
}

struct Live<'m> {
    job: Job,
    writer: Writer<'m>,
    /// Known tokens that the model has not seen: the end of the prompt, then what was written.
    next: Vec<u32>,
    /// The number of tokens guessed after them in this turn.
    guessed: usize,
    reused: usize,
    /// When the first scores came.
    read: Option<Instant>,
    logprobs: Vec<f32>,
}

#[derive(Default)]
struct Slot<'m> {
    live: Option<Live<'m>>,
    used: u64,
}

pub(crate) struct Scheduler<'m> {
    model: &'m Model,
    batch: Batch,
    prefixes: PrefixCache,
    waiting: VecDeque<Job>,
    slots: Vec<Slot<'m>>,
    clock: u64,
    /// The tokens that all the caches hold at most, but for those written since they were let in.
    room: usize,
    share: usize,
}

/// A prompt waits for another being read rather than read so many tokens a second time.
const WORTH_WAITING: usize = 32;

impl<'m> Scheduler<'m> {
    pub fn new(model: &'m Arc<Model>, limits: &Limits) -> Result<Scheduler<'m>> {
        let slots = if model.shares { limits.sequences.max(1) } else { 1 };
        Ok(Scheduler {
            model,
            batch: Batch::new(model, slots)?,
            prefixes: PrefixCache::new(limits.prefixes),
            waiting: VecDeque::new(),
            slots: (0..slots).map(|_| Slot::default()).collect(),
            clock: 0,
            room: limits.caches / model.position_bytes,
            share: limits.share.max(1),
        })
    }

    pub fn add(&mut self, job: Job) {
        self.waiting.push_back(job);
    }

    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.slots.iter().all(|slot| slot.live.is_none())
    }

    fn lives(&self) -> impl Iterator<Item = &Live<'m>> {
        self.slots.iter().filter_map(|slot| slot.live.as_ref())
    }

    /// The positions a sequence takes, those of the prompt it still has to read included.
    fn takes(&self, slot: usize) -> usize {
        let next = self.slots[slot].live.as_ref().map_or(0, |live| live.next.len());
        self.batch.held(slot).len() + next
    }

    /// Lets in the requests there is room for, in their order.
    fn admit(&mut self) {
        let mut ix = 0;
        while ix < self.waiting.len() {
            let free: Vec<usize> =
                (0..self.slots.len()).filter(|s| self.slots[*s].live.is_none()).collect();
            let busy = (0..self.slots.len()).filter(|s| self.slots[*s].live.is_some());
            let taken: usize = busy.map(|slot| self.takes(slot)).sum();
            let prompt = &self.waiting[ix].prompt;
            if free.is_empty() || taken > 0 && taken + prompt.len() > self.room {
                return;
            }
            let start = self.waiting[ix].may_be_known();
            let same = |slot: usize| common(self.batch.held(slot), start);
            let known = (0..self.slots.len()).map(same).max().unwrap_or(0);
            let known = known.max(self.prefixes.known(start));
            let coming = self.lives().filter(|live| live.read.is_none());
            let coming = coming.map(|live| common(&live.job.prompt, start)).max().unwrap_or(0);
            if coming > known + WORTH_WAITING {
                ix += 1;
                continue;
            }
            let by_use = |slot: &usize| (same(*slot), std::cmp::Reverse(self.slots[*slot].used));
            let slot = free.into_iter().max_by_key(by_use).expect("Not empty");
            let job = self.waiting.remove(ix).expect("Within the queue");
            if let Err(e) = self.enter(slot, job.may_be_known()) {
                self.batch.clear(slot);
                let _ = job.events.send(Event::End(Err(e)));
                continue;
            }
            self.make_room();
            let reused = self.batch.held(slot).len();
            #[allow(unused_mut)]
            let mut job = job;
            let writer = Writer::new(
                self.model,
                &job.request,
                &job.prompt,
                #[cfg(feature = "json")]
                job.guide.take(),
            );
            let next = job.prompt[reused..].to_vec();
            let live = Live { job, writer, next, guessed: 0, reused, read: None, logprobs: vec![] };
            self.slots[slot].live = Some(live);
        }
    }

    /// Leaves in a slot what is known of the start of a prompt.
    fn enter(&mut self, slot: usize, prompt: &[u32]) -> Result<()> {
        self.clock += 1;
        self.slots[slot].used = self.clock;
        self.batch.truncate(slot, common(self.batch.held(slot), prompt));
        let own = self.batch.held(slot).len();
        let others = (0..self.slots.len()).map(|s| (common(self.batch.held(s), prompt), s));
        let (len, from) = others.max().expect("There is a slot");
        if len > own && len >= self.prefixes.known(prompt) {
            return self.batch.copy(from, slot, len);
        }
        let pieces = self.prefixes.find(prompt, own)?;
        pieces.iter().try_for_each(|piece| self.batch.copy_in(slot, piece))
    }

    /// Forgets the sequences that were over longest ago, for all to hold in memory.
    fn make_room(&mut self) {
        while (0..self.slots.len()).map(|slot| self.takes(slot)).sum::<usize>() > self.room {
            let over = (0..self.slots.len())
                .filter(|s| self.slots[*s].live.is_none() && !self.batch.held(*s).is_empty());
            let Some(oldest) = over.min_by_key(|slot| self.slots[*slot].used) else { return };
            // The one that just came in is not live yet.
            if self.slots[oldest].used == self.clock {
                return;
            }
            self.batch.clear(oldest);
        }
    }

    /// Runs the model once, for all those it can be of use to.
    pub fn step(&mut self) {
        self.admit();
        for slot in 0..self.slots.len() {
            if self.slots[slot].live.as_ref().is_some_and(|live| live.job.is_cancelled()) {
                self.leave(slot, Ok(Finish::Cancelled));
            }
        }
        let writing: usize =
            self.lives().filter(|live| live.read.is_some()).map(|live| live.next.len()).sum();
        let mut left = if writing > 0 { self.share } else { self.model.chunk };
        // Prompts in the order they came, then guesses, which cost less the more tokens there are.
        let mut order: Vec<usize> =
            (0..self.slots.len()).filter(|s| self.slots[*s].live.is_some()).collect();
        order.sort_by_key(|slot| self.slots[*slot].used);
        let mut takes = vec![0; self.slots.len()];
        for slot in &order {
            let live = self.slots[*slot].live.as_ref().expect("Live");
            takes[*slot] = live.next.len();
            if live.read.is_none() {
                takes[*slot] = live.next.len().min(left);
                left -= takes[*slot];
            }
        }
        let mut count: usize = takes.iter().sum();
        for slot in &order {
            let live = self.slots[*slot].live.as_mut().expect("Live");
            live.guessed = 0;
            if live.read.is_some() {
                let guess = live.writer.guess(count);
                live.guessed = guess.len();
                live.next.extend(guess);
                count += live.guessed;
                takes[*slot] += live.guessed;
            }
        }
        order.retain(|slot| takes[*slot] > 0);
        if order.is_empty() {
            return;
        }
        let turns = order.iter().map(|slot| {
            let live = self.slots[*slot].live.as_ref().expect("Live");
            let ends = takes[*slot] == live.next.len();
            let scored = match live.job.score_from {
                Some(from) => {
                    let known = self.batch.held(*slot).len();
                    (known + takes[*slot]).saturating_sub(known.max(from - 1))
                }
                None if ends => live.guessed + 1,
                None => 0,
            };
            Turn { slot: *slot, tokens: &live.next[..takes[*slot]], scored }
        });
        match self.batch.run(&turns.collect::<Vec<_>>()) {
            Ok(scores) => {
                for (slot, scores) in order.into_iter().zip(scores) {
                    self.read(slot, takes[slot], scores);
                }
            }
            Err(e) => {
                let e = format!("{e:#}");
                order.into_iter().for_each(|slot| self.leave(slot, Err(anyhow!(e.clone()))));
            }
        }
    }

    /// Goes on with a sequence whose `ran` next tokens went through the model.
    fn read(&mut self, slot: usize, ran: usize, scores: Vec<Scores>) {
        let Some(live) = &mut self.slots[slot].live else { return };
        live.next.drain(..ran);
        if scores.is_empty() {
            return;
        }
        if live.job.score_from.is_some() {
            // The first scores are those of what follows the token at `first`.
            let first = self.batch.held(slot).len() - scores.len();
            let after = live.job.prompt[first + 1..].iter();
            live.logprobs.extend(after.zip(&scores).map(|(token, s)| logprob(s, *token)));
            if live.next.is_empty() {
                let logprobs = std::mem::take(&mut live.logprobs);
                let _ = live.job.events.send(Event::Scored(logprobs));
                self.leave(slot, Ok(Finish::Stop));
            }
            return;
        }
        live.read.get_or_insert_with(Instant::now);
        let events = &live.job.events;
        let on_text =
            |text: &str, tokens: usize| events.send(Event::Text(text.to_string(), tokens)).is_ok();
        match live.writer.read(scores, on_text) {
            Ok((right, next)) => {
                let known = self.batch.held(slot).len() - live.guessed;
                self.batch.truncate(slot, known + right);
                match next {
                    Next::Run(tokens) => live.next = tokens,
                    Next::End(finish) => self.leave(slot, Ok(finish)),
                }
            }
            Err(e) => self.leave(slot, Err(e)),
        }
    }

    /// Tells the caller how it ended, and keeps what the model saw for the next prompts.
    fn leave(&mut self, slot: usize, end: Result<Finish>) {
        let Some(Live { job, writer, reused, read, .. }) = self.slots[slot].live.take() else {
            return;
        };
        let good = end.is_ok();
        let answer = end.map(|finish| Answer {
            text: writer.text,
            tokens: writer.tokens,
            finish,
            stats: Stats {
                prompt: job.prompt.len(),
                reused,
                guessed: writer.guessed,
                right: writer.right,
                reading: read.map_or_else(|| job.start.elapsed(), |read| read - job.start),
                writing: read.map_or(Duration::ZERO, |read| read.elapsed()),
            },
        });
        // Nobody may be there to hear it.
        let _ = job.events.send(Event::End(answer));
        let batch = &mut self.batch;
        let tokens = batch.held(slot).to_vec();
        let kept = good.then(|| self.prefixes.insert(&tokens, |range| batch.copy_out(slot, range)));
        if !matches!(kept, Some(Ok(()))) {
            batch.clear(slot);
        }
    }
}
