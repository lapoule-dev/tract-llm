//! Answers held to a form: before each token, those that would leave it are forbidden.
//!
//! The work is that of `llguidance`, which vLLM, SGLang and llama.cpp can use as well. The form may
//! start late: after a reasoning, or at a tag that the model writes in a free text.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail, ensure};
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use llguidance::toktrie::{TokEnv, TokTrie};
use llguidance::{Matcher, ParserFactory};
use serde_json::{Value, json};
use tokenizers::Tokenizer;
use toktrie_hf_tokenizers::ByteTokenizer;

/// The form of an answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Grammar {
    /// A JSON value that this schema takes.
    JsonSchema(Value),
    /// A regular expression that matches the whole answer.
    Regex(String),
    /// A grammar in the variant of Lark that `llguidance` documents.
    Lark(String),
    /// This very text. The names of special tokens in it stand for these tokens.
    Text(String),
    /// These, one after the other.
    Sequence(Vec<Grammar>),
    /// Any one of these.
    Any(Vec<Grammar>),
    /// From `min` to `max` of these, with a text in between.
    List { item: Box<Grammar>, separator: String, min: usize, max: Option<usize> },
    /// A free text, some parts of which are held to a form. Within no other grammar.
    Tagged(Tagged),
}

/// A free text where some words start a form: a call to a tool, say.
#[derive(Clone, Debug, PartialEq)]
pub struct Tagged {
    pub tags: Vec<Tag>,
    /// What the model writes to start a tag: each is the start of the `begin` of one at least.
    pub triggers: Vec<String>,
    /// Start with a tag rather than with a free text.
    pub required: bool,
    /// Whether anything may follow the first tag.
    pub many: bool,
    /// Look for triggers at the start of the answer only.
    pub at_start: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tag {
    pub begin: String,
    pub content: Grammar,
    pub end: String,
}

impl Grammar {
    /// Any JSON object.
    pub fn json_object() -> Grammar {
        Grammar::JsonSchema(json!({"type": "object"}))
    }

    fn compile(&self, trie: &TokTrie) -> Result<TopLevelGrammar> {
        if let Some(whole) = self.whole() {
            return Ok(TopLevelGrammar::from_grammar(whole));
        }
        let mut parts = vec![GrammarWithLexer::default()];
        let mut start = "start: ".to_string();
        self.write(trie, &mut start, &mut parts)?;
        parts[0].lark_grammar = Some(start);
        Ok(TopLevelGrammar { grammars: parts, max_tokens: None })
    }

    /// Those that `llguidance` takes as they are.
    fn whole(&self) -> Option<GrammarWithLexer> {
        Some(match self {
            Grammar::JsonSchema(schema) => GrammarWithLexer::from_json_schema(spaced(schema)),
            Grammar::Regex(regex) => GrammarWithLexer::from_regex(regex),
            Grammar::Lark(grammar) => GrammarWithLexer::from_lark(grammar.clone()),
            _ => return None,
        })
    }

    /// Writes a rule of Lark, and the grammars it names.
    fn write(
        &self,
        trie: &TokTrie,
        rule: &mut String,
        parts: &mut Vec<GrammarWithLexer>,
    ) -> Result<()> {
        if let Some(mut whole) = self.whole() {
            let name = format!("part{}", parts.len());
            *rule += &format!("@{name} ");
            whole.name = Some(name);
            parts.push(whole);
            return Ok(());
        }
        match self {
            Grammar::Text(text) => *rule += &literal(text, trie)?,
            Grammar::Sequence(all) if all.is_empty() => *rule += "\"\" ",
            Grammar::Sequence(all) => {
                for one in all {
                    one.write(trie, rule, parts)?;
                }
            }
            Grammar::Any(all) => {
                ensure!(!all.is_empty(), "A choice among nothing");
                for (ix, one) in all.iter().enumerate() {
                    *rule += if ix == 0 { "(" } else { "| " };
                    one.write(trie, rule, parts)?;
                }
                *rule += ") ";
            }
            Grammar::List { max: Some(0), .. } => *rule += "\"\" ",
            Grammar::List { item, separator, min, max } => {
                ensure!(max.is_none_or(|max| *min <= max), "At least {min} and at most {max:?}");
                *rule += "(";
                item.write(trie, rule, parts)?;
                if *max != Some(1) {
                    *rule += "(";
                    *rule += &literal(separator, trie)?;
                    item.write(trie, rule, parts)?;
                    let max = max.map_or(String::new(), |max| (max - 1).to_string());
                    *rule += &format!("){{{},{max}}}", min.max(&1) - 1);
                }
                *rule += if *min == 0 { ")? " } else { ") " };
            }
            _ => bail!("A free text within another grammar"),
        }
        Ok(())
    }
}

/// Free to, a small model may write spaces for ever. With no space at all, it has to go on from
/// tokens it seldom saw, and says anything: this is the usual form.
fn spaced(schema: &Value) -> Value {
    let mut schema = schema.clone();
    if let Some(schema) = schema.as_object_mut() {
        let options = schema.entry("x-guidance").or_insert_with(|| json!({}));
        if let Some(options) = options.as_object_mut() {
            for (name, value) in [
                ("whitespace_flexible", json!(false)),
                ("item_separator", json!(", ")),
                ("key_separator", json!(": ")),
            ] {
                options.entry(name).or_insert(value);
            }
        }
    }
    schema
}

/// A text in Lark, with special tokens by number: no other tokens can write them.
fn literal(text: &str, trie: &TokTrie) -> Result<String> {
    let mut specials: Vec<(String, u32)> =
        trie.get_special_tokens().into_iter().map(|t| (trie.decode_str(&[t]), t)).collect();
    // The longest first, for none to hide another.
    specials.sort_by_key(|(name, _)| std::cmp::Reverse(name.len()));
    let (mut rule, mut left) = (String::new(), text);
    while !left.is_empty() {
        let next = specials.iter().filter(|(name, _)| !name.is_empty());
        let next = next.filter_map(|(name, token)| Some((left.find(name)?, name, token)));
        let next = next.min_by_key(|(at, name, _)| (*at, std::cmp::Reverse(name.len())));
        let end = next.map_or(left.len(), |(at, ..)| at);
        if end > 0 {
            rule += &format!("{} ", serde_json::to_string(&left[..end])?);
        }
        left = &left[end..];
        if let Some((_, name, token)) = next {
            rule += &format!("<[{token}]> ");
            left = &left[name.len()..];
        }
    }
    Ok(if rule.is_empty() { "\"\" ".into() } else { rule })
}

#[path = "forms.rs"]
mod forms;

/// What a model needs to hold answers to a form: made once, as it goes over the whole vocabulary.
pub(crate) struct Parsers {
    factory: ParserFactory,
    ends: Arc<[u32]>,
    /// The token that opens a reasoning, if the model has one.
    think: Option<u32>,
    /// The last grammars, compiled, the latest at the end.
    known: Mutex<Vec<(Grammar, Form)>>,
}

/// How many compiled grammars are kept.
const KNOWN: usize = 64;

impl Parsers {
    pub fn new(tokenizer: &Tokenizer, ends: &[u32], vocabulary: usize) -> Result<Parsers> {
        let mut bytes = ByteTokenizer::from_tokenizer(tokenizer.clone())?;
        if !ends.is_empty() {
            bytes.set_eos_tokens(ends);
        }
        let mut factory = ParserFactory::new_simple(&bytes.into_tok_env(Some(vocabulary))?)?;
        factory.quiet();
        let think = tokenizer.token_to_id(THINK);
        Ok(Parsers { factory, ends: ends.into(), think, known: Default::default() })
    }

    /// Follows the answer to a prompt. With `think`, the grammar holds what comes after the
    /// reasoning, which the prompt may have opened.
    pub fn guide(&self, grammar: &Grammar, think: bool, prompt: &str) -> Result<Guide> {
        let form = self.form(grammar)?;
        let (tokens, ends) = (self.factory.tok_env().clone(), self.ends.clone());
        let mut guide = Guide { tokens, ends, form, at: At::Over };
        guide.at = match self.think {
            _ if think && prompt.trim_end().ends_with(THINK) => At::Reasoning(vec![]),
            Some(token) if think => At::Opening(token),
            _ => guide.start(),
        };
        Ok(guide)
    }

    fn matcher(&self, grammar: &Grammar) -> Result<Matcher> {
        let grammar = grammar.compile(self.factory.tok_env().tok_trie())?;
        let matcher = Matcher::new(Ok(self.factory.create_parser(grammar)?));
        matcher.get_error().map_or(Ok(matcher), |e| Err(anyhow!(e)))
    }

    fn form(&self, grammar: &Grammar) -> Result<Form> {
        let lock = || self.known.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut known = lock();
            if let Some(ix) = known.iter().position(|(g, _)| g == grammar) {
                let last = known.remove(ix);
                known.push(last);
                return Ok(known[known.len() - 1].1.clone());
            }
        }
        // The others do not wait for this one.
        let form = self.compile(grammar)?;
        let mut known = lock();
        if known.len() == KNOWN {
            known.remove(0);
        }
        known.push((grammar.clone(), form.clone()));
        Ok(form)
    }

    fn compile(&self, grammar: &Grammar) -> Result<Form> {
        let Grammar::Tagged(tagged) = grammar else {
            return Ok(Form::Whole(self.matcher(grammar)?));
        };
        ensure!(!tagged.triggers.is_empty() || tagged.required, "No trigger for the tags");
        let after = |trigger: &str| -> Result<Matcher> {
            let tags = tagged.tags.iter().filter_map(|tag| {
                let begin = Grammar::Text(tag.begin.strip_prefix(trigger)?.to_string());
                let end = Grammar::Text(tag.end.clone());
                Some(Grammar::Sequence(vec![begin, tag.content.clone(), end]))
            });
            let tags: Vec<Grammar> = tags.collect();
            ensure!(!tags.is_empty(), "No tag starts with \"{trigger}\"");
            self.matcher(&Grammar::Any(tags))
        };
        let triggers = tagged.triggers.iter().map(|trigger| {
            ensure!(!trigger.is_empty(), "An empty trigger");
            Ok((trigger.clone().into_bytes(), after(trigger)?))
        });
        Ok(Form::Tagged {
            triggers: triggers.collect::<Result<Vec<_>>>()?.into(),
            first: tagged.required.then(|| after("")).transpose()?,
            many: tagged.many,
            at_start: tagged.at_start,
        })
    }
}

/// A grammar, compiled.
#[derive(Clone)]
enum Form {
    Whole(Matcher),
    Tagged {
        /// What may follow each trigger.
        triggers: Arc<[(Vec<u8>, Matcher)]>,
        first: Option<Matcher>,
        many: bool,
        at_start: bool,
    },
}

/// Where an answer is in its grammar.
pub(crate) struct Guide {
    tokens: TokEnv,
    ends: Arc<[u32]>,
    form: Form,
    at: At,
}

enum At {
    /// The model may reason, or go straight to its answer.
    Opening(u32),
    /// With the end of what was written.
    Reasoning(Vec<u8>),
    /// In a free text, with the end of it.
    Free(Vec<u8>),
    /// In a free text up to the end.
    Loose,
    Held(Box<Matcher>),
    Over,
}

pub(crate) const THINK: &str = "<think>";
pub(crate) const THOUGHT: &str = "</think>";

impl Guide {
    /// Where the grammar starts.
    fn start(&self) -> At {
        match &self.form {
            Form::Whole(matcher) => At::Held(Box::new(matcher.clone())),
            Form::Tagged { first: Some(matcher), .. } => At::Held(Box::new(matcher.clone())),
            Form::Tagged { .. } => At::Free(vec![]),
        }
    }

    /// Leaves the scores of the tokens that may come next only.
    pub fn mask(&mut self, scores: &mut [f32]) -> Result<()> {
        let mut also = None;
        if let At::Opening(think) = self.at {
            match self.start() {
                At::Held(matcher) => also = Some((think, matcher)),
                _ => return Ok(()),
            }
        }
        let (matcher, think) = match (&mut self.at, &mut also) {
            (_, Some((think, matcher))) => (matcher, Some(*think)),
            (At::Held(matcher), _) => (matcher, None),
            (At::Reasoning(_), _) => {
                // An answer has to follow.
                for end in self.ends.iter() {
                    if let Some(score) = scores.get_mut(*end as usize) {
                        *score = f32::NEG_INFINITY;
                    }
                }
                return Ok(());
            }
            _ => return Ok(()),
        };
        let mask = matcher.compute_mask_or_eos().context("Following the grammar")?;
        for (token, score) in scores.iter_mut().enumerate() {
            if (token >= mask.len() || !mask.get(token)) && Some(token as u32) != think {
                *score = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    /// Goes past a token. Returns those that can only follow, which the model has no say in.
    pub fn accept(&mut self, token: u32) -> Result<Vec<u32>> {
        if let At::Opening(think) = self.at {
            self.at = if token == think { At::Reasoning(vec![]) } else { self.start() };
            if token == think {
                return Ok(vec![]);
            }
        }
        let mut forced = vec![];
        let bytes = self.tokens.tok_trie().decode(&[token]);
        match &mut self.at {
            At::Held(matcher) => matcher.consume_token(token)?,
            At::Reasoning(seen) => {
                seen.extend(bytes);
                if find(seen, THOUGHT.as_bytes()).is_none() {
                    keep_end(seen, THOUGHT.len());
                    return Ok(vec![]);
                }
                self.at = self.start();
                if matches!(self.at, At::Held(_)) {
                    // What models were taught to write there, and grammars do not know of.
                    forced = self.tokens.tokenize("\n\n");
                }
            }
            At::Free(seen) => {
                seen.extend(bytes);
                self.look_for_a_tag();
            }
            _ => (),
        }
        self.follow(&mut forced)?;
        Ok(forced)
    }

    /// Adds the tokens that can only follow, and tells whether a tag is over.
    fn follow(&mut self, forced: &mut Vec<u32>) -> Result<()> {
        let At::Held(matcher) = &mut self.at else { return Ok(()) };
        if !matcher.is_stopped() {
            let next = matcher.compute_ff_tokens();
            matcher.consume_tokens(&next)?;
            forced.extend(next);
        }
        if matcher.is_stopped() {
            if let Some(e) = matcher.get_error() {
                bail!(e);
            }
            self.at = match &self.form {
                Form::Tagged { many: true, at_start: false, triggers, .. }
                    if !triggers.is_empty() =>
                {
                    At::Free(vec![])
                }
                _ => At::Over,
            };
        }
        Ok(())
    }

    fn look_for_a_tag(&mut self) {
        let Form::Tagged { triggers, at_start, .. } = &self.form else { return };
        let At::Free(seen) = &mut self.at else { return };
        if *at_start {
            let spaces = seen.iter().take_while(|b| b.is_ascii_whitespace()).count();
            seen.drain(..spaces);
        }
        loop {
            // The one that starts first, and says the most.
            let found = triggers.iter().filter_map(|(trigger, matcher)| {
                Some((find(seen, trigger)?, std::cmp::Reverse(trigger.len()), matcher))
            });
            let found = found.min_by_key(|(at, len, _)| (*at, *len));
            let Some((at, len, matcher)) = found.filter(|f| !*at_start || f.0 == 0) else { break };
            let mut matcher = matcher.clone();
            let after = &seen[at + len.0..];
            // The token that ends the trigger may go further.
            let more = self.tokens.tok_trie().greedy_tokenize(after);
            if matcher.try_consume_tokens(&more).is_ok_and(|n| n == more.len()) {
                self.at = At::Held(Box::new(matcher));
                return;
            }
            // No tag after all.
            seen.drain(..at + 1);
        }
        if *at_start {
            let may_be = |trigger: &[u8]| trigger.starts_with(seen);
            if !triggers.iter().any(|(trigger, _)| may_be(trigger)) {
                self.at = At::Loose;
            }
        } else {
            keep_end(seen, triggers.iter().map(|(t, _)| t.len()).max().unwrap_or(0));
        }
    }

    /// Whether nothing can be added.
    pub fn is_over(&self) -> bool {
        matches!(self.at, At::Over)
    }
}

fn find(text: &[u8], word: &[u8]) -> Option<usize> {
    text.windows(word.len()).position(|w| w == word)
}

/// Drops what cannot be the start of a word of `len` bytes.
fn keep_end(text: &mut Vec<u8>, len: usize) {
    text.drain(..(text.len() + 1).saturating_sub(len.max(1)));
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const END: &str = "<|end|>";

    /// A token for each byte, some for several, and special ones.
    fn parsers() -> (Tokenizer, Parsers) {
        let printed = |b: u8| match b {
            b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => b as char,
            _ => {
                let shifted = (0..b).filter(|b| !matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..));
                char::from_u32(0x100 + shifted.count() as u32).unwrap()
            }
        };
        let mut vocab: serde_json::Map<String, Value> =
            (0..=255u8).map(|b| (printed(b).to_string(), json!(b))).collect();
        for (ix, word) in ["ok", "=[", "[["].into_iter().enumerate() {
            vocab.insert(word.into(), json!(256 + ix));
        }
        let added = [END, THINK, THOUGHT, "<call>", "</call>", "<fn"];
        let added: Vec<Value> = added
            .iter()
            .enumerate()
            .map(|(ix, name)| {
                json!({"id": 259 + ix, "content": name, "special": true, "single_word": false,
                       "lstrip": false, "rstrip": false, "normalized": false})
            })
            .collect();
        let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                           "use_regex": false});
        let tokenizer = json!({
            "version": "1.0", "added_tokens": added, "normalizer": null, "pre_tokenizer": bytes,
            "post_processor": null, "decoder": bytes, "truncation": null, "padding": null,
            "model": {"type": "BPE", "vocab": vocab, "merges": ["o k", "= [", "[ ["]},
        });
        let tokenizer = Tokenizer::from_bytes(tokenizer.to_string()).unwrap();
        let ends = [tokenizer.token_to_id(END).unwrap()];
        let parsers = Parsers::new(&tokenizer, &ends, 265).unwrap();
        (tokenizer, parsers)
    }

    pub struct Told(Tokenizer, Guide);

    impl Told {
        pub fn new(grammar: &Grammar, think: bool, prompt: &str) -> Told {
            let (tokenizer, parsers) = parsers();
            Told(tokenizer, parsers.guide(grammar, think, prompt).unwrap())
        }

        fn may(&mut self, token: &str) -> bool {
            let token = self.0.encode_fast(token, false).unwrap().get_ids()[0];
            let mut scores = vec![0.; 265];
            self.1.mask(&mut scores).unwrap();
            scores[token as usize] == 0.
        }

        /// Whether a text is allowed, byte after byte or in the tokens that are forced, and may
        /// end there.
        pub fn takes(&mut self, text: &str) -> bool {
            let mut left = text.as_bytes();
            while let Some(byte) = left.first() {
                if self.1.is_over() {
                    return false;
                }
                let one = [*byte];
                let trie = self.1.tokens.tok_trie();
                let token = trie.token_id(&one).unwrap();
                let mut scores = vec![0.; 265];
                self.1.mask(&mut scores).unwrap();
                if scores[token as usize] != 0. {
                    return false;
                }
                let forced = self.1.accept(token).unwrap();
                let forced = self.1.tokens.tok_trie().decode(&forced);
                let Some(after) = left[1..].strip_prefix(&*forced) else { return false };
                left = after;
            }
            self.1.is_over() || self.may(END)
        }

        /// Writes a text, all of which has to be allowed, and gives what is forced after it.
        fn write(&mut self, text: &str) -> String {
            let tokens = self.0.encode_fast(text, false).unwrap().get_ids().to_vec();
            let mut forced = String::new();
            for token in tokens {
                assert_eq!(forced, "", "Before the end of {text}");
                let mut scores = vec![0.; 265];
                self.1.mask(&mut scores).unwrap();
                assert_eq!(scores[token as usize], 0., "{token} in {text}");
                let next = self.1.accept(token).unwrap();
                forced = self.0.decode(&next, false).unwrap();
            }
            forced
        }
    }

    pub fn text(text: &str) -> Grammar {
        Grammar::Text(text.into())
    }

    #[test]
    fn grammars_put_together() {
        let any = Grammar::Any(vec![Grammar::Regex("[0-9]{2}".into()), text("<call>no")]);
        let list = |min, max| {
            let (item, separator) = (Box::new(any.clone()), ", ".into());
            Grammar::List { item, separator, min, max }
        };
        let none = Grammar::Any(vec![Grammar::Sequence(vec![]), text("!")]);
        let all = Grammar::Sequence(vec![text("[\"a\n"), list(1, None), text("]"), none]);
        let mut told = Told::new(&all, false, "");
        assert_eq!(told.write("["), "\"a\n");
        assert!(told.may("<call>") && !told.may("<") && !told.may("n"));
        told.write("12");
        assert!(told.may(",") && told.may("]") && !told.may("3"));
        assert_eq!(told.write(","), " ");
        assert_eq!(told.write("<call>"), "no");
        told.write("]");
        assert!(told.may("!") && told.may(END) && !told.may("ok"));
        told.write("!");
        assert!(told.1.is_over());
        // As many as said.
        let mut told = Told::new(&list(0, Some(2)), false, "");
        assert!(told.may(END) && told.may("1"));
        told.write("12");
        assert!(told.may(END) && told.may(","));
        told.write(",");
        assert!(!told.may(END));
        told.write("34");
        assert!(told.1.is_over());
        let mut told = Told::new(&list(2, None), false, "");
        assert!(!told.may(END));
        assert_eq!(told.write("12"), ", ");
        let mut told = Told::new(&list(0, Some(0)), false, "");
        assert!(told.may(END) && !told.may("1"));
    }

    fn calls(required: bool, many: bool, at_start: bool) -> Grammar {
        let tag = |name: &str| Tag {
            begin: format!("<call>{name}="),
            content: Grammar::JsonSchema(json!({"type": "array", "items": {"type": "integer"}})),
            end: "</call>".into(),
        };
        let triggers = vec!["<call>".to_string()];
        let tags = vec![tag("ok"), tag("ex")];
        Grammar::Tagged(Tagged { tags, triggers, required, many, at_start })
    }

    #[test]
    fn a_tag_holds_what_follows_it() {
        let mut told = Told::new(&calls(false, true, false), false, "");
        assert_eq!(told.write("I say [ <cal> ok."), "");
        assert!(told.may(END));
        told.write("<call>");
        assert!(told.may("ok") && told.may("e") && !told.may("x") && !told.may(END));
        assert_eq!(told.write("ok"), "=[");
        assert_eq!(told.write("12]"), "</call>");
        // Free again, then held again.
        assert!(!told.1.is_over() && told.may(END));
        assert_eq!(told.write(" and <call>e"), "x=[");
        // Only one.
        let mut told = Told::new(&calls(false, false, false), false, "");
        told.write("Well, <call>ok");
        assert_eq!(told.write("]"), "</call>");
        assert!(told.1.is_over());
        // One at least.
        let mut told = Told::new(&calls(true, true, false), false, "");
        assert!(told.may("<call>") && !told.may("I") && !told.may(END));
        told.write("<call>");
        assert_eq!(told.write("e"), "x=[");
        told.write("]");
        assert!(told.may("I"));
    }

    #[test]
    fn at_the_start_only() {
        let mut told = Told::new(&calls(false, false, true), false, "");
        told.write("\n <call>");
        assert!(told.may("e") && !told.may("1"));
        let mut told = Told::new(&calls(false, false, true), false, "");
        told.write("No <call>e");
        assert!(told.may("1"));
    }

    #[test]
    fn a_trigger_may_end_within_a_token() {
        let tag = |begin: &str| Tag {
            begin: begin.into(),
            content: Grammar::Regex("[0-9]".into()),
            end: "]".into(),
        };
        let tagged = |tags: Vec<Tag>| {
            let triggers = vec!["f=".to_string(), "<fn".to_string()];
            let (required, many, at_start) = (false, true, false);
            Grammar::Tagged(Tagged { tags, triggers, required, many, at_start })
        };
        let grammar = tagged(vec![tag("f=[a"), tag("f=[["), tag("<fn x")]);
        let mut told = Told::new(&grammar, false, "");
        // "=[" is one token.
        told.write("f=[");
        assert!(told.may("a") && told.may("[") && !told.may("x"));
        assert_eq!(told.write("a"), "");
        assert_eq!(told.write("4"), "]");
        assert_eq!(told.write("<fn"), " x");
        // What only looks like a tag is a text.
        let mut told = Told::new(&tagged(vec![tag("f=("), tag("<fn(")]), false, "");
        assert_eq!(told.write("f=[xf="), "(");
    }

    #[test]
    fn a_reasoning_comes_first() {
        let number = Grammar::Regex("[0-9]{2}".into());
        let mut told = Told::new(&number, true, "Why?");
        // It may as well not reason.
        assert!(told.may(THINK) && told.may("1") && !told.may("o") && !told.may(END));
        told.write(&format!("{THINK}ok, 1 or <call>"));
        assert!(!told.may(END));
        assert_eq!(told.write(THOUGHT), "\n\n");
        assert!(told.may("1") && !told.may("o") && !told.may(THINK));
        told.write("12");
        assert!(told.1.is_over());
        // Opened by the prompt.
        let mut told = Told::new(&number, true, "Why?<think>\n");
        assert_eq!(told.write(&format!("ok{THOUGHT}")), "\n\n");
        // Not wanted.
        assert!(!Told::new(&number, false, "Why?<think>\n").may("o"));
        // A tag within a reasoning is none.
        let mut told = Told::new(&calls(false, true, false), true, "");
        told.write(&format!("{THINK}<call>x{THOUGHT}<call>"));
        assert!(told.may("e") && !told.may("1"));
        let mut told = Told::new(&calls(false, true, false), true, "");
        told.write("<call>");
        assert!(told.may("e") && !told.may("1"));
    }

    #[test]
    fn grammars_are_kept_and_the_bad_ones_refused() {
        let (_, parsers) = parsers();
        let number = |n: usize| Grammar::Regex(format!("[0-9]{{{n}}}"));
        for n in 2..=KNOWN + 1 {
            // The first is of use all along, but for the last time.
            parsers.guide(&number(1), false, "").unwrap();
            parsers.guide(&number(n), false, "").unwrap();
        }
        let known = parsers.known.lock().unwrap();
        assert_eq!(known.len(), KNOWN);
        assert!(known.iter().any(|(g, _)| *g == number(1)));
        assert!(!known.iter().any(|(g, _)| *g == number(2)));
        drop(known);
        let within = Grammar::Sequence(vec![calls(false, true, false)]);
        let mut astray = calls(false, true, false);
        let Grammar::Tagged(tagged) = &mut astray else { unreachable!() };
        tagged.triggers.push("[".into());
        for bad in [within, astray, Grammar::Any(vec![]), Grammar::Lark("start: (".into())] {
            assert!(parsers.guide(&bad, false, "").is_err(), "{bad:?}");
        }
    }
}
