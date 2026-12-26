//! With a real model: `TRACT_LLM_MODEL` says where it is, in GGUF or in the NNEF of tract, and
//! `TRACT_LLM_TOKENIZER` its `tokenizer.json` for the latter. Without a model these tests are
//! skipped, and say so.

use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use serde_json::{Value, json};
use tract_llm::{Answer, Engine, Finish, Grammar, Limits, Model, Options, Request, Sampling};

fn model() -> Option<Arc<Model>> {
    static MODEL: OnceLock<Option<Arc<Model>>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let [model, tokenizer] =
                ["TRACT_LLM_MODEL", "TRACT_LLM_TOKENIZER"].map(std::env::var_os);
            let Some(model) = model else {
                eprintln!("SKIPPED: no TRACT_LLM_MODEL");
                return None;
            };
            let options = Options::default();
            let model = match tokenizer {
                Some(tokenizer) => Model::load(model, tokenizer, &options),
                None => Model::load_gguf(model, &options),
            };
            Some(model.unwrap())
        })
        .clone()
}

fn turn(system: &str, user: &str) -> String {
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

fn ask(engine: &Engine, prompt: &str, max_tokens: usize, grammar: Option<Grammar>) -> Answer {
    let request = Request { max_tokens, grammar, ..Request::new(prompt) };
    let mut streamed = String::new();
    let answer = engine
        .generate(&request, |text| {
            streamed += text;
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(streamed, answer.text);
    answer
}

const SYSTEM: &str = "You are the guide of a small museum of clocks in Besançon. Answer in one \
                      short sentence, and never speak of the opening hours.";

/// What a prompt shares with one before is not run again, and changes nothing to the answer.
#[test]
fn known_starts_are_reused_and_change_nothing() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model.clone()).unwrap();
    let a = turn(SYSTEM, "What is the oldest clock here made of?");
    let b = turn(SYSTEM, "Which town are we in?");
    let first = ask(&engine, &a, 24, None);
    assert_eq!(first.stats.reused, 0);
    let second = ask(&engine, &b, 24, None);
    assert!(second.stats.reused > 25, "{:?}", second.stats);
    assert!(second.text.contains("Besan"), "{}", second.text);
    // Out of the tree this time: the session holds `b`.
    let again = ask(&engine, &a, 24, None);
    assert_eq!(again.stats.reused, again.stats.prompt - 1);
    assert_eq!(again.text, first.text);
    let alone = ask(
        &Engine::with_limits(model, &Limits { prefixes: 0, ..Default::default() }).unwrap(),
        &b,
        24,
        None,
    );
    assert_eq!(alone.stats.reused, 0);
    assert_eq!(alone.text, second.text);
}

#[test]
fn json_follows_its_schema() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model).unwrap();
    let schema = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string", "maxLength": 20},
            "country": {"enum": ["France", "Spain", "Italy"]},
            "population_in_millions": {"type": "number"},
            "rivers": {"type": "array", "items": {"type": "string", "maxLength": 20}, "maxItems": 2}
        },
        "required": ["city", "country", "population_in_millions", "rivers"],
        "additionalProperties": false
    });
    let prompt = turn("You extract data.", "Tell me about Paris.");
    let answer = ask(&engine, &prompt, 200, Some(Grammar::JsonSchema(schema)));
    assert_eq!(answer.finish, Finish::Stop, "{}", answer.text);
    let value: Value = serde_json::from_str(&answer.text).unwrap();
    let keys: Vec<&String> = value.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["city", "country", "population_in_millions", "rivers"]);
    assert_eq!((&value["city"], &value["country"]), (&json!("Paris"), &json!("France")));
    assert!(value["population_in_millions"].is_number());
    assert!(value["rivers"].as_array().unwrap().len() <= 2);
}

#[test]
fn regular_expressions_hold_and_bad_grammars_are_refused() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model).unwrap();
    let prompt = turn("Answer.", "When did the French Revolution begin?");
    let answer = ask(&engine, &prompt, 20, Some(Grammar::Regex("[0-9]{4}".into())));
    assert_eq!((answer.text.as_str(), answer.finish), ("1789", Finish::Stop));
    let bad = Grammar::JsonSchema(json!({"type": "no such type"}));
    let request = Request { grammar: Some(bad), ..Request::new(prompt.clone()) };
    assert!(engine.generate(&request, |_| ControlFlow::Continue(())).is_err());
    // The engine still answers after that.
    assert!(!ask(&engine, &prompt, 5, None).text.is_empty());
}

#[test]
fn answers_stop_when_told_to() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model).unwrap();
    let prompt = turn("Answer.", "Count from 1 to 100.");
    let request = Request::new(prompt.clone());
    let answer = engine.generate(&request, |_| ControlFlow::Break(())).unwrap();
    assert_eq!((answer.finish, answer.tokens.len()), (Finish::Cancelled, 1));
    // Not at the end of the hundreds of tokens it would have.
    assert!(answer.stats.writing.as_secs_f32() < 2., "{:?}", answer.stats);
    let answer = ask(&engine, &prompt, 7, None);
    assert_eq!((answer.finish, answer.tokens.len()), (Finish::Length, 7));
}

/// Guessing changes the time an answer takes, and nothing else: neither the tokens, best or drawn,
/// nor the form, nor what is kept for the next request.
#[test]
fn guesses_change_nothing_to_the_answers() {
    let Some(model) = model() else { return };
    let text = "The clock of the cathedral has seventy dials and thirty thousand parts. It was built \
                between 1858 and 1860 by Auguste-Lucien Vérité, and shows the hour in sixteen \
                places around the world, the tides in eight ports of France, and the eclipses.";
    let prompt = turn("You repeat what you are given, word for word.", text);
    let drawn = Sampling { temperature: 0.7, top_p: 0.9, seed: 7, ..Default::default() };
    let names = json!({"type": "array", "items": {"enum": ["clock", "cathedral", "tides"]},
                       "minItems": 6, "maxItems": 6});
    for (sampling, grammar) in [
        (Sampling::default(), None),
        (drawn, None),
        (Sampling::default(), Some(Grammar::JsonSchema(names))),
    ] {
        let answer = |guesses: usize, max_tokens: usize| {
            let engine = Engine::new(model.clone()).unwrap();
            let (sampling, grammar) = (sampling.clone(), grammar.clone());
            let request =
                Request { guesses, max_tokens, sampling, grammar, ..Request::new(prompt.clone()) };
            let first = engine.generate(&request, |_| ControlFlow::Continue(())).unwrap();
            // The keys and values of wrong guesses are gone.
            let again = engine.generate(&request, |_| ControlFlow::Continue(())).unwrap();
            assert_eq!(again.tokens, first.tokens);
            first
        };
        for max_tokens in [100, 41] {
            let (alone, guessed) = (answer(0, max_tokens), answer(31, max_tokens));
            assert_eq!(guessed.tokens, alone.tokens);
            assert_eq!((guessed.finish, alone.stats.guessed), (alone.finish, 0));
            assert!(guessed.stats.right <= guessed.stats.guessed);
            assert!(grammar.is_some() || guessed.stats.right > 10, "{:?}", guessed.stats);
        }
    }
}

/// Requests that go through the model together get what each gets alone, whatever the length of
/// their prompts, their form, and when they come.
#[test]
fn requests_together_get_what_each_gets_alone() {
    let Some(model) = model() else { return };
    assert!(model.shares());
    let clocks = "The clock has seventy dials and thirty thousand parts. ".repeat(12);
    let year = Grammar::Regex("[0-9]{4}".into());
    let drawn = Sampling { temperature: 0.7, top_p: 0.9, seed: 7, ..Default::default() };
    let base = |prompt: String, max_tokens| Request { max_tokens, ..Request::new(prompt) };
    let requests = [
        base(turn("You repeat what you are given, word for word.", &clocks), 40),
        base(turn(SYSTEM, "Which town are we in?"), 24),
        Request {
            grammar: Some(year),
            ..base(turn("Answer.", "When did the French Revolution begin?"), 20)
        },
        Request { sampling: drawn, ..base(turn(SYSTEM, "What is a pendulum?"), 24) },
        base(turn("Answer.", "Count from 1 to 100."), 7),
    ];
    let end = |_: &str| ControlFlow::Continue(());
    let none = Limits { prefixes: 0, ..Default::default() };
    let alone: Vec<Answer> = requests
        .iter()
        .map(|r| {
            let engine = Engine::with_limits(model.clone(), &none).unwrap();
            engine.generate(r, end).unwrap()
        })
        .collect();
    // Room for all, for some, and for nearly no keys and values.
    for limits in [
        Limits::default(),
        Limits { sequences: 2, share: 7, ..none.clone() },
        Limits { caches: 1, ..none },
    ] {
        let engine = Engine::with_limits(model.clone(), &limits).unwrap();
        for _ in 0..2 {
            std::thread::scope(|scope| {
                let running: Vec<_> = requests
                    .iter()
                    .map(|r| {
                        std::thread::sleep(std::time::Duration::from_millis(40));
                        scope.spawn(|| engine.generate(r, end).unwrap())
                    })
                    .collect();
                for (running, alone) in running.into_iter().zip(&alone) {
                    let together = running.join().unwrap();
                    assert_eq!(together.text, alone.text, "{limits:?}");
                    assert_eq!((&together.tokens, together.finish), (&alone.tokens, alone.finish));
                }
            });
        }
    }
}

/// Requests that come together with the same start read it once, those that come while it is being
/// read included: it takes several turns.
#[test]
fn starts_shared_by_requests_at_once_are_read_once() {
    let Some(model) = model() else { return };
    let system = format!("{SYSTEM} {}", "The clock has seventy dials. ".repeat(130));
    let engine = Engine::with_limits(model, &Limits { prefixes: 0, ..Default::default() }).unwrap();
    let ask = |question: &str| ask(&engine, &turn(&system, question), 12, None);
    let answers: Vec<Answer> = std::thread::scope(|scope| {
        let questions = ["Which town are we in?", "What is a dial?", "How many dials?"];
        let running = questions.map(|q| scope.spawn(move || ask(q)));
        running.into_iter().map(|r| r.join().unwrap()).collect()
    });
    let read: usize = answers.iter().map(|a| a.stats.prompt - a.stats.reused).sum();
    let prompt = answers[0].stats.prompt;
    assert!(prompt > 600 && read < prompt + 60, "{read} tokens read, prompts of {prompt}");
}

/// A caller that leaves, or fails, is not waited for, and the others get their answers.
#[test]
fn a_caller_that_fails_leaves_the_others_alone() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model).unwrap();
    let prompt = turn("Answer.", "Count from 1 to 100.");
    let short = turn("Answer.", "Count from 1 to 5.");
    let alone = ask(&engine, &short, 12, None);
    std::thread::scope(|scope| {
        let fails = scope.spawn(|| engine.generate(&Request::new(&*prompt), |_| panic!("Gone")));
        let other = ask(&engine, &short, 12, None);
        assert_eq!((other.finish, other.text), (alone.finish, alone.text));
        assert!(fails.join().is_err());
    });
    let start = std::time::Instant::now();
    ask(&engine, &prompt, 1, None);
    assert!(start.elapsed().as_secs() < 5);
}
