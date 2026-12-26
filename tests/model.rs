//! With a real model: `TRACT_LLM_MODEL` says where it is, in GGUF or in the NNEF of tract, and
//! `TRACT_LLM_TOKENIZER` its `tokenizer.json` for the latter. Without a model these tests are
//! skipped, and say so.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{Value, json};
use tract_llm::agent::Event;
use tract_llm::choices::Method;
use tract_llm::tools::{Reader, Reply};
use tract_llm::{
    Agent, Answer, ChatTemplate, Engine, Finish, Grammar, Limits, Message, Model, Options, Request,
    Sampling, Session, Tool, Toolbox,
};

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
    // Some families start every text with a token of their own.
    let start = model().filter(|model| model.encode("<s>").unwrap().len() == 1);
    let start = start.map_or("", |_| "<s>");
    format!(
        "{start}<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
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
    let prompt = turn("Answer.", "Write this number and nothing else: 1789");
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
            assert!(grammar.is_some() || guessed.stats.right > 0, "{:?}", guessed.stats);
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

/// A choice reads texts as a session does, whatever they share, and tells the same.
#[test]
fn choices_follow_the_probabilities() {
    let Some(model) = model() else { return };
    let engine = Engine::with_limits(model.clone(), &Limits { share: 7, ..Default::default() });
    let engine = engine.unwrap();
    let prompt = turn("Answer.", &format!("{} Which town is this?", "It is Besançon. ".repeat(12)));
    let texts = ["Paris", "Besançon", "Besançon, in the east of France", "42"];
    for method in [Method::TokenLengthNormalized, Method::GreedyTokenSelection] {
        let decision = engine.choose(&prompt, &texts, method).unwrap();
        assert!([1, 2].contains(&decision.index), "{decision:?}");
        for (text, found) in texts.iter().zip(&decision.logprobs) {
            let start = model.encode(&prompt).unwrap().len();
            let tokens = model.encode(&format!("{prompt}{text}")).unwrap();
            assert_eq!(found.len(), tokens.len() - start);
            let mut session = Session::new(&model).unwrap();
            let scores = session.feed_and_score(&tokens, tokens.len() - start + 1).unwrap();
            for ((scores, token), found) in scores.iter().zip(&tokens[start..]).zip(found) {
                let top = scores.iter().copied().fold(f32::MIN, f32::max);
                let total: f64 = scores.iter().map(|s| ((s - top) as f64).exp()).sum();
                let expected = scores[*token as usize] - top - total.ln() as f32;
                assert!((expected - found).abs() < 1e-3, "{text}: {expected} {found}");
            }
        }
    }
    // The prompt says nothing of 42, and all of Besançon.
    let method = Method::UnconditionalLikelihoodNormalized;
    let decision = engine.choose(&prompt, &["42", "Besançon"], method).unwrap();
    assert_eq!(decision.index, 1, "{decision:?}");
    assert!(engine.choose(&prompt, &[], method).is_err());
    assert!(engine.choose(&prompt, &["a", ""], method).is_err());
    // Nothing is left of it for those that follow.
    assert!(!ask(&engine, &prompt, 5, None).text.is_empty());
}

#[test]
fn a_reasoning_is_free_and_the_answer_is_not() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model).unwrap();
    let prompt = turn("Reason in one short sentence.", "When did the French Revolution begin?");
    let prompt = prompt.strip_suffix("<think>\n\n</think>\n\n").unwrap();
    let year = Some(Grammar::Regex("[0-9]{4}".into()));
    for opened in [false, true] {
        let prompt = format!("{prompt}{}", if opened { "<think>\n" } else { "" });
        let request = Request {
            grammar: year.clone(),
            think: true,
            max_tokens: 600,
            ..Request::new(prompt.clone())
        };
        let answer = engine.generate(&request, |_| ControlFlow::Continue(())).unwrap();
        assert_eq!(answer.finish, Finish::Stop, "{}", answer.text);
        let reply = Reply::read(Reader::new(&prompt, None, &[]), &answer.text);
        assert_eq!(reply.text, "1789");
        assert!(reply.reasoning.len() > 20, "{}", answer.text);
    }
}

fn weather() -> Tool {
    let parameters = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city", "unit"],
    });
    Tool::new("get_weather", "Tells the weather of a city.", parameters)
}

/// The whole way: the model asks for tools, they run, and it answers with what they said.
#[test]
fn tools_are_run_until_there_is_an_answer() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model).unwrap();
    // The templates of these models that are in NNEF are in a file of their own.
    let template = ChatTemplate::guess(engine.model()).unwrap();
    if template.tools.is_none() {
        return eprintln!("SKIPPED: no tools in the template");
    }
    let asked = Arc::new(Mutex::new(vec![]));
    let heard = asked.clone();
    let mut toolbox = Toolbox::default();
    let run = move |arguments: Value| {
        heard.lock().unwrap().push(arguments.clone());
        anyhow::ensure!(arguments["city"] != "Atlantis", "No such city");
        Ok(json!({"sky": "snow", "degrees": -7}).to_string())
    };
    toolbox.add(weather(), run).unwrap();
    assert!(toolbox.add(weather(), |_| Ok(String::new())).is_err());
    let agent = Agent { think: Some(false), ..Agent::new(&engine, &template, &toolbox) };
    let mut messages = vec![Message::new("user", "What is the weather in Oslo, in celsius?")];
    let mut told = Reply::default();
    let reply = agent
        .answer(&mut messages, |event| {
            if let Event::Piece(piece) = event {
                // Calls count from 0 in each answer, and there is one in all here.
                told.add(piece);
            }
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(*asked.lock().unwrap(), [json!({"city": "Oslo", "unit": "celsius"})]);
    assert!(reply.text.contains('7') && reply.text.contains("snow"), "{}", reply.text);
    // The model may speak before it calls.
    assert!(told.text.ends_with(&reply.text), "{}", told.text);
    assert_eq!(told.calls.len(), 1);
    let roles: Vec<&str> = messages.iter().map(|m| &*m.role).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
    assert_eq!(messages[2].tool_call_id.as_ref(), Some(&messages[1].tool_calls[0].id));
    // Refused, it is not run.
    let mut messages = vec![Message::new("user", "What is the weather in Rome, in celsius?")];
    let refuse = |event: Event| match event {
        Event::Call(_) => ControlFlow::Break(()),
        _ => ControlFlow::Continue(()),
    };
    agent.answer(&mut messages, refuse).unwrap();
    assert!(messages[2].content.contains("refused"));
    assert_eq!(asked.lock().unwrap().len(), 1);
    // A tool that fails tells the model why, and the rounds have an end.
    let agent = Agent { rounds: 1, ..agent };
    let mut messages = vec![Message::new("user", "What is the weather in Atlantis, in celsius?")];
    agent.answer(&mut messages, |_| ControlFlow::Continue(())).unwrap();
    assert_eq!(messages[2].content, "Error: No such city");
    assert_eq!(messages.len(), 4);
}
