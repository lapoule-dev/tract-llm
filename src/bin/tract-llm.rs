use std::io::{BufRead, Write, stdin, stdout};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use tract_llm::agent::Event;
use tract_llm::mcp::Server;
use tract_llm::tools::Piece;
use tract_llm::{
    Agent, ChatTemplate, Engine, Limits, Message, Model, Options, Request, Sampling, Toolbox,
};

/// Large language models on tract.
#[derive(Parser)]
struct Command {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Chat in the terminal. `/reset` forgets the conversation, an empty line does nothing.
    Chat {
        #[command(flatten)]
        files: Files,
        /// Let the model reason before it answers.
        #[arg(long)]
        think: bool,
        /// A program that gives tools through the Model Context Protocol, with its arguments,
        /// separated by spaces. May be given several times.
        #[arg(long)]
        mcp: Vec<String>,
        /// Run the tools without asking.
        #[arg(long)]
        yes: bool,
    },
    /// Answer once, and tell how fast.
    Ask {
        #[command(flatten)]
        files: Files,
        prompt: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        /// Tokens guessed ahead at most. 0 writes them one by one.
        #[arg(long, default_value_t = 31)]
        guesses: usize,
    },
    /// Serve a page to chat and the API of OpenAI.
    Serve {
        #[command(flatten)]
        files: Files,
        #[arg(long, default_value = "127.0.0.1:8080")]
        listen: String,
    },
    /// Measure how fast a prompt is read and an answer written.
    Bench {
        #[command(flatten)]
        files: Files,
        /// Tokens to read.
        #[arg(long, default_value_t = 512)]
        read: usize,
        /// Tokens to write.
        #[arg(long, default_value_t = 64)]
        write: usize,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        /// Requests at the same time.
        #[arg(long, default_value_t = 1)]
        requests: usize,
        /// Tell where the time goes, operator by operator, instead.
        #[arg(long)]
        profile: bool,
    },
}

#[derive(Args)]
struct Files {
    /// The model, in GGUF or in the NNEF of tract.
    model: PathBuf,
    /// Its `tokenizer.json`, for NNEF only. A `tokenizer_config.json` next to it gives the chat
    /// template.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// All the cores by default.
    #[arg(long)]
    threads: Option<usize>,
    /// Multiply weights in 4 to 8 bits as floats: slower, and slightly more precise.
    #[arg(long)]
    no_int8: bool,
    /// Memory for the keys and values of past prompts, in MiB.
    #[arg(long, default_value_t = 512)]
    prefix_cache: usize,
    /// Memory for the keys and values of the answers being written, in MiB.
    #[arg(long, default_value_t = 2048)]
    caches: usize,
    /// Answers written at the same time at most.
    #[arg(long, default_value_t = 16)]
    sequences: usize,
}

impl Files {
    fn engine(&self) -> Result<Engine> {
        let start = Instant::now();
        let mut options = Options { int8: !self.no_int8, ..Default::default() };
        options.threads = self.threads.unwrap_or(options.threads);
        let model = match &self.tokenizer {
            Some(tokenizer) => Model::load(&self.model, tokenizer, &options)?,
            None => Model::load_gguf(&self.model, &options)?,
        };
        eprintln!(
            "[loaded in {:.1} s, {} threads]",
            start.elapsed().as_secs_f64(),
            options.threads
        );
        let limits = Limits {
            sequences: self.sequences,
            caches: self.caches << 20,
            prefixes: self.prefix_cache << 20,
            ..Default::default()
        };
        Engine::with_limits(model, &limits)
    }

    fn template(&self, model: &Model) -> Result<ChatTemplate> {
        let config = self.tokenizer.as_ref().map(|t| t.with_file_name("tokenizer_config.json"));
        match config.filter(|config| config.exists()) {
            Some(config) => ChatTemplate::from_config(config),
            None => ChatTemplate::guess(model),
        }
    }
}

fn chat(files: &Files, think: bool, mcp: &[String], yes: bool) -> Result<()> {
    let mut toolbox = Toolbox::default();
    for command in mcp {
        let words: Vec<&str> = command.split_whitespace().collect();
        let (program, arguments) = words.split_first().context("An empty command")?;
        let server = Server::start(program, arguments, Duration::from_secs(60))?;
        let names: Vec<&str> = server.tools.iter().map(|tool| &*tool.name).collect();
        eprintln!("[{program}: {}]", names.join(", "));
        toolbox.add_server(server)?;
    }
    let engine = files.engine()?;
    let template = files.template(engine.model())?;
    let agent = Agent { think: Some(think), ..Agent::new(&engine, &template, &toolbox) };
    let mut messages = vec![];
    loop {
        print!("\n> ");
        stdout().flush()?;
        let mut line = String::new();
        if stdin().lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        match line.trim() {
            "" => continue,
            "/reset" => messages.clear(),
            text => {
                messages.push(Message::new("user", text));
                agent.answer(&mut messages, |event| tell(event, yes))?;
                println!();
            }
        }
    }
}

/// Shows what happens, and asks before a tool runs.
fn tell(event: Event, yes: bool) -> ControlFlow<()> {
    let shown = match event {
        Event::Piece(Piece::Reasoning(text) | Piece::Text(text)) => {
            print!("{text}");
            stdout().flush()
        }
        Event::Piece(_) => Ok(()),
        Event::Call(call) => {
            print!("\n[{} {}]", call.name, call.arguments);
            if yes {
                println!();
                return ControlFlow::Continue(());
            }
            print!(" run it? [y/N] ");
            let mut line = String::new();
            let read = stdout().flush().and_then(|_| stdin().lock().read_line(&mut line));
            let agreed = read.is_ok() && matches!(line.trim(), "y" | "Y" | "yes");
            return if agreed { ControlFlow::Continue(()) } else { ControlFlow::Break(()) };
        }
        Event::Result(_, result) => {
            let start: String = result.chars().take(300).collect();
            println!("[{start}{}]", if start.len() < result.len() { "..." } else { "" });
            Ok(())
        }
    };
    if shown.is_ok() { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
}

fn ask(files: &Files, prompt: &str, max_tokens: usize, guesses: usize) -> Result<()> {
    let engine = files.engine()?;
    let template = files.template(engine.model())?;
    let prompt = template.prompt(&[Message::new("user", prompt)], Some(false))?;
    let request = Request { max_tokens, guesses, ..Request::new(prompt) };
    let answer = engine.generate(&request, |text| {
        print!("{text}");
        ControlFlow::Continue(())
    })?;
    println!();
    let (stats, written) = (&answer.stats, answer.tokens.len());
    eprintln!(
        "[{} tokens read, {:.0}/s; {written} written, {:.1}/s; {} guessed, {} right]",
        stats.prompt,
        stats.prompt as f64 / stats.reading.as_secs_f64(),
        written as f64 / stats.writing.as_secs_f64(),
        stats.guessed,
        stats.right,
    );
    Ok(())
}

fn bench(files: &Files, read: usize, write: usize, runs: usize, requests: usize) -> Result<()> {
    let engine = files.engine()?;
    let model = engine.model();
    ensure!(requests == 1 || model.shares(), "This model takes one request at a time");
    for run in 0..runs {
        let mut session = tract_llm::Session::several(model, requests)?;
        let prompts: Vec<Vec<u32>> = (0..requests)
            .map(|r| {
                (0..read).map(|i| (1000 + 7 * i + 131 * run + 17 * r) as u32 % 50000).collect()
            })
            .collect();
        let mut sampler = tract_llm::sampler::Sampler::new(&Sampling::default());
        let mut next = |scores: &mut Vec<f32>| vec![sampler.sample(scores, &[]).unwrap_or(0)];
        let start = Instant::now();
        let mut tokens = vec![];
        for (ix, prompt) in prompts.iter().enumerate() {
            tokens.push(next(&mut session.feed_one(ix, prompt)?));
        }
        let reading = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for _ in 0..write {
            tokens = session.feed_all(&tokens)?.iter_mut().map(&mut next).collect();
        }
        let writing = start.elapsed().as_secs_f64();
        println!(
            "{requests} at once: read {read}: {:.1} tokens/s, write {write}: {:.1} tokens/s",
            (requests * read) as f64 / reading,
            (requests * write) as f64 / writing
        );
    }
    Ok(())
}

fn profile(files: &Files, read: usize, write: usize, requests: usize) -> Result<()> {
    let engine = files.engine()?;
    let mut session = tract_llm::Session::several(engine.model(), requests)?;
    let prompts: Vec<Vec<u32>> = (0..requests as u32)
        .map(|r| (0..read as u32).map(|i| 1000 + r + 7 * i).collect())
        .collect();
    // Each time from the start, and the best time of each operator.
    let mut reading = session.profile(&prompts)?;
    for _ in 0..4 {
        session.clear();
        for (op, time, _) in session.profile(&prompts)? {
            if let Some(best) = reading.iter_mut().find(|r| r.0 == op) {
                best.1 = best.1.min(time);
            }
        }
    }
    reading.sort_by_key(|r| std::cmp::Reverse(r.1));
    let mut writing: Vec<(String, std::time::Duration, usize)> = vec![];
    for token in 0..write as u32 {
        for (op, time, n) in session.profile(&vec![vec![1000 + token]; requests])? {
            match writing.iter_mut().find(|w| w.0 == op) {
                Some(w) => (w.1, w.2) = (w.1 + time / write as u32, n),
                None => writing.push((op, time / write as u32, n)),
            }
        }
    }
    writing.sort_by_key(|w| std::cmp::Reverse(w.1));
    for (what, times) in [("reading", reading), ("writing one token each", writing)] {
        let total: f64 = times.iter().map(|t| t.1.as_secs_f64()).sum();
        println!("{what}: {:.1} ms", total * 1e3);
        for (op, time, n) in times.iter().take(16) {
            let time = time.as_secs_f64();
            println!("{:9.2} ms {:4.1} % {n:5} x {op}", time * 1e3, time / total * 100.);
        }
    }
    Ok(())
}

fn serve(files: &Files, listen: &str) -> Result<()> {
    let engine = files.engine()?;
    let template = files.template(engine.model())?;
    let name = files.model.file_name().unwrap_or_default().to_string_lossy();
    let name = name.split(".nnef").next().unwrap_or_default().trim_end_matches(".gguf").to_string();
    let router = tract_llm::server::Server::new(engine, template, name).router();
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(listen).await?;
        eprintln!("[http://{}]", listener.local_addr()?);
        Ok(axum::serve(listener, router).await?)
    })
}

fn main() -> Result<()> {
    match Command::parse().action {
        Action::Chat { files, think, mcp, yes } => chat(&files, think, &mcp, yes),
        Action::Ask { files, prompt, max_tokens, guesses } => {
            ask(&files, &prompt, max_tokens, guesses)
        }
        Action::Serve { files, listen } => serve(&files, &listen),
        Action::Bench { files, read, write, requests, profile: true, .. } => {
            profile(&files, read, write, requests)
        }
        Action::Bench { files, read, write, runs, requests, .. } => {
            bench(&files, read, write, runs, requests)
        }
    }
}
