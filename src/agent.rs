//! A model that runs tools until it can answer.

use std::ops::ControlFlow;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::Value;

use crate::tools::{Call, Choice, Piece, Reader, Reply};
use crate::{ChatTemplate, Engine, Finish, Message, Prompting, Request, Tool, mcp};

type Run = Box<dyn Fn(Value) -> Result<String> + Send + Sync>;

/// Tools, with what runs them.
#[derive(Default)]
pub struct Toolbox {
    tools: Vec<Tool>,
    runs: Vec<Run>,
}

impl Toolbox {
    /// Adds a tool. `run` gets the arguments, which follow its schema as far as a grammar can tell,
    /// and gives what the model is told.
    pub fn add(
        &mut self,
        tool: Tool,
        run: impl Fn(Value) -> Result<String> + Send + Sync + 'static,
    ) -> Result<()> {
        ensure!(self.tools.iter().all(|t| t.name != tool.name), "Two tools named {}", tool.name);
        self.tools.push(tool);
        self.runs.push(Box::new(run));
        Ok(())
    }

    /// Adds all the tools of a server.
    pub fn add_server(&mut self, server: mcp::Server) -> Result<()> {
        let server = Arc::new(server);
        for tool in &server.tools {
            let (server, name) = (server.clone(), tool.name.clone());
            self.add(tool.clone(), move |arguments| server.call(&name, arguments))?;
        }
        Ok(())
    }

    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }

    pub fn run(&self, call: &Call) -> Result<String> {
        let ix = self.tools.iter().position(|tool| tool.name == call.name);
        let ix = ix.with_context(|| format!("No tool is named {}", call.name))?;
        let arguments = serde_json::from_str(&call.arguments);
        self.runs[ix](arguments.map_err(|e| anyhow!("The arguments are not JSON: {e}"))?)
    }
}

/// What an agent does, as it does it.
#[derive(Debug)]
pub enum Event<'a> {
    /// The model writes.
    Piece(Piece),
    /// A tool is about to run. [`ControlFlow::Break`] refuses it, and the model is told.
    Call(&'a Call),
    /// What a tool said.
    Result(&'a Call, &'a str),
}

/// Answers with the help of tools.
pub struct Agent<'a> {
    pub engine: &'a Engine,
    pub template: &'a ChatTemplate,
    pub toolbox: &'a Toolbox,
    /// How to answer. Its prompt and its grammar are of no use.
    pub request: Request,
    /// Let the model reason, if its template knows of it.
    pub think: Option<bool>,
    /// How many times the model may ask for tools before it has to answer.
    pub rounds: usize,
}

impl<'a> Agent<'a> {
    pub fn new(engine: &'a Engine, template: &'a ChatTemplate, toolbox: &'a Toolbox) -> Agent<'a> {
        let request = Request::new(String::new());
        Agent { engine, template, toolbox, request, think: None, rounds: 8 }
    }

    /// Goes on with a conversation up to an answer: adds it to `messages`, with the calls before it
    /// and what tools said. `on_event` may stop a text, or refuse a call.
    pub fn answer(
        &self,
        messages: &mut Vec<Message>,
        mut on_event: impl FnMut(Event) -> ControlFlow<()>,
    ) -> Result<Reply> {
        for round in 0..=self.rounds {
            let tools = if round < self.rounds { self.toolbox.tools() } else { &[] };
            let (reply, finish) = self.write(messages, tools, &mut on_event)?;
            messages.push(Message {
                tool_calls: reply.calls.clone(),
                reasoning_content: Some(reply.reasoning.clone()).filter(|r| !r.is_empty()),
                ..Message::new("assistant", &*reply.text)
            });
            if reply.calls.is_empty() || finish == Finish::Cancelled {
                return Ok(reply);
            }
            for call in &reply.calls {
                let result = match on_event(Event::Call(call)) {
                    ControlFlow::Break(()) => "Error: the user refused this call.".to_string(),
                    // The model may do better once told.
                    ControlFlow::Continue(()) => {
                        self.toolbox.run(call).unwrap_or_else(|e| format!("Error: {e:#}"))
                    }
                };
                let _ = on_event(Event::Result(call, &result));
                let id = Some(call.id.clone());
                messages.push(Message { tool_call_id: id, ..Message::new("tool", result) });
            }
        }
        unreachable!("The last round has no tools")
    }

    fn write(
        &self,
        messages: &[Message],
        tools: &[Tool],
        on_event: &mut impl FnMut(Event) -> ControlFlow<()>,
    ) -> Result<(Reply, Finish)> {
        let with = Prompting { think: self.think, tools: tools.to_vec() };
        let mut request = Request {
            prompt: self.template.prompt_with(messages, &with)?,
            grammar: None,
            think: self.think != Some(false),
            ..self.request.clone()
        };
        let mut format = None;
        if !tools.is_empty() {
            let known = self.template.tools.context("How this model calls tools is not known")?;
            request.grammar = Some(known.grammar(tools, &Choice::Auto, true)?);
            request.special = true;
            format = Some(known);
        }
        let mut reader = Reader::new(&request.prompt, format, tools);
        let mut reply = Reply::default();
        let answer = self.engine.generate(&request, |text| {
            for piece in reader.push(text) {
                reply.add(piece.clone());
                on_event(Event::Piece(piece))?;
            }
            ControlFlow::Continue(())
        })?;
        for piece in reader.finish() {
            reply.add(piece.clone());
            let _ = on_event(Event::Piece(piece));
        }
        Ok((reply, answer.finish))
    }
}
