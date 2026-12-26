//! An HTTP server with the part of the API of OpenAI that a chat needs, and a page to chat.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::choices::Method;
use crate::tools::{Call, Choice, Piece, Reader, Reply};
use crate::{
    Answer, ChatTemplate, Engine, Finish, Grammar, Message, Prompting, Request, Sampling, Tool,
};

pub struct Server {
    pub engine: Engine,
    pub template: ChatTemplate,
    pub name: String,
}

impl Server {
    pub fn new(engine: Engine, template: ChatTemplate, name: impl Into<String>) -> Server {
        Server { engine, template, name: name.into() }
    }

    /// The routes, to serve or to add to those of an application.
    pub fn router(self) -> Router {
        Router::new()
            .route("/", get(|| async { Html(include_str!("chat.html")) }))
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(completions))
            .route("/v1/choices", post(choose))
            .with_state(Arc::new(self))
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<u64>,
    response_format: Option<ResponseFormat>,
    /// As vLLM and SGLang name it.
    #[serde(default)]
    chat_template_kwargs: TemplateOptions,
    n: Option<usize>,
    stop: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    /// As SGLang names them.
    regex: Option<String>,
    ebnf: Option<String>,
    /// As vLLM does.
    structured_outputs: Option<StructuredOutputs>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct StructuredOutputs {
    json: Option<Value>,
    json_object: Option<bool>,
    regex: Option<String>,
    choice: Option<Vec<String>>,
    grammar: Option<String>,
    structural_tag: Option<Value>,
}

/// A value, or its text.
fn parsed(value: Value) -> Result<Value, Refusal> {
    match value {
        Value::String(text) => serde_json::from_str(&text).map_err(bad),
        value => Ok(value),
    }
}

/// In the syntax of xgrammar, or else in that of `llguidance`.
fn written(grammar: String) -> Result<Grammar, Refusal> {
    if grammar.contains("::=") {
        return Grammar::from_ebnf(&grammar).map_err(bad);
    }
    Ok(Grammar::Lark(grammar))
}

/// The form that a request wants its answer in: one at most.
fn form(body: &mut ChatRequest) -> Result<Option<Grammar>, Refusal> {
    let mut forms = vec![];
    match body.response_format.take() {
        None | Some(ResponseFormat::Text) => (),
        Some(ResponseFormat::JsonObject) => forms.push(Grammar::json_object()),
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            forms.push(Grammar::JsonSchema(json_schema.schema))
        }
        Some(ResponseFormat::StructuralTag(tag)) => {
            forms.push(Grammar::from_structural_tag(&tag).map_err(bad)?)
        }
    }
    forms.extend(body.regex.take().map(Grammar::Regex));
    forms.extend(body.ebnf.take().map(written).transpose()?);
    let outputs = body.structured_outputs.take().unwrap_or_default();
    if let Some(schema) = outputs.json {
        forms.push(Grammar::JsonSchema(parsed(schema)?));
    }
    if outputs.json_object == Some(true) {
        forms.push(Grammar::json_object());
    }
    forms.extend(outputs.regex.map(Grammar::Regex));
    if let Some(texts) = outputs.choice {
        forms.push(Grammar::Any(texts.into_iter().map(Grammar::Text).collect()));
    }
    forms.extend(outputs.grammar.map(written).transpose()?);
    if let Some(tag) = outputs.structural_tag {
        forms.push(Grammar::from_structural_tag(&parsed(tag)?).map_err(bad)?);
    }
    if forms.len() > 1 {
        return Err(bad("An answer has one form at most"));
    }
    Ok(forms.pop())
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Option<Content>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<Call>>,
    tool_call_id: Option<String>,
}

impl From<ChatMessage> for Message {
    fn from(message: ChatMessage) -> Message {
        Message {
            role: message.role,
            content: match message.content {
                None => String::new(),
                Some(Content::Text(text)) => text,
                Some(Content::Parts(parts)) => {
                    parts.into_iter().map(|Part::Text { text }| text).collect()
                }
            },
            reasoning_content: message.reasoning_content,
            tool_calls: message.tool_calls.unwrap_or_default(),
            tool_call_id: message.tool_call_id,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part {
    Text { text: String },
}

#[derive(Default, Deserialize)]
struct TemplateOptions {
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        json_schema: Schema,
    },
    #[serde(untagged)]
    StructuralTag(Value),
}

#[derive(Deserialize)]
struct Schema {
    schema: Value,
}

struct Refusal(StatusCode, String);

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": {"message": self.1}}))).into_response()
    }
}

fn bad(e: impl std::fmt::Display) -> Refusal {
    Refusal(StatusCode::BAD_REQUEST, e.to_string())
}

fn choice(asked: Option<Value>) -> Result<Option<Choice>, Refusal> {
    match asked {
        None | Some(Value::Null) => Ok(Some(Choice::Auto)),
        Some(Value::String(choice)) if choice == "none" => Ok(None),
        Some(Value::String(choice)) if choice == "auto" => Ok(Some(Choice::Auto)),
        Some(Value::String(choice)) if choice == "required" => Ok(Some(Choice::Required)),
        Some(choice) => match choice["function"]["name"].as_str() {
            Some(name) => Ok(Some(Choice::Named(name.into()))),
            None => Err(bad(format!("Not a choice of tool: {choice}"))),
        },
    }
}

/// The request to the engine, and what reads its answer.
fn asked(server: &Server, mut body: ChatRequest) -> Result<(Request, Reader), Refusal> {
    let given = |v: &Option<Value>| v.as_ref().is_some_and(|v| !v.is_null() && *v != json!([]));
    if given(&body.stop) || body.n.is_some_and(|n| n != 1) {
        return Err(bad("stop and n are not supported"));
    }
    let mut grammar = form(&mut body)?;
    let messages: Vec<Message> = body.messages.into_iter().map(Message::from).collect();
    let mut think = body.chat_template_kwargs.enable_thinking;
    if grammar.is_some() {
        // Unless it is asked to, a model that has only a form to fill does not reason first.
        think.get_or_insert(false);
    }
    let tools = body.tools.unwrap_or_default();
    let mut tools = tools.iter().map(Tool::from_json).collect::<Result<Vec<_>>>().map_err(bad)?;
    let mut format = None;
    match choice(body.tool_choice)? {
        Some(choice) if !tools.is_empty() => {
            let known = server.template.tools;
            let known = known.ok_or_else(|| bad("How this model calls tools is not known"))?;
            if grammar.is_some() {
                return Err(bad("Either tools or a form for the answer"));
            }
            let many = body.parallel_tool_calls.unwrap_or(true);
            grammar = Some(known.grammar(&tools, &choice, many).map_err(bad)?);
            format = Some(known);
        }
        Some(Choice::Auto) => (),
        // The model does not hear of them.
        None => tools.clear(),
        Some(_) => return Err(bad("No tools to choose from")),
    }
    if let Some(grammar) = &grammar {
        server.engine.model().check(grammar).map_err(|e| bad(format!("{e:#}")))?;
    }
    let with = Prompting { think, tools };
    let prompt = server.template.prompt_with(&messages, &with).map_err(bad)?;
    let reader = Reader::new(&prompt, format, &with.tools);
    let default = Sampling::default();
    let request = Request {
        prompt,
        sampling: Sampling {
            temperature: body.temperature.unwrap_or(0.6),
            top_p: body.top_p.unwrap_or(0.95),
            top_k: body.top_k.unwrap_or(20),
            min_p: body.min_p.unwrap_or(default.min_p),
            seed: body.seed.unwrap_or_else(|| now().as_nanos() as u64),
            ..default
        },
        max_tokens: body.max_completion_tokens.or(body.max_tokens).unwrap_or(1024),
        grammar,
        think: think != Some(false),
        special: format.is_some(),
        ..Request::new(String::new())
    };
    Ok((request, reader))
}

fn now() -> std::time::Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

fn reason(finish: Finish, calls: bool) -> &'static str {
    match finish {
        Finish::Length => "length",
        _ if calls => "tool_calls",
        _ => "stop",
    }
}

/// A message without what is empty in it.
fn message(reply: &Reply) -> Value {
    let mut message = json!({"role": "assistant", "content": reply.text});
    if !reply.reasoning.is_empty() {
        message["reasoning_content"] = json!(reply.reasoning);
    }
    if !reply.calls.is_empty() {
        message["tool_calls"] = reply.calls.iter().map(Call::to_json).collect();
        if reply.text.is_empty() {
            message["content"] = Value::Null;
        }
    }
    message
}

fn delta(piece: Piece) -> Value {
    match piece {
        Piece::Reasoning(text) => json!({"reasoning_content": text}),
        Piece::Text(text) => json!({"content": text}),
        Piece::Call { index, name } => {
            let mut call = Call::new(name, "").to_json();
            call["index"] = json!(index);
            json!({"tool_calls": [call]})
        }
        Piece::Arguments { index, json } => {
            json!({"tool_calls": [{"index": index, "function": {"arguments": json}}]})
        }
    }
}

fn usage(answer: &Answer) -> Value {
    let stats = &answer.stats;
    json!({
        "prompt_tokens": stats.prompt,
        "completion_tokens": answer.tokens.len(),
        "total_tokens": stats.prompt + answer.tokens.len(),
        "prompt_tokens_details": {"cached_tokens": stats.reused},
        "reading_ms": stats.reading.as_millis() as u64,
        "writing_ms": stats.writing.as_millis() as u64,
    })
}

/// Waits for the answer on a thread of its own.
async fn run(
    server: Arc<Server>,
    request: Request,
    on_text: impl FnMut(&str) -> ControlFlow<()> + Send + 'static,
) -> Result<Answer> {
    tokio::task::spawn_blocking(move || server.engine.generate(&request, on_text))
        .await
        .map_err(|e| anyhow!(e))?
}

async fn models(State(server): State<Arc<Server>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": server.name, "object": "model"}]}))
}

#[derive(Deserialize)]
struct ChoiceRequest {
    messages: Vec<ChatMessage>,
    choices: Vec<String>,
    #[serde(default)]
    method: Method,
    #[serde(default)]
    chat_template_kwargs: TemplateOptions,
}

/// The most likely of some answers, which the API of OpenAI has nothing for.
async fn choose(
    State(server): State<Arc<Server>>,
    Json(body): Json<ChoiceRequest>,
) -> Result<Json<Value>, Refusal> {
    let messages: Vec<Message> = body.messages.into_iter().map(Message::from).collect();
    let think = Some(body.chat_template_kwargs.enable_thinking.unwrap_or(false));
    let prompt = server.template.prompt(&messages, think).map_err(bad)?;
    let decision = tokio::task::spawn_blocking(move || {
        let texts: Vec<&str> = body.choices.iter().map(|text| &**text).collect();
        let decision = server.engine.choose(&prompt, &texts, body.method)?;
        Ok::<_, anyhow::Error>(json!({
            "choice": texts[decision.index],
            "index": decision.index,
            "scores": decision.scores,
            "logprobs": decision.logprobs,
        }))
    });
    Ok(Json(decision.await.map_err(bad)?.map_err(|e| bad(format!("{e:#}")))?))
}

async fn completions(
    State(server): State<Arc<Server>>,
    Json(body): Json<ChatRequest>,
) -> Result<Response, Refusal> {
    let stream = body.stream;
    let (request, reader) = asked(&server, body)?;
    let (id, created) = (format!("chatcmpl-{:x}", now().as_nanos()), now().as_secs());
    let model = server.name.clone();
    if !stream {
        let answer = run(server, request, |_| ControlFlow::Continue(()))
            .await
            .map_err(|e| Refusal(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
        let reply = Reply::read(reader, &answer.text);
        return Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{
                "index": 0,
                "message": message(&reply),
                "finish_reason": reason(answer.finish, !reply.calls.is_empty()),
            }],
            "usage": usage(&answer),
        }))
        .into_response());
    }
    let chunk = move |delta: Value, finish: Option<&str>| {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    };
    let (sender, receiver) = mpsc::unbounded_channel::<String>();
    tokio::spawn(async move {
        let _ = sender.send(chunk(json!({"role": "assistant", "content": ""}), None).to_string());
        let (pieces, chunk_of) = (sender.clone(), chunk.clone());
        let called = Arc::new(AtomicBool::new(false));
        let calls = called.clone();
        let tell = move |read: Vec<Piece>| {
            for piece in read {
                if matches!(piece, Piece::Call { .. }) {
                    calls.store(true, Ordering::Relaxed);
                }
                if pieces.send(chunk_of(delta(piece), None).to_string()).is_err() {
                    // Nobody listens any more: stop there.
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        };
        let reading = Arc::new(Mutex::new(Some(reader)));
        let (read, told) = (reading.clone(), tell.clone());
        let answer = run(server, request, move |text| {
            let mut reader = read.lock().unwrap_or_else(|e| e.into_inner());
            told(reader.as_mut().map(|r| r.push(text)).unwrap_or_default())
        });
        let last = match answer.await {
            Ok(answer) => {
                let left = reading.lock().unwrap_or_else(|e| e.into_inner()).take();
                let _ = tell(left.map(Reader::finish).unwrap_or_default());
                let calls = called.load(Ordering::Relaxed);
                let mut last = chunk(json!({}), Some(reason(answer.finish, calls)));
                last["usage"] = usage(&answer);
                last
            }
            Err(e) => json!({"error": {"message": format!("{e:#}")}}),
        };
        let _ = sender.send(last.to_string());
        let _ = sender.send("[DONE]".to_string());
    });
    let events = UnboundedReceiverStream::new(receiver)
        .map(|data| Ok::<_, std::convert::Infallible>(Event::default().data(data)));
    Ok(Sse::new(events).into_response())
}
