//! Calls to tools: how a model was taught to write them, held to the schemas of the tools, and read
//! as they come.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::grammar::{Grammar, THINK, THOUGHT, Tag, Tagged};

/// Something that a model may ask to run.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// A JSON schema for its arguments, by name.
    pub parameters: Value,
}

impl Tool {
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Tool {
        Tool { name: name.into(), description: description.into(), parameters }
    }

    /// From the form of the API of OpenAI.
    pub fn from_json(value: &Value) -> Result<Tool> {
        ensure!(value["type"] == "function", "Tools are of the type \"function\"");
        let function = &value["function"];
        let name = function["name"].as_str().context("A tool without a name")?;
        let good = |c: char| c.is_ascii_alphanumeric() || "_-.:/".contains(c);
        ensure!(!name.is_empty() && name.chars().all(good), "\"{name}\" cannot name a tool");
        let description = function["description"].as_str().unwrap_or_default();
        Ok(Tool::new(name, description, function["parameters"].clone()))
    }

    pub fn to_json(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema(),
            },
        })
    }

    fn schema(&self) -> Value {
        match &self.parameters {
            Value::Object(given) => {
                let mut schema = Map::from_iter([("type".to_string(), json!("object"))]);
                schema.extend(given.clone());
                schema.entry("properties").or_insert_with(|| json!({}));
                Value::Object(schema)
            }
            _ => json!({"type": "object", "properties": {}}),
        }
    }

    /// The schema that arguments are held to. A small model given the freedom to invent some does,
    /// so that has to be said. What the grammar cannot hold is left to the tool to check.
    fn held(&self) -> Value {
        let mut schema = self.schema();
        if schema["additionalProperties"].is_null() {
            schema["additionalProperties"] = json!(false);
        }
        schema["x-guidance"] = json!({"lenient": true});
        schema
    }
}

/// A call that a model wrote.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Call {
    /// The answer of the tool gives it back.
    pub id: String,
    pub name: String,
    /// In JSON: whole, unless the answer was cut.
    pub arguments: String,
}

impl Call {
    pub fn new(name: impl Into<String>, arguments: impl Into<String>) -> Call {
        Call { id: new_id(), name: name.into(), arguments: arguments.into() }
    }

    pub fn to_json(&self) -> Value {
        let function = json!({"name": self.name, "arguments": self.arguments});
        json!({"id": self.id, "type": "function", "function": function})
    }
}

/// Chat templates want the arguments as an object.
impl Serialize for Call {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut call = self.to_json();
        if let Ok(arguments) = serde_json::from_str::<Value>(&self.arguments) {
            call["function"]["arguments"] = arguments;
        }
        call.serialize(serializer)
    }
}

/// From the form of the API of OpenAI, or with the arguments as an object.
impl<'de> Deserialize<'de> for Call {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Call, D::Error> {
        let call = Value::deserialize(deserializer)?;
        let function = &call["function"];
        let missing = |what| serde::de::Error::custom(format!("A call without {what}"));
        let arguments = match &function["arguments"] {
            Value::String(json) => json.clone(),
            Value::Null => "{}".into(),
            value => value.to_string(),
        };
        Ok(Call {
            id: call["id"].as_str().unwrap_or_default().into(),
            name: function["name"].as_str().ok_or_else(|| missing("a name"))?.into(),
            arguments,
        })
    }
}

fn new_id() -> String {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
    format!("call_{now:016x}{:04x}", COUNT.fetch_add(1, Ordering::Relaxed) & 0xffff)
}

/// Whether the model has to call a tool.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Choice {
    #[default]
    Auto,
    /// One at least.
    Required,
    /// This one.
    Named(String),
}

/// How a model writes its calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// `<tool_call>\n{"name": "f", "arguments": {...}}\n</tool_call>`: Qwen 2.5 and 3, Hermes.
    Tagged,
    /// `{"name": "f", "parameters": {...}}`, which is the whole answer: Llama 3.
    Object,
    /// `[{"name": "f", "arguments": {...}}, ...]`, which is the whole answer: xLAM 2.
    List,
    /// `<function name="f"><param name="p">value</param></function>`: MiniCPM 5.
    Xml,
}

const PYTHON: &str = "<|python_tag|>";
const CDATA: &str = "<![CDATA[";
const CDATA_END: &str = "]]>";

impl Format {
    /// Out of a chat template that says how to write calls.
    pub fn guess(template: &str) -> Option<Format> {
        let has = |text: &str| template.contains(text);
        if !has("tools") {
            None
        } else if has("<function name=") {
            Some(Format::Xml)
        } else if has("<tool_call>") {
            // Others write something else between the same tags.
            (has("\"arguments\"") || has("\\\"arguments\\\"")).then_some(Format::Tagged)
        } else if has("[{\"name\"") {
            Some(Format::List)
        } else if has("{\"name\": function name, \"parameters\"") {
            Some(Format::Object)
        } else {
            None
        }
    }

    /// Lets the model write a text or calls, and holds these to the tools. With `many`, there may
    /// be several calls.
    pub fn grammar(self, tools: &[Tool], choice: &Choice, many: bool) -> Result<Grammar> {
        let of_name = |tool: &&Tool| !matches!(choice, Choice::Named(name) if *name != tool.name);
        let tools: Vec<&Tool> = tools.iter().filter(of_name).collect();
        ensure!(!tools.is_empty(), "No such tool: {choice:?}");
        let required = *choice != Choice::Auto;
        let many = many && !matches!(choice, Choice::Named(_));
        let tag =
            |begin: String, content: Grammar, end: &str| Tag { begin, content, end: end.into() };
        let held = |tool: &Tool| Grammar::JsonSchema(tool.held());
        let name = |tool: &Tool| Value::from(&*tool.name);
        let (triggers, tags, at_start): (&[&str], Vec<Tag>, bool) = match self {
            Format::Tagged => {
                let tags = tools.iter().map(|tool| {
                    let begin = format!("<tool_call>\n{{\"name\": {}, \"arguments\": ", name(tool));
                    tag(begin, held(tool), "}\n</tool_call>")
                });
                (&["<tool_call>"], tags.collect(), false)
            }
            Format::Xml => {
                let tags = tools.iter().map(|tool| {
                    tag(format!("<function name={}>", name(tool)), params(tool), "</function>")
                });
                (&["<function"], tags.collect(), false)
            }
            Format::Object => {
                let begin = |start: &str, tool: &Tool| {
                    format!("{start}{{\"name\": {}, \"parameters\": ", name(tool))
                };
                let bare = tools.iter().map(|tool| tag(begin("", tool), held(tool), "}"));
                let tagged = tools.iter().map(|tool| tag(begin(PYTHON, tool), held(tool), "}"));
                (&["{", PYTHON], bare.chain(tagged).collect(), true)
            }
            Format::List => {
                let calls = tools.iter().map(|tool| {
                    let begin = format!("{{\"name\": {}, \"arguments\": ", name(tool));
                    let [begin, end] = [begin, "}".into()].map(Grammar::Text);
                    Grammar::Sequence(vec![begin, held(tool), end])
                });
                let call = Grammar::Any(calls.collect());
                let calls = match many {
                    true => {
                        let (item, separator) = (Box::new(call), ", ".into());
                        Grammar::List { item, separator, min: 1, max: None }
                    }
                    false => call,
                };
                (&["["], vec![tag("[".into(), calls, "]")], true)
            }
        };
        let triggers = triggers.iter().map(|t| t.to_string()).collect();
        Ok(Grammar::Tagged(Tagged { tags, triggers, required, many, at_start }))
    }
}

/// Whether a value of this schema may be a text, and whether it may be anything else.
fn texts(schema: &Value) -> (bool, bool) {
    let any = |all: &Vec<Value>, text: &dyn Fn(&Value) -> (bool, bool)| {
        all.iter().map(text).fold((false, false), |a, b| (a.0 || b.0, a.1 || b.1))
    };
    if let Some(values) = schema["enum"].as_array() {
        return any(values, &|v| (v.is_string(), !v.is_string()));
    }
    match &schema["type"] {
        Value::String(kind) => (kind == "string", kind != "string"),
        Value::Array(kinds) => any(kinds, &|kind| (kind == "string", kind != "string")),
        _ => ["anyOf", "oneOf"]
            .iter()
            .find_map(|name| schema[*name].as_array())
            .map_or((true, true), |all| any(all, &texts)),
    }
}

/// The parameters of a call in XML.
fn params(tool: &Tool) -> Grammar {
    let schema = tool.held();
    let required = |name: &str| {
        schema["required"].as_array().is_some_and(|all| all.iter().any(|one| one == name))
    };
    let properties = schema["properties"].as_object();
    let params = properties.into_iter().flatten().map(|(name, of)| {
        let names = of["enum"].as_array().map(|all| {
            let good = |v: &Value| v.as_str().is_some_and(|v| !v.contains(['<', '&', '\n']));
            (all.iter().all(good), all)
        });
        let value = match (names, texts(of)) {
            (Some((true, all)), _) => {
                let texts = all.iter().filter_map(|v| v.as_str());
                Grammar::Any(texts.map(|v| Grammar::Text(v.into())).collect())
            }
            (_, (true, _)) => Grammar::Regex(
                r"<!\[CDATA\[([^\]]|\][^\]]|\]\]+[^\]>])*\]\]+>|([^<]|<[^/!])*".into(),
            ),
            // Templates written for Python show them with a capital.
            _ if of["type"] == "boolean" => Grammar::Regex("[tT]rue|[fF]alse".into()),
            _ => {
                let mut of = of.clone();
                if let Some(of) = of.as_object_mut() {
                    of.insert("x-guidance".into(), json!({"lenient": true}));
                    for name in ["$defs", "definitions"] {
                        if let Some(shared) = schema.get(name) {
                            of.insert(name.into(), shared.clone());
                        }
                    }
                }
                Grammar::JsonSchema(of)
            }
        };
        let begin = Grammar::Text(format!("<param name={}>", Value::from(&**name)));
        let param = Grammar::Sequence(vec![begin, value, Grammar::Text("</param>".into())]);
        match required(name) {
            true => param,
            false => Grammar::Any(vec![param, Grammar::Sequence(vec![])]),
        }
    });
    Grammar::Sequence(params.collect())
}

/// A part of what a model writes.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    /// Of what it tells itself before it answers.
    Reasoning(String),
    Text(String),
    /// A call starts, the first of an answer being 0.
    Call {
        index: usize,
        name: String,
    },
    /// Some more of the arguments of a call, in JSON.
    Arguments {
        index: usize,
        json: String,
    },
}

/// Tells apart the reasoning, the text and the calls of an answer, as it comes.
pub struct Reader {
    format: Option<Format>,
    tools: Vec<Tool>,
    at: At,
    /// What was not told yet, for it depends on what follows.
    held: String,
    /// Leave out the spaces that come next.
    trim: bool,
    calls: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum At {
    /// Where a reasoning may start.
    Opening,
    Reasoning,
    /// Where a call may start that would be the whole answer.
    Start,
    Text,
    /// Between the start of a call and that of its arguments.
    Head,
    Arguments {
        depth: usize,
        quoted: bool,
        escaped: bool,
    },
    /// After the arguments.
    Tail,
}

impl Reader {
    /// `prompt` is what the model answers to: it may have opened a reasoning. Without a format,
    /// calls are left in the text.
    pub fn new(prompt: &str, format: Option<Format>, tools: &[Tool]) -> Reader {
        let opened = prompt.trim_end().ends_with(THINK);
        let format = format.filter(|_| !tools.is_empty());
        let at = if opened { At::Reasoning } else { At::Opening };
        Reader { format, tools: tools.to_vec(), at, held: String::new(), trim: opened, calls: 0 }
    }

    /// Reads some more of the answer.
    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held += text;
        let mut pieces = vec![];
        while self.step(&mut pieces) {}
        pieces
    }

    /// What was still held at the end of the answer.
    pub fn finish(mut self) -> Vec<Piece> {
        let mut pieces = vec![];
        let left = std::mem::take(&mut self.held);
        match self.at {
            At::Reasoning => add(&mut pieces, Piece::Reasoning(left.trim_end().into())),
            At::Arguments { .. } | At::Tail => (),
            _ if self.trim && left.trim().is_empty() => (),
            _ => add(&mut pieces, Piece::Text(left)),
        }
        pieces
    }

    fn opener(&self) -> Option<&'static str> {
        match self.format? {
            Format::Tagged => Some("<tool_call>"),
            Format::Xml => Some("<function"),
            Format::Object | Format::List => None,
        }
    }

    /// Goes from a state to the next. Tells whether there may be more to do.
    fn step(&mut self, pieces: &mut Vec<Piece>) -> bool {
        if self.trim {
            let spaces = self.held.len() - self.held.trim_start().len();
            self.held.drain(..spaces);
            if self.held.is_empty() {
                return false;
            }
            self.trim = false;
        }
        match self.at {
            At::Opening => {
                let start = self.held.trim_start();
                if start.starts_with(THINK) {
                    let at = self.held.len() - start.len() + THINK.len();
                    self.held.drain(..at);
                    (self.at, self.trim) = (At::Reasoning, true);
                } else if !THINK.starts_with(start) {
                    self.at = At::Start;
                } else {
                    return false;
                }
                true
            }
            At::Reasoning => {
                let end = self.held.find(THOUGHT);
                let told = end.unwrap_or_else(|| self.sure(THOUGHT));
                let told = self.held[..told].trim_end().len();
                add(pieces, Piece::Reasoning(self.held.drain(..told).collect()));
                if end.is_some() {
                    let end = self.held.find(THOUGHT).expect("Found above") + THOUGHT.len();
                    self.held.drain(..end);
                    (self.at, self.trim) = (At::Start, true);
                }
                end.is_some()
            }
            At::Start => {
                let openers: &[&str] = match self.format {
                    Some(Format::Object) => &[PYTHON, "{"],
                    Some(Format::List) => &["["],
                    _ => &[],
                };
                let start = self.held.trim_start();
                let Some(opener) = openers.iter().find(|o| start.starts_with(**o)) else {
                    if openers.iter().any(|o| o.starts_with(start)) {
                        return false;
                    }
                    self.at = At::Text;
                    return true;
                };
                // The brace is that of the call.
                let opener = if *opener == "{" { 0 } else { opener.len() };
                self.held.drain(..self.held.len() - start.len() + opener);
                self.at = At::Head;
                true
            }
            At::Text => {
                let Some(opener) = self.opener() else {
                    add(pieces, Piece::Text(std::mem::take(&mut self.held)));
                    return false;
                };
                let start = self.held.find(opener);
                let told = start.unwrap_or_else(|| self.sure(opener));
                // Spaces before a call are not of the text.
                let told = self.held[..told].trim_end().len();
                add(pieces, Piece::Text(self.held.drain(..told).collect()));
                if start.is_some() {
                    let start = self.held.find(opener).expect("Found above");
                    let keep = if self.format == Some(Format::Xml) { 0 } else { opener.len() };
                    self.held.drain(..start + keep);
                    self.at = At::Head;
                }
                start.is_some()
            }
            At::Head if self.format == Some(Format::Xml) => {
                let Some(end) = end_of_xml(&self.held) else { return false };
                let call: String = self.held.drain(..end).collect();
                (self.at, self.trim) = (At::Text, true);
                match self.xml(&call) {
                    Some((name, arguments)) => {
                        let index = self.calls;
                        self.calls += 1;
                        pieces.push(Piece::Call { index, name });
                        add(pieces, Piece::Arguments { index, json: arguments });
                    }
                    None => add(pieces, Piece::Text(call)),
                }
                true
            }
            At::Head => {
                let Some((name, end)) = head(&self.held) else { return false };
                if !self.held[end..].starts_with('{') {
                    return false;
                }
                self.held.drain(..end);
                pieces.push(Piece::Call { index: self.calls, name });
                self.calls += 1;
                self.at = At::Arguments { depth: 0, quoted: false, escaped: false };
                true
            }
            At::Arguments { mut depth, mut quoted, mut escaped } => {
                let mut end = None;
                for (at, byte) in self.held.bytes().enumerate() {
                    match byte {
                        _ if escaped => escaped = false,
                        b'\\' if quoted => escaped = true,
                        b'"' => quoted = !quoted,
                        b'{' | b'[' if !quoted => depth += 1,
                        b'}' | b']' if !quoted => depth -= 1,
                        _ => (),
                    }
                    if depth == 0 {
                        end = Some(at + 1);
                        break;
                    }
                }
                let json = self.held.drain(..end.unwrap_or(self.held.len())).collect();
                add(pieces, Piece::Arguments { index: self.calls - 1, json });
                self.at = match end {
                    Some(_) => At::Tail,
                    None => At::Arguments { depth, quoted, escaped },
                };
                end.is_some()
            }
            At::Tail => {
                // Where the next call, or some text, starts.
                let (mark, next) = match self.format {
                    Some(Format::Tagged) => ("</tool_call>", At::Text),
                    Some(Format::List) => match self.held.find([',', ']']) {
                        Some(at) if self.held[at..].starts_with(',') => (",", At::Head),
                        _ => ("]", At::Text),
                    },
                    _ => ("}", At::Text),
                };
                let Some(at) = self.held.find(mark) else { return false };
                self.held.drain(..at + mark.len());
                (self.at, self.trim) = (next, true);
                true
            }
        }
    }

    /// How much of the text held cannot be the start of `mark`.
    fn sure(&self, mark: &str) -> usize {
        let held = &self.held;
        let may_be = |at: &usize| held.is_char_boundary(*at) && mark.starts_with(&held[*at..]);
        (held.len().saturating_sub(mark.len())..held.len()).find(may_be).unwrap_or(held.len())
    }

    fn xml(&self, call: &str) -> Option<(String, String)> {
        let (name, mut left) = attribute(call, "<function")?;
        let tool = self.tools.iter().find(|tool| tool.name == name)?;
        let schema = tool.schema();
        let mut arguments = Map::new();
        while let Some(at) = left.find("<param") {
            let (name, value) = attribute(&left[at..], "<param")?;
            let (text, after) = match value.strip_prefix(CDATA) {
                Some(value) => {
                    let end = value.find(CDATA_END)?;
                    (value[..end].to_string(), &value[end + CDATA_END.len()..])
                }
                None => {
                    let end = value.find("</param>")?;
                    (plain(&value[..end]), &value[end..])
                }
            };
            left = after.strip_prefix("</param>")?;
            arguments.insert(name.clone(), typed(text, &schema["properties"][&name]));
        }
        Some((name, Value::Object(arguments).to_string()))
    }
}

fn add(pieces: &mut Vec<Piece>, piece: Piece) {
    match &piece {
        Piece::Reasoning(text) | Piece::Text(text) | Piece::Arguments { json: text, .. }
            if text.is_empty() => {}
        _ => pieces.push(piece),
    }
}

/// The name of a call in JSON, and where its arguments start.
fn head(text: &str) -> Option<(String, usize)> {
    for (at, _) in text.match_indices(':') {
        let Ok(Value::Object(call)) = serde_json::from_str(&format!("{}null}}", &text[..=at]))
        else {
            continue;
        };
        let last = call.keys().next_back().map(String::as_str);
        if let (Some("arguments" | "parameters"), Some(name)) = (last, call["name"].as_str()) {
            let after = &text[at + 1..];
            return Some((name.into(), text.len() - after.trim_start().len()));
        }
    }
    None
}

/// The end of a call in XML, past what is in its CDATA.
fn end_of_xml(text: &str) -> Option<usize> {
    let mut at = 0;
    loop {
        let end = at + text[at..].find("</function>")?;
        match text[at..end].find(CDATA) {
            Some(start) => at += start + text[at + start..].find(CDATA_END)? + CDATA_END.len(),
            None => return Some(end + "</function>".len()),
        }
    }
}

/// Reads `<tag name="...">`: the name, and what follows.
fn attribute<'t>(text: &'t str, tag: &str) -> Option<(String, &'t str)> {
    let text = text.strip_prefix(tag)?.trim_start().strip_prefix("name=\"")?;
    let (name, after) = text.split_once('"')?;
    Some((name.to_string(), after.trim_start().strip_prefix('>')?))
}

/// A text of XML outside of CDATA.
fn plain(text: &str) -> String {
    [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")]
        .iter()
        .fold(text.to_string(), |text, (name, is)| text.replace(name, is))
}

/// The value that a text stands for.
fn typed(text: String, schema: &Value) -> Value {
    let (may_be_text, may_be_else) = texts(schema);
    if may_be_else {
        let known = match text.trim() {
            "True" => Some(true.into()),
            "False" => Some(false.into()),
            "None" => Some(Value::Null),
            other => serde_json::from_str::<Value>(other).ok(),
        };
        // `"5"` with its quotes is a text for a tool that takes one.
        if let Some(value) = known.filter(|value| !may_be_text || !value.is_string()) {
            return value;
        }
    }
    Value::String(text)
}

/// A whole answer, read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply {
    pub reasoning: String,
    pub text: String,
    pub calls: Vec<Call>,
}

impl Reply {
    pub fn read(mut reader: Reader, answer: &str) -> Reply {
        let mut pieces = reader.push(answer);
        pieces.extend(reader.finish());
        let mut reply = Reply::default();
        pieces.into_iter().for_each(|piece| reply.add(piece));
        reply
    }

    pub fn add(&mut self, piece: Piece) {
        match piece {
            Piece::Reasoning(text) => self.reasoning += &text,
            Piece::Text(text) => self.text += &text,
            Piece::Call { name, .. } => self.calls.push(Call::new(name, "")),
            Piece::Arguments { index, json } => self.calls[index].arguments += &json,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Tool> {
        let weather = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "unit": {"enum": ["C", "F"]},
                "wind": {"type": ["boolean", "null"]},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["city"],
        });
        vec![Tool::new("weather", "The weather.", weather), Tool::new("now", "", Value::Null)]
    }

    /// The same whatever the way the answer comes: at once, or byte after byte.
    fn read(format: Format, prompt: &str, answer: &str) -> Reply {
        let reader = || Reader::new(prompt, Some(format), &tools());
        let without_ids = |mut reply: Reply| {
            reply.calls.iter_mut().for_each(|call| call.id.clear());
            reply
        };
        let whole = without_ids(Reply::read(reader(), answer));
        let (mut slow, mut reply) = (reader(), Reply::default());
        for c in answer.chars() {
            slow.push(&c.to_string()).into_iter().for_each(|piece| reply.add(piece));
        }
        slow.finish().into_iter().for_each(|piece| reply.add(piece));
        assert_eq!(without_ids(reply), whole);
        whole
    }

    fn reply(reasoning: &str, text: &str, calls: &[(&str, &str)]) -> Reply {
        let call = |(name, arguments): &(&str, &str)| Call {
            id: String::new(),
            name: name.to_string(),
            arguments: arguments.to_string(),
        };
        Reply {
            reasoning: reasoning.into(),
            text: text.into(),
            calls: calls.iter().map(call).collect(),
        }
    }

    #[test]
    fn calls_between_tags() {
        let paris = r#"{"city": "Pa\"}{:ris", "tags": ["}"]}"#;
        let answer = format!(
            "<think>\nWhy <tool_call>?\n</think>\n\nI look.\n<tool_call>\n{{\"name\": \"weather\", \
             \"arguments\": {paris}}}\n</tool_call>\n<tool_call>\n{{\"name\": \"now\", \
             \"arguments\": {{}}}}\n</tool_call>\n"
        );
        let calls = [("weather", paris), ("now", "{}")];
        let whole = reply("Why <tool_call>?", "I look.", &calls);
        assert_eq!(read(Format::Tagged, "", &answer), whole);
        // The prompt opened the reasoning.
        let opened = answer.strip_prefix("<think>\n").unwrap();
        assert_eq!(read(Format::Tagged, "<think>\n", opened), whole);
        // Cut in the arguments, then in the name.
        let cut = &answer[..answer.find("ris").unwrap()];
        let found = read(Format::Tagged, "", cut);
        assert_eq!(found.calls, reply("", "", &[("weather", r#"{"city": "Pa\"}{:"#)]).calls);
        let cut = read(Format::Tagged, "", "Hm <tool_call>\n{\"name\": \"we");
        assert_eq!(cut.calls, []);
    }

    #[test]
    fn texts_stay_as_they_are() {
        for text in ["<", "a < b <tool", " <think is not> ", "é\n\n", "{\"name\": 1}", "  <th"] {
            let read = read(Format::Tagged, "", text);
            assert_eq!(read, reply("", text, &[]), "{text:?}");
        }
        assert_eq!(read(Format::Object, "", "So {\"name\": 1}").text, "So {\"name\": 1}");
        assert_eq!(read(Format::Tagged, "<think>", "still <").reasoning, "still <");
        // With no tools, there are no calls.
        let answer = "<tool_call>{\"name\": \"now\", \"arguments\": {}}</tool_call>";
        let found = Reply::read(Reader::new("", Some(Format::Tagged), &[]), answer);
        assert_eq!(found, reply("", answer, &[]));
    }

    #[test]
    fn calls_that_are_the_whole_answer() {
        let one = reply("", "", &[("weather", r#"{"city": "Rome"}"#)]);
        let call = r#"{"name": "weather", "parameters": {"city": "Rome"}}"#;
        assert_eq!(read(Format::Object, "", call), one);
        assert_eq!(read(Format::Object, "", &format!("{PYTHON}{call}")), one);
        let list = r#"[{"name": "weather", "arguments": {"city": "Rome"}}, {"name": "now", "arguments": {}}]"#;
        let two = reply("", "", &[("weather", r#"{"city": "Rome"}"#), ("now", "{}")]);
        assert_eq!(read(Format::List, "", list), two);
    }

    #[test]
    fn calls_in_xml_get_the_types_of_their_schema() {
        let answer = "Well.\n<function name=\"weather\"><param name=\"city\">12</param>\
                      <param name=\"days\">3</param><param name=\"wind\">True</param>\
                      <param name=\"tags\">[\"a\"]</param></function>\n\
                      <function name=\"weather\"><param name=\"city\"><![CDATA[a <b>\n</function>]]>\
                      </param></function><function name=\"weather\"><param name=\"city\">R&amp;B\
                      </param></function><function name=\"now\"></function>";
        let calls = [
            ("weather", r#"{"city":"12","days":3,"wind":true,"tags":["a"]}"#),
            ("weather", r#"{"city":"a <b>\n</function>"}"#),
            ("weather", r#"{"city":"R&B"}"#),
            ("now", "{}"),
        ];
        assert_eq!(read(Format::Xml, "", answer), reply("", "Well.", &calls));
        let unknown = "<function name=\"rain\"></function>";
        assert_eq!(read(Format::Xml, "", unknown).text, unknown);
    }
}
