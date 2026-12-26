//! Conversations, written the way a model was taught to read them.

use std::io::{self, Write};
use std::path::Path;

use anyhow::{Context, Result};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, Value};
use serde::{Deserialize, Serialize};

use crate::Model;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// `system`, `user`, `assistant` or `tool`.
    pub role: String,
    pub content: String,
    /// What the assistant told itself before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// What the assistant asked to run.
    #[cfg(feature = "json")]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<crate::tools::Call>,
    /// The call that a tool answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Message {
        Message { role: role.to_string(), content: content.into(), ..Default::default() }
    }
}

/// What a template needs besides the messages.
#[derive(Clone, Debug, Default)]
pub struct Prompting {
    /// Allows or not a model to reason before it answers, if its template knows of it.
    pub think: Option<bool>,
    #[cfg(feature = "json")]
    pub tools: Vec<crate::Tool>,
}

/// The form of Qwen and of many others.
const CHATML: &str = "\
{%- for message in messages -%}
{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n' }}{%- endif -%}
{%- if may_think and enable_thinking is false -%}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif -%}";

pub struct ChatTemplate {
    environment: Environment<'static>,
    variables: serde_json::Map<String, serde_json::Value>,
    /// How the model was taught to call tools, if the template tells. It may be set.
    #[cfg(feature = "json")]
    pub tools: Option<crate::tools::Format>,
}

impl ChatTemplate {
    /// The template of a `tokenizer_config.json`.
    pub fn from_config(path: impl AsRef<Path>) -> Result<ChatTemplate> {
        let config = std::fs::read(path.as_ref())
            .with_context(|| format!("Reading {}", path.as_ref().display()))?;
        let config: serde_json::Value = serde_json::from_slice(&config)?;
        let source = config["chat_template"].as_str().context("No chat_template in it")?;
        let mut template = ChatTemplate::new(source)?;
        for name in ["bos_token", "eos_token"] {
            let token = config[name].as_str().or_else(|| config[name]["content"].as_str());
            template.variables.insert(name.into(), token.unwrap_or_default().into());
        }
        Ok(template)
    }

    /// The template that came with the model if there was one, or the form that its tokens hint at.
    pub fn guess(model: &Model) -> Result<ChatTemplate> {
        if let Some(given) = &model.template {
            let mut template = ChatTemplate::new(&given.source)?;
            template.variables.insert("bos_token".into(), given.bos.clone().into());
            template.variables.insert("eos_token".into(), given.eos.clone().into());
            return Ok(template);
        }
        model
            .tokenizer
            .token_to_id("<|im_start|>")
            .context("This model needs its own chat template: give its tokenizer_config.json")?;
        let mut template = ChatTemplate::new(CHATML)?;
        let may_think = model.tokenizer.token_to_id("<think>").is_some();
        template.variables.insert("may_think".into(), may_think.into());
        Ok(template)
    }

    pub fn new(source: &str) -> Result<ChatTemplate> {
        let mut environment = Environment::new();
        // Templates are written for the Jinja of Python, and for its strings.
        environment
            .set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function("raise_exception", |message: String| -> Result<Value, _> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
        });
        environment.add_filter("tojson", to_json);
        environment.add_template_owned("chat", source.to_string())?;
        Ok(ChatTemplate {
            environment,
            variables: Default::default(),
            #[cfg(feature = "json")]
            tools: crate::tools::Format::guess(source),
        })
    }

    /// The prompt for the assistant to speak after `messages`. `think` allows or not a model to
    /// reason before it answers, if its template knows of it.
    pub fn prompt(&self, messages: &[Message], think: Option<bool>) -> Result<String> {
        self.prompt_with(messages, &Prompting { think, ..Default::default() })
    }

    /// The same, with tools to call.
    pub fn prompt_with(&self, messages: &[Message], with: &Prompting) -> Result<String> {
        let mut variables = self.variables.clone();
        variables.insert("messages".into(), serde_json::to_value(messages)?);
        variables.insert("add_generation_prompt".into(), true.into());
        // Some look at it without asking whether it is there.
        variables.insert("tools".into(), serde_json::Value::Null);
        #[cfg(feature = "json")]
        if !with.tools.is_empty() {
            let tools = with.tools.iter().map(|tool| tool.to_json()).collect();
            variables.insert("tools".into(), serde_json::Value::Array(tools));
        }
        if let Some(think) = with.think {
            variables.insert("enable_thinking".into(), think.into());
        }
        Ok(self.environment.get_template("chat")?.render(Value::from(Serde(&variables)))?)
    }
}

/// The filter that templates were written for: that of `transformers`, which writes JSON as Python
/// does, and leaves the characters of HTML alone. Models read tools in this very form.
fn to_json(value: Value, options: Kwargs) -> Result<Value, minijinja::Error> {
    let indent: Option<usize> = options.get("indent")?;
    let _: Option<bool> = options.get("ensure_ascii")?;
    options.assert_all_used()?;
    let indent = indent.map(|n| " ".repeat(n));
    let mut json = vec![];
    let written = match &indent {
        Some(indent) => {
            let pretty = serde_json::ser::PrettyFormatter::with_indent(indent.as_bytes());
            value.serialize(&mut serde_json::Serializer::with_formatter(&mut json, pretty))
        }
        None => value.serialize(&mut serde_json::Serializer::with_formatter(&mut json, Spaced)),
    };
    let json = written.ok().and_then(|_| String::from_utf8(json).ok());
    let json = json.ok_or_else(|| {
        minijinja::Error::new(minijinja::ErrorKind::BadSerialization, "Not a value of JSON")
    })?;
    Ok(Value::from_safe_string(json))
}

/// Spaces after commas and colons.
struct Spaced;

impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, to: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { to.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, to: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { to.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, to: &mut W) -> io::Result<()> {
        to.write_all(b": ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_as_python_writes_it() {
        let render = |source: &str| {
            let template = ChatTemplate::new(source).unwrap();
            template.prompt(&[Message::new("user", "<é'")], None).unwrap()
        };
        let short = "{{ [messages[0], 1.0, none, {}] | tojson(ensure_ascii=False) }}";
        assert_eq!(render(short), "[{\"role\": \"user\", \"content\": \"<é'\"}, 1.0, null, {}]");
        assert_eq!(
            render("{{ {'a': [1, 2]} | tojson(indent=2) }}"),
            "{\n  \"a\": [\n    1,\n    2\n  ]\n}"
        );
        // Some templates ask whether it is `none`, others whether it is defined.
        assert_eq!(render("{{ tools is none }}{% if tools %}!{% endif %}"), "True");
    }

    #[cfg(feature = "json")]
    #[test]
    fn tools_and_their_calls() {
        use serde_json::json;
        let source = "{% for tool in tools %}{{ tool | tojson }}\n{% endfor %}\
                      {% for m in messages %}{{ m.role }}:{% if 'tool_calls' in m %}\
                      {% for c in m.tool_calls %}{\"name\": \"{{ c.function.name }}\", \"arguments\": \
                      {{ c.function.arguments | tojson }}}{% endfor %}{% else %}{{ m.content }}\
                      {% endif %};{% endfor %}<tool_call>";
        let template = ChatTemplate::new(source).unwrap();
        assert_eq!(template.tools, Some(crate::tools::Format::Tagged));
        let call = crate::tools::Call::new("now", "{\"zone\":\"Paris\"}");
        let messages = [
            Message::new("user", "Hi"),
            Message { tool_calls: vec![call], ..Message::new("assistant", "") },
            Message::new("tool", "12:00"),
        ];
        let tools = vec![crate::Tool::new("now", "Tells the time.", json!(null))];
        let with = Prompting { tools, ..Default::default() };
        assert_eq!(
            template.prompt_with(&messages, &with).unwrap(),
            "{\"type\": \"function\", \"function\": {\"name\": \"now\", \"description\": \
             \"Tells the time.\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}\n\
             user:Hi;assistant:{\"name\": \"now\", \"arguments\": {\"zone\": \"Paris\"}};tool:12:00;\
             <tool_call>"
        );
    }

    #[test]
    fn chatml() {
        let messages = [Message::new("system", "Be brief."), Message::new("user", "Hi {{x}}")];
        let prompt = ChatTemplate::new(CHATML).unwrap().prompt(&messages, None).unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi {{x}}<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        let mut template = ChatTemplate::new(CHATML).unwrap();
        assert_eq!(template.prompt(&messages, Some(false)).unwrap(), prompt);
        // A model that reasons goes straight to its answer after an empty reasoning.
        template.variables.insert("may_think".into(), true.into());
        assert_eq!(template.prompt(&messages, Some(true)).unwrap(), prompt);
        let direct = template.prompt(&messages, Some(false)).unwrap();
        assert_eq!(direct, prompt + "<think>\n\n</think>\n\n");
    }

    #[test]
    fn templates_may_refuse_and_use_strings_of_python() {
        let source = "{% if messages[0].content.startswith('no') %}{{ raise_exception('never') }}\
                      {% endif %}{{ messages[0].content.strip() }}{{ enable_thinking }}";
        let template = ChatTemplate::new(source).unwrap();
        let prompt = |text| template.prompt(&[Message::new("user", text)], Some(false));
        assert_eq!(prompt(" yes ").unwrap(), "yesFalse");
        assert!(format!("{:?}", prompt("no").unwrap_err()).contains("never"));
    }
}
