//! Grammars as other systems write them.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

use super::{Grammar, Tag, Tagged};

/// The formats of a structural tag that are known. What is not is refused rather than ignored.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Format {
    ConstString {
        value: String,
    },
    JsonSchema {
        json_schema: Value,
    },
    Regex {
        pattern: String,
    },
    Grammar {
        grammar: String,
        #[serde(default)]
        syntax: Syntax,
    },
    Sequence {
        elements: Vec<Format>,
    },
    Or {
        elements: Vec<Format>,
    },
    Optional {
        content: Box<Format>,
    },
    Star {
        content: Box<Format>,
    },
    Plus {
        content: Box<Format>,
    },
    Repeat {
        min: usize,
        max: usize,
        content: Box<Format>,
    },
    Tag(TagFormat),
    TriggeredTags {
        triggers: Vec<String>,
        tags: Vec<TagFormat>,
        #[serde(default)]
        at_least_one: bool,
        #[serde(default)]
        stop_after_first: bool,
    },
    TagsWithSeparator {
        tags: Vec<TagFormat>,
        separator: String,
        #[serde(default)]
        at_least_one: bool,
        #[serde(default)]
        stop_after_first: bool,
    },
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Syntax {
    #[default]
    Ebnf,
    Lark,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TagFormat {
    #[serde(rename = "type")]
    _tag: Option<String>,
    begin: String,
    content: Box<Format>,
    end: String,
}

/// The form of before.
#[derive(Deserialize)]
struct Legacy {
    structures: Vec<Structure>,
    triggers: Vec<String>,
    #[serde(default)]
    at_least_one: bool,
}

#[derive(Deserialize)]
struct Structure {
    begin: String,
    schema: Option<Value>,
    end: String,
}

fn list(content: Format, min: usize, max: Option<usize>) -> Result<Grammar> {
    let (item, separator) = (Box::new(content.grammar()?), String::new());
    Ok(Grammar::List { item, separator, min, max })
}

impl TagFormat {
    fn tag(self) -> Result<Tag> {
        Ok(Tag { begin: self.begin, content: self.content.grammar()?, end: self.end })
    }

    fn grammar(self) -> Result<Grammar> {
        let Tag { begin, content, end } = self.tag()?;
        Ok(Grammar::Sequence(vec![Grammar::Text(begin), content, Grammar::Text(end)]))
    }
}

impl Format {
    fn grammar(self) -> Result<Grammar> {
        let all = |formats: Vec<Format>| -> Result<Vec<Grammar>> {
            formats.into_iter().map(Format::grammar).collect()
        };
        Ok(match self {
            Format::ConstString { value } => Grammar::Text(value),
            Format::JsonSchema { json_schema } => Grammar::JsonSchema(json_schema),
            Format::Regex { pattern } => Grammar::Regex(pattern),
            Format::Grammar { grammar, syntax: Syntax::Ebnf } => Grammar::from_ebnf(&grammar)?,
            Format::Grammar { grammar, syntax: Syntax::Lark } => Grammar::Lark(grammar),
            Format::Sequence { elements } => Grammar::Sequence(all(elements)?),
            Format::Or { elements } => Grammar::Any(all(elements)?),
            Format::Optional { content } => list(*content, 0, Some(1))?,
            Format::Star { content } => list(*content, 0, None)?,
            Format::Plus { content } => list(*content, 1, None)?,
            Format::Repeat { min, max, content } => list(*content, min, Some(max))?,
            Format::Tag(tag) => tag.grammar()?,
            Format::TriggeredTags { triggers, tags, at_least_one, stop_after_first } => {
                Grammar::Tagged(Tagged {
                    tags: tags.into_iter().map(TagFormat::tag).collect::<Result<_>>()?,
                    triggers,
                    required: at_least_one,
                    many: !stop_after_first,
                    at_start: false,
                })
            }
            Format::TagsWithSeparator { tags, separator, at_least_one, stop_after_first } => {
                let tags = tags.into_iter().map(TagFormat::grammar).collect::<Result<_>>()?;
                let max = stop_after_first.then_some(1);
                let item = Box::new(Grammar::Any(tags));
                Grammar::List { item, separator, min: at_least_one as usize, max }
            }
        })
    }
}

impl Grammar {
    /// From a structural tag of xgrammar, `{"type": "structural_tag", ...}`, which SGLang and vLLM
    /// take: that with a `format`, or that of before, with `structures` and `triggers`.
    pub fn from_structural_tag(tag: &Value) -> Result<Grammar> {
        ensure!(tag["type"] == "structural_tag", "Not a form that is known: {}", tag["type"]);
        if tag["format"].is_null() {
            let legacy = Legacy::deserialize(tag).context("In the structural tag")?;
            let tags = legacy.structures.into_iter().map(|s| Tag {
                begin: s.begin,
                content: Grammar::JsonSchema(s.schema.unwrap_or(Value::Bool(true))),
                end: s.end,
            });
            return Ok(Grammar::Tagged(Tagged {
                tags: tags.collect(),
                triggers: legacy.triggers,
                required: legacy.at_least_one,
                many: true,
                at_start: false,
            }));
        }
        Format::deserialize(&tag["format"]).context("In the structural tag")?.grammar()
    }

    /// From the EBNF of llama.cpp and xgrammar: `root ::= "a" [0-9]+ | other`.
    ///
    /// Texts and sets of characters are cut from the answer one at a time, the longest that can be:
    /// a set repeated just before a text that it could write as well may be refused that text.
    pub fn from_ebnf(source: &str) -> Result<Grammar> {
        let tokens = tokens(source)?;
        // Any name may be used there, and only some here.
        let mut names: HashMap<&str, String> = HashMap::from([("root", "start".to_string())]);
        let starts = tokens.windows(2).filter_map(|two| match two {
            [Token::Name(name), Token::Is] => Some(*name),
            _ => None,
        });
        let rules: Vec<&str> = starts.collect();
        ensure!(rules.contains(&"root"), "No rule is named root");
        for name in rules {
            let next = format!("rule{}", names.len());
            names.entry(name).or_insert(next);
        }
        let mut lark = String::new();
        for (ix, token) in tokens.iter().enumerate() {
            match token {
                Token::Name(name) => {
                    let to = names.get(name).with_context(|| format!("No rule is named {name}"))?;
                    let new = tokens.get(ix + 1) == Some(&Token::Is);
                    lark += &format!("{}{to} ", if new { "\n" } else { "" });
                }
                Token::Is => lark += ": ",
                Token::Text(text) => lark += &format!("{} ", serde_json::to_string(text)?),
                Token::Set(set) => {
                    lark += &format!("/{set}/ ");
                }
                Token::Other(sign) => {
                    // Repetitions follow what they repeat.
                    if !matches!(sign, '|' | '(' | ')') {
                        lark.truncate(lark.trim_end_matches(' ').len());
                    }
                    lark.push(*sign);
                    lark.push(' ');
                }
                Token::Times(times) => {
                    lark.truncate(lark.trim_end_matches(' ').len());
                    lark += &format!("{{{times}}} ");
                }
            }
        }
        Ok(Grammar::Lark(lark.trim_start().to_string()))
    }
}

#[derive(Debug, PartialEq)]
enum Token<'s> {
    Name(&'s str),
    Is,
    Text(String),
    /// A regular expression: a set of characters, repeated or not.
    Set(String),
    Other(char),
    /// `m`, `m,` or `m,n`.
    Times(String),
}

fn tokens(source: &str) -> Result<Vec<Token<'_>>> {
    let mut tokens = vec![];
    let mut left = source;
    while let Some(c) = left.chars().next() {
        let named = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
        match c {
            _ if c.is_whitespace() => left = left.trim_start(),
            '#' => left = left.split_once('\n').map_or("", |(_, after)| after),
            ':' => {
                left = left.strip_prefix("::=").context("A colon alone")?;
                tokens.push(Token::Is);
            }
            '"' => {
                let (text, after) = text(&left[1..])?;
                tokens.push(Token::Text(text));
                left = after;
            }
            '[' | '.' => {
                let mut set;
                (set, left) = match c {
                    '.' => ("(.|\\n)".to_string(), &left[1..]),
                    _ => characters(&left[1..])?,
                };
                // Together with the times it comes, it is one word rather than many.
                if let Some(sign) = left.chars().next().filter(|c| matches!(c, '*' | '+' | '?')) {
                    set.push(sign);
                    left = &left[1..];
                } else if let Some((times, after)) = times(left)? {
                    set += &format!("{{{times}}}");
                    left = after;
                }
                tokens.push(Token::Set(set));
            }
            '{' => {
                let (times, after) = times(left)?.context("Not a number of times")?;
                tokens.push(Token::Times(times));
                left = after;
            }
            '|' | '(' | ')' | '*' | '+' | '?' => {
                tokens.push(Token::Other(c));
                left = &left[1..];
            }
            _ if named(c) => {
                let end = left.find(|c| !named(c)).unwrap_or(left.len());
                tokens.push(Token::Name(&left[..end]));
                left = &left[end..];
            }
            _ => bail!("\"{c}\" has no place in a grammar"),
        }
    }
    Ok(tokens)
}

/// A set of characters up to its closing bracket, as a regular expression, and what follows.
fn characters(source: &str) -> Result<(String, &str)> {
    let (mut set, mut escaped) = ("[".to_string(), false);
    for (at, c) in source.char_indices() {
        if c == ']' && !escaped {
            return Ok((set + "]", &source[at + 1..]));
        }
        // These mean something else there.
        if !escaped && matches!(c, '[' | '&' | '~' | '/') {
            set.push('\\');
        }
        escaped = c == '\\' && !escaped;
        set.push(c);
    }
    bail!("A set of characters without an end")
}

/// The number of times written between braces at the start of `source`, and what follows.
fn times(source: &str) -> Result<Option<(String, &str)>> {
    let Some(inside) = source.strip_prefix('{') else { return Ok(None) };
    let (times, after) = inside.split_once('}').context("A brace without an end")?;
    let times: String = times.chars().filter(|c| !c.is_whitespace()).collect();
    let good = times.split(',').count() <= 2 && times.starts_with(|c: char| c.is_ascii_digit());
    ensure!(good && times.chars().all(|c| c.is_ascii_digit() || c == ','), "{{{times}}}");
    Ok(Some((times, after)))
}

/// A text up to its closing quote, and what follows.
fn text(source: &str) -> Result<(String, &str)> {
    let mut text = String::new();
    let mut chars = source.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '"' => return Ok((text, &source[at + 1..])),
            '\\' => {
                let (at, c) = chars.next().context("A text without an end")?;
                let digits = match c {
                    'x' => 2,
                    'u' => 4,
                    'U' => 8,
                    _ => 0,
                };
                text.push(match c {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    _ if digits > 0 => {
                        let code = source.get(at + 1..at + 1 + digits).context("A short code")?;
                        chars.nth(digits - 1);
                        let code = u32::from_str_radix(code, 16).context("Not a code")?;
                        char::from_u32(code).context("Not a character")?
                    }
                    other => other,
                });
            }
            _ => text.push(c),
        }
    }
    bail!("A text without an end")
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Told, text as is};
    use super::*;
    use serde_json::json;

    /// Whether a grammar takes a text, whole.
    fn takes(grammar: &Grammar, text: &str) -> bool {
        Told::new(grammar, false, "").takes(text)
    }

    #[test]
    fn ebnf() {
        let source = r#"
            # What is said of it.
            root ::= sign? int-part ("." [0-9]{1,2})? tail | "[\"\x41\u00e9\n]"
            int-part ::= "0" | [1-9] [0-9]*   # no zero before
            sign ::= [+/\]&-]
            tail ::= (" " unit){0,2}
            unit ::= "km" | [^a-z \n]+ | "."
                   | "é"
        "#;
        let grammar = Grammar::from_ebnf(source).unwrap();
        for good in ["0", "-12.5 km", "/7 km KM", "]3.14", "1 é", "&1", "[\"Aé\n]"] {
            assert!(takes(&grammar, good), "{good}");
        }
        for bad in ["", "01", "1.", "1.234", "1 km km km", "x", "1 k", "[\"A"] {
            assert!(!takes(&grammar, bad), "{bad}");
        }
        for bad in [
            "a ::= \"a\"",
            "root ::= b",
            "root ::= \"a",
            "root ::= [a",
            "root = \"a\"",
            "root ::= \"a\"{x}",
            "root ::= \"\\x4\"",
            "root ::= \"é\\u00é9\"",
        ] {
            assert!(Grammar::from_ebnf(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn structural_tags() {
        let of = |format: Value| {
            Grammar::from_structural_tag(&json!({"type": "structural_tag", "format": format}))
        };
        let digit = json!({"type": "regex", "pattern": "[0-9]"});
        let tag = |name: &str| json!({"type": "tag", "begin": name, "content": digit, "end": ";"});
        let sequence = |elements: Value| json!({"type": "sequence", "elements": elements});
        let grammar = of(sequence(json!([
            {"type": "optional", "content": {"type": "const_string", "value": "a"}},
            {"type": "repeat", "min": 1, "max": 2, "content": digit},
            {"type": "or", "elements": [{"type": "grammar", "grammar": "root ::= \"b\""}, tag("c")]},
            {"type": "star", "content": {"type": "const_string", "value": "d"}},
            {"type": "json_schema", "json_schema": {"type": "boolean"}},
        ])))
        .unwrap();
        for (text, good) in [
            ("a1btrue", true),
            ("12c3;ddfalse", true),
            ("123btrue", false),
            ("a1ctrue", false),
            ("btrue", false),
            ("1b", false),
        ] {
            assert_eq!(takes(&grammar, text), good, "{text}");
        }
        let tags = json!({"type": "tags_with_separator", "tags": [tag("x"), tag("y")],
                          "separator": ",", "at_least_one": true});
        let grammar = of(tags).unwrap();
        assert!(takes(&grammar, "x1;,y2;") && !takes(&grammar, "") && !takes(&grammar, "x1;y2;"));
        let triggered = json!({"type": "triggered_tags", "triggers": ["<"], "tags": [tag("<x")],
                               "stop_after_first": true});
        let grammar = of(triggered).unwrap();
        let expected =
            Tag { begin: "<x".into(), content: Grammar::Regex("[0-9]".into()), end: ";".into() };
        let Grammar::Tagged(tagged) = &grammar else { panic!("{grammar:?}") };
        assert_eq!((&tagged.tags, tagged.many, tagged.required), (&vec![expected], false, false));
        assert!(takes(&grammar, "ab <x1;") && !takes(&grammar, "ab <y"));
        for bad in [
            json!({"type": "any_text"}),
            json!({"type": "regex", "pattern": "a", "excludes": ["b"]}),
            json!({"type": "tag", "begin": "a", "content": digit}),
        ] {
            assert!(of(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn structural_tags_of_before() {
        let tag = json!({"type": "structural_tag", "triggers": ["<f="], "structures": [
            {"begin": "<f=a>", "schema": {"type": "integer"}, "end": "</f>"},
            {"begin": "<f=b>", "end": "</f>"},
        ]});
        let grammar = Grammar::from_structural_tag(&tag).unwrap();
        for (text, good) in
            [("so <f=a>12</f> and <f=b>{\"a\": [1]}</f>", true), ("<f=a>x", false), ("<f=c", false)]
        {
            assert_eq!(takes(&grammar, text), good, "{text}");
        }
        assert!(Grammar::from_structural_tag(&json!({"type": "xml"})).is_err());
        assert_ne!(grammar, is("a"));
    }
}
