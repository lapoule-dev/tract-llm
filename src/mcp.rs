//! Tools of others, through the Model Context Protocol: a program that is started here, and spoken
//! to by lines of JSON on its input and output.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};

use crate::Tool;

/// The version of the protocol that is asked for. A server may answer with one before.
const VERSION: &str = "2025-06-18";
const KNOWN: [&str; 4] = ["2025-11-25", VERSION, "2025-03-26", "2024-11-05"];
/// Lists of tools longer than this many pages are not to be trusted.
const PAGES: usize = 100;

/// A server of tools. It is stopped when this is dropped.
pub struct Server {
    link: Mutex<Link>,
    pub tools: Vec<Tool>,
    child: Option<Child>,
}

struct Link {
    /// Gone once the server is told to stop.
    input: Option<Box<dyn Write + Send>>,
    output: Receiver<String>,
    last: u64,
    patience: Duration,
}

impl Server {
    /// Starts a program with its arguments, and asks for its tools. It has `patience` for each
    /// answer.
    pub fn start(program: &str, arguments: &[&str], patience: Duration) -> Result<Server> {
        let mut child = Command::new(program)
            .args(arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("Starting {program}"))?;
        let input = child.stdin.take().context("No input")?;
        let output = child.stdout.take().context("No output")?;
        // From there on, the child is stopped whatever happens.
        let mut server = Server::link(output, input, patience);
        server.child = Some(child);
        server.greet().with_context(|| format!("Speaking to {program}"))?;
        Ok(server)
    }

    /// The same, with a server that runs already.
    pub fn over(
        output: impl Read + Send + 'static,
        input: impl Write + Send + 'static,
        patience: Duration,
    ) -> Result<Server> {
        let mut server = Server::link(output, input, patience);
        server.greet()?;
        Ok(server)
    }

    fn link(
        output: impl Read + Send + 'static,
        input: impl Write + Send + 'static,
        patience: Duration,
    ) -> Server {
        let (lines, received) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                let Ok(line) = line else { return };
                if lines.send(line).is_err() {
                    return;
                }
            }
        });
        let input: Option<Box<dyn Write + Send>> = Some(Box::new(input));
        let link = Link { input, output: received, last: 0, patience };
        Server { link: Mutex::new(link), tools: vec![], child: None }
    }

    fn greet(&mut self) -> Result<()> {
        let link = self.link.get_mut().unwrap_or_else(|e| e.into_inner());
        let info = json!({"name": "tract-llm", "version": env!("CARGO_PKG_VERSION")});
        let hello = json!({"protocolVersion": VERSION, "capabilities": {}, "clientInfo": info});
        let hello = link.ask("initialize", hello)?;
        let version = hello["protocolVersion"].as_str().unwrap_or_default();
        ensure!(KNOWN.contains(&version), "Version \"{version}\" of the protocol is not known");
        link.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        let mut page = json!({});
        for _ in 0..PAGES {
            let list = link.ask("tools/list", page)?;
            for tool in list["tools"].as_array().context("No list of tools")? {
                let function = json!({
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["inputSchema"],
                });
                let tool = json!({"type": "function", "function": function});
                self.tools.push(Tool::from_json(&tool)?);
            }
            match list["nextCursor"].as_str() {
                Some(next) => page = json!({"cursor": next}),
                None => return Ok(()),
            }
        }
        bail!("The list of tools has no end")
    }

    /// Runs a tool. What it says of its own failure is an error too.
    pub fn call(&self, name: &str, arguments: Value) -> Result<String> {
        let mut link = self.link.lock().unwrap_or_else(|e| e.into_inner());
        let result = link.ask("tools/call", json!({"name": name, "arguments": arguments}))?;
        let mut texts = vec![];
        for part in result["content"].as_array().into_iter().flatten() {
            match (part["type"].as_str(), part["text"].as_str()) {
                (Some("text"), Some(text)) => texts.push(text.to_string()),
                (Some("resource"), _) if part["resource"]["text"].is_string() => {
                    texts.push(part["resource"]["text"].as_str().unwrap_or_default().to_string())
                }
                (kind, _) => texts.push(format!("[{}: not a text]", kind.unwrap_or("unknown"))),
            }
        }
        if texts.is_empty() && !result["structuredContent"].is_null() {
            texts.push(result["structuredContent"].to_string());
        }
        let text = texts.join("\n");
        ensure!(result["isError"] != json!(true), "{text}");
        Ok(text)
    }
}

impl Link {
    fn send(&mut self, message: &Value) -> Result<()> {
        let input = self.input.as_mut().context("The server was told to stop")?;
        input.write_all(format!("{message}\n").as_bytes())?;
        Ok(input.flush()?)
    }

    fn ask(&mut self, method: &str, params: Value) -> Result<Value> {
        self.last += 1;
        let id = self.last;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        let end = Instant::now() + self.patience;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let line = self.output.recv_timeout(left).map_err(|e| match e {
                RecvTimeoutError::Timeout => anyhow!("No answer to {method} in time"),
                RecvTimeoutError::Disconnected => anyhow!("The server stopped before {method}"),
            })?;
            // Some print other things there.
            let Ok(message) = serde_json::from_str::<Value>(&line) else { continue };
            if message["method"].is_string() {
                // It may ask things too, and wait for an answer.
                if !message["id"].is_null() {
                    let mut answer = json!({"jsonrpc": "2.0", "id": message["id"]});
                    if message["method"] == "ping" {
                        answer["result"] = json!({});
                    } else {
                        answer["error"] = json!({"code": -32601, "message": "Not supported"});
                    }
                    self.send(&answer)?;
                }
            } else if message["id"] == json!(id) {
                if let Some(error) = message.get("error").filter(|e| !e.is_null()) {
                    bail!("{method}: {}", error["message"].as_str().unwrap_or("it failed"));
                }
                return Ok(message["result"].clone());
            }
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // The end of its input tells a server to stop.
        self.link.get_mut().unwrap_or_else(|e| e.into_inner()).input = None;
        let Some(child) = &mut self.child else { return };
        for _ in 0..20 {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server that answers each message with those `reply` gives, and what it heard.
    fn server(
        reply: impl Fn(&Value) -> Vec<Value> + Send + 'static,
    ) -> (Result<Server>, std::thread::JoinHandle<Vec<Value>>) {
        let (from_client, input) = std::io::pipe().unwrap();
        let (output, mut to_client) = std::io::pipe().unwrap();
        let heard = std::thread::spawn(move || {
            let mut heard = vec![];
            for line in BufReader::new(from_client).lines() {
                let message: Value = serde_json::from_str(&line.unwrap()).unwrap();
                for answer in reply(&message) {
                    writeln!(to_client, "{answer}").unwrap();
                }
                heard.push(message);
            }
            heard
        });
        (Server::over(output, input, Duration::from_millis(500)), heard)
    }

    fn result(to: &Value, result: Value) -> Value {
        json!({"jsonrpc": "2.0", "id": to["id"], "result": result})
    }

    fn usual(message: &Value) -> Vec<Value> {
        let text = |text: &str| json!({"type": "text", "text": text});
        match message["method"].as_str() {
            Some("initialize") => vec![result(message, json!({"protocolVersion": "2025-03-26"}))],
            Some("tools/list") if message["params"]["cursor"].is_null() => {
                let tool = json!({"name": "add", "description": "Adds.",
                                  "inputSchema": {"type": "object"}});
                vec![result(message, json!({"tools": [tool], "nextCursor": "2"}))]
            }
            Some("tools/list") => vec![result(message, json!({"tools": [{"name": "fail"}]}))],
            Some("tools/call") if message["params"]["name"] == "add" => {
                let content = json!([text("3"), {"type": "image", "data": ""}]);
                vec![
                    json!("Not for us"),
                    json!({"jsonrpc": "2.0", "method": "notifications/progress"}),
                    json!({"jsonrpc": "2.0", "id": "a", "method": "ping"}),
                    json!({"jsonrpc": "2.0", "id": "b", "method": "roots/list"}),
                    result(&json!({"id": 1}), json!("too late")),
                    result(message, json!({"content": content})),
                ]
            }
            Some("tools/call") if message["params"]["name"] == "fail" => {
                vec![result(message, json!({"content": [text("No.")], "isError": true}))]
            }
            Some("tools/call") if message["params"]["name"] == "unknown" => {
                let error = json!({"code": -32602, "message": "Unknown tool"});
                vec![json!({"jsonrpc": "2.0", "id": message["id"], "error": error})]
            }
            _ => vec![],
        }
    }

    #[test]
    fn lists_tools_and_runs_them() {
        let (server, heard) = server(usual);
        let server = server.unwrap();
        let names: Vec<&str> = server.tools.iter().map(|tool| &*tool.name).collect();
        assert_eq!(names, ["add", "fail"]);
        assert_eq!(server.call("add", json!({"a": 1})).unwrap(), "3\n[image: not a text]");
        for (name, error) in [("fail", "No."), ("unknown", "Unknown tool"), ("quiet", "in time")] {
            let found = server.call(name, json!({})).unwrap_err().to_string();
            assert!(found.contains(error), "{found}");
        }
        drop(server);
        let heard = heard.join().unwrap();
        let of = |id: &str| heard.iter().find(|m| m["id"] == id).unwrap();
        assert_eq!(of("a")["result"], json!({}));
        assert_eq!(of("b")["error"]["code"], -32601);
        assert_eq!(heard[1]["method"], "notifications/initialized");
        let call = heard.iter().find(|m| m["method"] == "tools/call").unwrap();
        assert_eq!(call["params"], json!({"name": "add", "arguments": {"a": 1}}));
    }

    #[test]
    fn servers_that_do_not_behave() {
        let endless = |message: &Value| match message["method"].as_str() {
            Some("tools/list") => vec![result(message, json!({"tools": [], "nextCursor": "1"}))],
            _ => usual(message),
        };
        assert!(server(endless).0.err().unwrap().to_string().contains("no end"));
        let old = |message: &Value| vec![result(message, json!({"protocolVersion": "1"}))];
        assert!(server(old).0.err().unwrap().to_string().contains("not known"));
        assert!(server(|_| vec![]).0.err().unwrap().to_string().contains("in time"));
        assert!(Server::start("no such program", &[], Duration::from_secs(1)).is_err());
    }
}
