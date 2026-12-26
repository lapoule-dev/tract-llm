//! The server, over HTTP, with the model that `TRACT_LLM_MODEL` names: a Qwen in GGUF, for its
//! template to be there. Without a model this is skipped, and says so.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};

use serde_json::{Value, json};
use tract_llm::server::Server;
use tract_llm::{ChatTemplate, Engine, Model, Options};

/// Posts a request: the status, and the body.
fn post(to: SocketAddr, path: &str, body: &Value) -> (u16, String) {
    let body = body.to_string();
    let mut stream = TcpStream::connect(to).unwrap();
    write!(
        stream,
        "POST {path} HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_string())
}

fn serve() -> Option<SocketAddr> {
    let model =
        std::env::var_os("TRACT_LLM_MODEL").filter(|m| m.to_string_lossy().ends_with("gguf"));
    let Some(model) = model else {
        eprintln!("SKIPPED: no TRACT_LLM_MODEL in GGUF");
        return None;
    };
    let engine = Engine::new(Model::load_gguf(model, &Options::default()).unwrap()).unwrap();
    let template = ChatTemplate::guess(engine.model()).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            axum::serve(listener, Server::new(engine, template, "test").router()).await.unwrap()
        })
    });
    Some(address)
}

#[test]
fn over_http() {
    let Some(address) = serve() else { return };
    let ask = |question: &str, more: Value| {
        let mut body = json!({
            "messages": [{"role": "user", "content": question}], "temperature": 0, "max_tokens": 300,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(address, "/v1/chat/completions", &body)
    };
    let choice = |(status, body): (u16, String)| {
        assert_eq!(status, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()["choices"][0].clone()
    };
    let text = |answer| choice(answer)["message"]["content"].clone();
    let tool = json!({"type": "function", "function": {
        "name": "get_weather", "description": "Tells the weather of a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    }});

    // Tools, at once and as they come.
    let weather = "What is the weather in Oslo?";
    let found = choice(ask(weather, json!({"tools": [tool]})));
    assert_eq!(found["finish_reason"], "tool_calls");
    // Nothing, or what the model said before it called.
    assert_ne!(found["message"]["content"], "");
    let call = &found["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "get_weather");
    let oslo = |arguments: &str| {
        assert_eq!(serde_json::from_str::<Value>(arguments).unwrap(), json!({"city": "Oslo"}));
    };
    oslo(call["function"]["arguments"].as_str().unwrap());
    let (_, events) = ask(weather, json!({"tools": [tool], "stream": true}));
    let events = events.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|e| *e != "[DONE]");
    let events: Vec<Value> = events.map(|e| serde_json::from_str(e).unwrap()).collect();
    let calls = events.iter().filter_map(|e| e["choices"][0]["delta"]["tool_calls"].get(0));
    let calls: Vec<&Value> = calls.collect();
    assert!(calls[0]["id"].is_string() && calls[0]["function"]["name"] == "get_weather");
    let arguments = calls.iter().filter_map(|c| c["function"]["arguments"].as_str());
    oslo(&arguments.collect::<String>());
    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
    // The conversation goes on with what the tool said.
    let messages = json!([{"role": "user", "content": weather}, found["message"],
        {"role": "tool", "tool_call_id": call["id"], "content": "Snow, -7 degrees."}]);
    let after = text(ask("", json!({"tools": [tool], "messages": messages})));
    assert!(after.as_str().unwrap().contains('7'), "{after}");
    // Whether it wants to or not.
    let hi = "Say hi.";
    let forced = choice(ask(hi, json!({"tools": [tool], "tool_choice": "required"})));
    assert_eq!(forced["message"]["tool_calls"][0]["function"]["name"], "get_weather");
    let none = choice(ask(weather, json!({"tools": [tool], "tool_choice": "none"})));
    assert_eq!(none["message"]["tool_calls"], Value::Null);

    // Forms.
    let number = "Write this number and nothing else: 1789";
    assert_eq!(text(ask(number, json!({"regex": "[0-9]{4}"}))), "1789");
    assert_eq!(text(ask(number, json!({"ebnf": "root ::= [0-9]{4} \"!\""}))), "1789!");
    let outputs = json!({"structured_outputs": {"choice": ["in 1515", "in 1789"]}});
    assert_eq!(text(ask(number, outputs)), "in 1789");
    let thought = choice(ask(
        number,
        json!({"regex": "[0-9]{4}", "chat_template_kwargs": {"enable_thinking": true}, "max_tokens": 900}),
    ));
    assert_eq!(thought["message"]["content"], "1789");
    assert!(thought["message"]["reasoning_content"].as_str().unwrap().len() > 20);

    // A choice by probability.
    let body = json!({"messages": [{"role": "user", "content": number}],
                      "choices": ["1515", "1789", "1914"], "method": "greedy_token_selection"});
    let (status, body) = post(address, "/v1/choices", &body);
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((status, &body["choice"], &body["index"]), (200, &json!("1789"), &json!(1)));

    // What cannot be done is refused, and told why.
    for (more, why) in [
        (json!({"regex": "("}), ""),
        (json!({"regex": "a", "ebnf": "root ::= \"a\""}), "one form"),
        (json!({"regex": "a", "tools": [tool]}), "Either tools"),
        (json!({"tool_choice": "required"}), "No tools"),
        (json!({"tools": [tool], "tool_choice": {"function": {"name": "f"}}}), "No such tool"),
        (json!({"tools": [{"type": "function", "function": {"name": "a\"b"}}]}), "cannot name"),
        (json!({"response_format": {"type": "xml"}}), "xml"),
        (json!({"n": 2}), "not supported"),
    ] {
        let (status, body) = ask(hi, more.clone());
        assert!(status == 400 && body.contains(why), "{more}: {status} {body}");
    }
}
