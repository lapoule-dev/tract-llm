# tract-llm

LLMs for Rust: a crate that runs a language model inside your application, on
[tract](https://github.com/valdo404/tract). No Python, no C++ library, no server to run beside.

```rust
use tract_llm::{ChatTemplate, Engine, Grammar, Message, Model, Options, Request};

let model = Model::load_gguf("model.gguf", &Options::default())?;
let template = ChatTemplate::guess(&model)?;
let engine = Engine::new(model)?;

let prompt = template.prompt(&[Message::new("user", "Tell me about Paris.")], Some(false))?;
let request = Request { grammar: Some(Grammar::json_object()), ..Request::new(prompt) };
let answer = engine.generate(&request, |text| {
    print!("{text}");
    std::ops::ControlFlow::Continue(())
})?;
```

## What it does

- **Models in GGUF**, the format of llama.cpp: the families of Llama (Mistral among them), Qwen 2,
  Qwen 3, Gemma 1 and 3, Phi 3 and 4, Granite, and the mixtures of experts of Mixtral, Qwen 3 and
  Granite, in all formats of weights but IQ1 and ternary ones, their positions stretched by YaRN
  or not. The file is all there is to have, or the first of its parts if it has several: the
  tokenizer and the chat template are in it. Models in the NNEF of tract load too, with
  `Model::load`.
- **Weights multiplied in integers**, with AVX-512 VNNI and AMX on x86, SDOT and I8MM on ARM, and
  kept on huge pages on Linux.
- **Speculative decoding with no second model**: what followed the same words before, in the prompt
  or in the answer, is guessed to follow again, and checked several tokens at once. The answer is
  the same, token for token. See `Request::guesses`.
- **Many requests at once.** A request joins those being answered as soon as there is room, and
  leaves when it is over: `Engine::generate` may be called from any number of threads. The model
  reads its weights once for all of them. Long prompts are read by parts, for the answers being
  written never to stop for long. Each request gets the text it would get alone. See `Limits`.
- **Keys and values grown in place**, in 16 bits: writing a token does not copy those before.
- **Prompts that start alike are read once.** A tree of the prompts seen keeps their keys and
  values within a budget of memory, as the RadixAttention of SGLang does. Requests that come
  together and start alike wait for the first of them to read what they share.
- **Answers held to a JSON schema**, a regular expression or a grammar. Tokens that can only be
  what they are do not wait for the model. The model may reason first, freely: the form starts after
  its reasoning. A form may also start at a tag only, in the middle of a free text. Grammars are kept
  compiled for the requests that come with the same.
- **Tools**, for the models that call them as Qwen, Llama 3, xLAM 2 or MiniCPM 5 do. Arguments are
  held to the schema of the tool. An `Agent` runs the tools the model asks for, yours in Rust or those
  of MCP servers over stdio, until it can answer.
- **The most likely of several texts**, with `Engine::choose`: nothing is written, and the three ways
  of SGLang to compare texts of several lengths are there.
- Temperature, top-k, top-p, min-p, repetition penalty, seed.
- Chat templates of `tokenizer_config.json`.
- With the feature `server`: the chat completions of the API of OpenAI, streamed or not, with tools
  and `response_format`, and a page to chat. `regex`, `ebnf`, `structural_tag` and
  `structured_outputs` are taken as SGLang and vLLM name them. `/v1/choices` chooses among texts.
  Everything is in one program.

```sh
cargo run --release --features server -- chat  model.gguf
cargo run --release --features server -- serve model.gguf --listen 0.0.0.0:8080
cargo run --release --features server -- ask   model.gguf "Why is the sky blue?"
cargo run --release --features server -- bench model.gguf --requests 8
# With the tools of an MCP server. Each call is asked for before it runs, unless `--yes` is given.
cargo run --release --features server -- chat  model.gguf --mcp "npx -y @modelcontextprotocol/server-filesystem ."
```

The server has no password: listen beyond `127.0.0.1` only on a network you trust.

## How fast

Qwen3-1.7B on 4 threads of a shared Xeon at 2.3 GHz (AVX-512, VNNI, AMX), in tokens per second for
all the requests together, each with 512 tokens to read and 64 to write. tract-llm and llama.cpp:
median (lowest to highest) of 5 runs spread between the others, which ran once unless said:

| | read, 1 request | write, 1 request | read, 8 requests | write, 8 requests |
|---|---|---|---|---|
| tract-llm, weights in Q4_0 | 689 (680 to 717) | **35.7** (33.3 to 36.2) | 723 (666 to 733) | 99.5 (95.9 to 101.5) |
| llama.cpp on huge pages, Q4_0 | 293 (282 to 298) | 32.4 (30.1 to 32.8) | 298 (273 to 300) | 68.2 (58.4 to 69.0) |
| SGLang, 8 bits | **1611** | 16.7 | 1464 | 82.3 |
| vLLM, 8 bits | 1604 | 18.0 | **1697** | **118.0** |
| vLLM, 4 bits (AWQ) | 886 | 23.5 | 903 | 101.3 |
| vLLM, 16 bits (twice) | 1075, 1076 | 11.9, 11.9 | 1081, 1127 | 68.8, 81.5 |

- Against llama.cpp: reads 2.4 times as fast, writes 8 answers 1.5 times as fast, and one answer
  1.1 times as fast. Writing one answer waits for the memory, whoever does it.
- **vLLM and SGLang with weights in 8 bits still read more than twice as fast, and vLLM writes 8
  answers 1.2 times as fast.** Their weights take twice the memory, and one answer is written at half
  the speed.

The machine is shared, and slow or fast by the hour: on other days llama.cpp wrote one answer at 18
tokens per second there, and tract-llm at 25 to 28. Only compare numbers of the same table. vLLM ran
without its warm-up (`enable_jit_warmup=False`), which takes more memory than the 16 GB there are.

Files in GGUF, the same for both, on one of the slower days: the two in turn, median (lowest to
highest) of 3 runs, 512 tokens to read and 64 to write. llama.cpp on huge pages:

| | | read, 1 request | write, 1 request | read, 8 requests | write, 8 requests |
|---|---|---|---|---|---|
| Qwen3-1.7B, Q4_0 | tract-llm | **641** (375 to 768) | **30.4** (21.4 to 34.1) | **668** (531 to 732) | **90.8** (72.7 to 95.2) |
| | llama.cpp | 237 (181 to 292) | 24.2 (17.5 to 27.2) | 219 (184 to 278) | 51.5 (47.0 to 55.2) |
| Qwen3-1.7B, Q4_K_M | tract-llm | **681** (530 to 742) | **28.5** (24.9 to 29.1) | **638** (444 to 678) | **77.6** (60.7 to 87.4) |
| | llama.cpp | 270 (213 to 328) | 15.1 (13.2 to 21.5) | 238 (201 to 283) | 41.2 (40.4 to 42.3) |
| Qwen3-4B, Q4_K_M | tract-llm | **245** (208 to 286) | **12.9** (11.8 to 14.4) | **263** (242 to 265) | **41.1** (39.6 to 43.5) |
| | llama.cpp | 88 (85 to 97) | 7.7 (7.1 to 8.0) | 101 (97 to 110) | 23.4 (21.9 to 24.5) |
| Qwen3-8B, Q4_K_M | tract-llm | **160** (143 to 160) | **7.5** (6.7 to 7.5) | **161** (once) | **30.4** (once) |
| | llama.cpp | 63 (45 to 66) | 5.1 (4.2 to 5.1) | 57 (once) | 18.5 (once) |

Through the server, on one of the slower days and before reading was made faster, short questions with
answers of 100 tokens, all sent at once:

| requests at once | written per second, in all | between two tokens of an answer, median |
|---|---|---|
| 1 | 31 | 30 ms |
| 8 | 87 | 85 ms |
| 16 | 135 | 112 ms |

Guessing, on answers of 76 to 220 tokens, twice each:

| | one by one | with guesses |
|---|---|---|
| rewriting a class of Python with types | 29.4 and 31.9 | 48.6 and 49.8 |
| six persons of a text as JSON | 29.8 and 32.8 | 28.1 and 32.3 |
| why the sky is blue | 31.4 and 32.5 | 32.6 and 31.3 |

It helps where the answer takes up the prompt, and costs next to nothing elsewhere.

`tract-llm bench --profile` tells where the time goes. A model made to compute in 16 bits is computed
in 32, see `Options::f32`. Nothing was measured on ARM yet: its kernels are tested under emulation only.

## What it does not do yet

- Of GGUF: other families (Gemma 2 and 4, DeepSeek...). Such a file is refused, and told why.
- Weights in Q2_K, Q3_K, Q5_0, Q5_1 and IQ are kept in 8 bits once loaded: the file is smaller, not
  what the model takes in memory.
- Layers that see a number of tokens back only, as those of Gemma 3, keep the keys and values of all
  tokens, and read those they see. The long factors of Phi, past its first length, are not used.
- Weights multiply in integers with AVX-512 VNNI or AMX on x86, and SDOT or I8MM on ARM. Other
  processors, such as that of the Raspberry Pi 4, read them as floats, which is slower.
- Beyond `Limits::caches`, requests wait: none of those being answered is put aside for another.
- MCP servers are reached over stdio only, not over HTTP, and the server does not run tools itself:
  it hands calls to its client, as the API of OpenAI does.
- Tools or a form for the answer, not both in one request. No `stop` nor `n` in the API.
- No draft model for the speculative decoding, no LoRA.
- No GPU: the CUDA and Metal of tract are not used.

## Tests

```sh
cargo test --features server
```

The tests of `tests/model.rs` and `tests/server.rs` need a model, Qwen3 or another in ChatML, and are skipped without:
`TRACT_LLM_MODEL=model.gguf cargo test --release`. With `TRACT_LLM_VOCABS`, the folder `models` of the
sources of llama.cpp, tokenizers are held to its vocabularies and to the tokens it expects of them.

The code is in Rust. The kernels of tract are in assembly, which needs a C compiler to build.

## Reference

vLLM and SGLang are what this crate measures itself against. Their sources are submodules, at the
versions measured, to read and to compare with: nothing is built from them, and neither a clone nor
cargo fetches them. To have them:

```sh
git submodule update --init --checkout
```

## Licence

MIT, see `LICENSE`. tract is under its own: MIT or Apache 2.0.
