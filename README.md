# tract-llm

LLMs for Rust: a crate that runs a language model inside your application, on
[tract](https://github.com/valdo404/tract). No Python, no C++ library, no server to run beside.

```rust
use tract_llm::{ChatTemplate, Engine, Grammar, Message, Model, Options, Request};

let model = Model::load("model.nnef.tgz", "tokenizer.json", &Options::default())?;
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

- **4-bit weights multiplied in integers**, with AVX-512 VNNI and AMX on x86, SDOT on ARM, and kept
  on huge pages on Linux.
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
  what they are do not wait for the model.
- Temperature, top-k, top-p, min-p, repetition penalty, seed.
- Chat templates of `tokenizer_config.json`.
- With the feature `server`: the chat completions of the API of OpenAI, streamed or not, and a
  page to chat. Everything is in one program.

```sh
cargo run --release --features server -- chat  model.nnef.tgz tokenizer.json
cargo run --release --features server -- serve model.nnef.tgz tokenizer.json --listen 0.0.0.0:8080
cargo run --release --features server -- ask   model.nnef.tgz tokenizer.json "Why is the sky blue?"
cargo run --release --features server -- bench model.nnef.tgz tokenizer.json --requests 8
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

- Models are read in the NNEF of tract only, not in GGUF.
- Models whose attention looks back a fixed number of tokens only are answered one request at a time.
- Beyond `Limits::caches`, requests wait: none of those being answered is put aside for another.
- No draft model for the speculative decoding, no tools, no LoRA.
- No GPU: the CUDA and Metal of tract are not used.

## Tests

```sh
cargo test --features server
```

The tests of `tests/model.rs` need a model, Qwen3 or another in ChatML, and are skipped without:
`TRACT_LLM_MODEL=model.nnef.tgz TRACT_LLM_TOKENIZER=tokenizer.json cargo test --release`.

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
