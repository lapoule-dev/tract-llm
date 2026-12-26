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

Qwen3-1.7B on 4 threads of a shared Xeon at 2.3 GHz (AVX-512, VNNI, AMX), one request, tokens per
second. Median and (lowest to highest) of 10 runs of 512 tokens read and 64 written, in turn:

| weights in Q4_0 | read | write, one by one |
|---|---|---|
| llama.cpp, as it comes | 183 (168 to 268) | 19.3 (17.7 to 31.2) |
| llama.cpp, given huge pages (`-lm none`, `glibc.malloc.hugetlb=1`) | 184 (182 to 288) | 22.8 (21.8 to 23.0) |
| tract-llm | 269 (245 to 375) | 25.1 (23.1 to 30.3) |

The machine is shared, and slow or fast by the hour. llama.cpp has read 298 tokens per second and
written 33.5 on another day, and in one round of the day of this table it wrote faster than
tract-llm. Only compare numbers of the same table.

The four of them another day, in tokens per second for all the requests together, each request with
512 tokens to read and 64 to write. tract-llm and llama.cpp: median (lowest to highest) of 4 runs
spread between the others, which ran once:

| | read, 1 request | write, 1 request | read, 8 requests | write, 8 requests |
|---|---|---|---|---|
| tract-llm, weights in Q4_0 | 297 (259 to 397) | **28.2** (25.3 to 31.5) | 311 (277 to 370) | 58.0 (52.8 to 67.3) |
| llama.cpp on huge pages, Q4_0 | 188 (183 to 295) | 18.4 (18.1 to 23.4) | 184 (183 to 224) | 46.4 (44.5 to 62.0) |
| SGLang, 8 bits | 596 | 9.6 | 691 | 58.9 |
| vLLM, 8 bits | 891 | 9.6 | 668 | 43.2 |
| vLLM, 4 bits (AWQ) | 454 | 14.0 | 460 | 69.6 |
| vLLM, 16 bits | **1033** | 11.5 | **1120** | **77.5** |

**vLLM and SGLang read a prompt two to three times as fast, and vLLM writes 8 answers faster**;
tract-llm writes one answer faster than any. vLLM ran without its warm-up
(`enable_jit_warmup=False`), which takes more memory than the 16 GB of this machine.

Since then, keys and values are held in 16 bits (`Options::half_caches`). In turn with the version of
the table, 3 runs each: 8 requests are written at 71.5 tokens per second (65.1 to 72.5) rather than
56.6 (51.4 to 64.8), one at 26.2 rather than 25.6, and llama.cpp wrote 8 at 45.4.

Through the server, on short questions with answers of 100 tokens, all sent at once:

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

## Licence

MIT, see `LICENSE`. tract is under its own: MIT or Apache 2.0.
