# LLM anywhere: plan and leads

As of 28 December 2026. Nothing here has been started unless the text says so.

## 1. The idea

One Rust program, built on tract, that runs a large language model **wherever there is room for
it**: inside an application, on a PC, across a few ordinary machines, on Cloud Run or on
Kubernetes. It **finds out what it is running on and configures itself**. CPU first, GPUs next.

What existing engines do badly, and what this one is for:

- being embedded as a Rust crate;
- spreading a model over ordinary machines with no GPU;
- shutting down when nobody uses it;
- mixing CPU and GPU, in one machine or across several;
- choosing their own settings.

### Where the figures come from

| Mark | Meaning |
|---|---|
| **[M]** | measured for this plan on a 4 vCPU Xeon VM, one operator or kernel alone |
| **[P]** | published by someone else, not reproduced |
| **[E]** | estimated by calculation, to be checked |

Mistral 5 and Qwen4 have not been run whole on tract yet.

## 2. Principles

1. **One program, N slices.** Each copy loads a run of layers. One slice is the ordinary case.
2. **A transport that can be swapped:** gRPC, plain TCP or UDP, with the same messages.
3. **Generic parts go to tract** (kernels, operators); **serving stays in tract-llm** (loading,
   caches, conversations, tools, distribution, configuration).
4. **No engine for a single model.** It would have to be written again for the next one.
5. **Measure at every step,** against llama.cpp, and against SGLang and vLLM where they apply.
6. **No setting is required, every setting can be forced,** and the program says why it chose.

## 3. The plan

### A. Speed on CPU

| | Step | Where | Done when |
|---|---|---|---|
| A1 | Rewrite the recurrent layer and its short convolution | tract | 153 ms → a few ms per token, same results |
| A2 | 4-bit kernels (AVX2 first), then 3-bit ones | tract | faster than llama.cpp on the same weights |
| A3 | Qwen4-35B-A3B in 4 bits | tract-llm | right answers on a 32 GB machine |
| A4 | Guess the next tokens with the head shipped with the model | tract-llm | about 1.5× in writing |

### B. Distribution

| | Step | Where | Done when |
|---|---|---|---|
| B1 | Qwen3 in N slices joined by gRPC | tract-llm | same tokens as the whole model, with 1, 2 and 4 slices |
| B2 | Recovery after a cut | tract-llm | a slice goes down, the conversation goes on |
| B3 | Cloud Run: 4 services woken together | deployment | wakes, answers and shuts down by itself |
| B4 | Kubernetes, with LeaderWorkerSet | deployment | a group of pods answers and restarts |
| B5 | Our own operator, applying D | new repository | places layers, routes conversations, adds groups |

### C. Both together

| | Step | Needs | Done when |
|---|---|---|---|
| C1 | Mistral 5 Nano on two 32 GB machines | A1–A3, B1, B2 | ~7 tokens/s, ~10 with A4 [E] |
| C2 | Nano on Cloud Run and Kubernetes | C1, B3–B5 | same answers as locally |
| C3 | Share every layer between machines, over UDP | C1 | ~16 tokens/s with A4 [E] |
| C4 | Mistral 5 Flash on several large GPUs | C2, CUDA support | the final aim of distribution |

### D. The orchestrator that configures itself

| | Step | Needs | Done when |
|---|---|---|---|
| D1 | Describe the machine and the model, predict memory and speed | – | within 20 % of what is measured, on Qwen3 |
| D2 | Choose the settings on one machine | D1 | as fast as the best settings found by hand, within 10 % |
| D3 | Choose the slices and the transport over N machines | D2, B1 | the same, on unequal machines |
| D4 | Drive Cloud Run and Kubernetes | D3, B3, B4 | one description of the need, both deployed |
| D5 | Adapt while running | D3, B2 | a machine joins or leaves, with no setting changed by hand |

A, B and D1–D2 move independently of one another.

### Where to stop and think

- **After A3:** if Qwen4 is not clearly faster than llama.cpp, fix that before going on.
- **After D1:** if predictions stay far from measurements, choose by short trials instead.
- **Before C3:** measure a real exchange between the machines. Above about 0.5 ms, stay at C1.

## 4. The orchestrator

You give it **a model and a need**; it works out the rest. This is a direction, not a design yet.

```
tract-llm serve <model> --aim latency|throughput|cost
```

### What it does

1. **Looks at the machines.** Cores, fast and slow ones, instruction sets, free memory, GPUs. It
   *measures* what decides speed: memory bandwidth, and the delay and rate between machines.
2. **Reads the model.** The header of the file is enough: size of each layer, bytes read per
   token, share of the experts, state to keep per conversation.
3. **Predicts.** For each possible layout: does it fit, how fast does it read and write, what does
   it cost.
4. **Chooses, and says why.**
5. **Checks with a short run,** and corrects its predictions with what it measured.
6. **Adapts** when a machine or the load changes, between conversations and not in the middle of
   one.

### What it decides

| Setting | Decided by |
|---|---|
| Number of slices, and which layers go where | memory and speed of each machine |
| Slices, or layers shared between machines | delay measured between them |
| gRPC, TCP or UDP | what the host allows, then the delay |
| Precision of the core and of the experts | memory, and what the processor computes fast |
| What sits on the GPU, what stays on the CPU | memory of the GPU, experts most used |
| Threads and how work is dealt out | fast and slow cores |
| Number of tokens guessed | how many are accepted |
| Size of prompt chunks, conversations at once | memory left |
| Number of groups | load, and the budget given |

### What it predicts with

The estimates of this document were made this way, by hand:

- **writing:** the bytes read per token over the memory bandwidth, or the computing time if it is
  longer, plus exchanges × delay;
- **reading a prompt:** computing time, over the number of slices working at once;
- **memory:** weights of the slice, state of the conversations, buffers, system.

### What it must not do alone

- **Lower quality silently.** Going down in precision is shown, with a floor that can be set.
- **Spend money** beyond a budget given beforehand.
- **Change its mind all the time.** It only moves for a gain worth the reload.

## 5. The models

| Model | Size | Why |
|---|---|---|
| Qwen3 (small ones) | a few GB | read by tract-llm today; carries B and D |
| gpt-oss-20b | 13 to 16 GB | simple, fits a 32 GB machine, no recurrent layer |
| **Qwen4-35B-A3B** | ~20 GB in 4 bits [E] | fits one machine, shares parts with Mistral 5 |
| **Mistral 5 Nano** | 40 GB in 3.25 bits | good at agent work; 47 to 48 GB of memory in all [E] |
| Mistral 5 Flash | 125 to 233 GB | the one case where distributing over GPUs is needed |

**Licence:** opening Mistral 5 to third parties takes a commercial agreement with Mistral.

### What Mistral 5 asks of tract

| Operator | tract today, per token | Rewritten | |
|---|---|---|---|
| Recurrent layer (32 layers) | 136 ms [M] | 0.65 to 3 ms [M] | A1 |
| Short convolution | 17 ms [M] | 0.34 ms [M] | A1 |
| Attention over 2,048 tokens (8 layers) | 16 ms [M] | 2 to 4 ms [E] | |
| Running the experts, their computation aside | 6 ms [M] | 1 to 2 ms [E] | |
| Best 2,048 tokens out of 32,000 | 12 ms [M] | 0.4 ms [M] | |
| Scoring the 32,000 past tokens | missing | 1.2 ms in 8 bits [M] | |
| Mixing streams, choosing experts, norms | ~1 ms [M] | – | nothing to gain |

Also missing:

- the index of past tokens, and reading only the tokens chosen;
- experts chosen from one vector and fed another, of different sizes (3,072 and 768);
- the ceiling of 16 in the activation;
- in tract-llm, any memory other than that of attention.

## 6. Going faster on CPU

Once the operators are rewritten, **reading the weights from memory is the limit**.

| Lead | Expected gain | Verdict |
|---|---|---|
| Keep weights compressed (tract-llm turns the smallest formats into 8 bits) | read less than half [E] | A2 |
| Core in 4 bits, experts in 3 | keeps 3-bit decoding from being the limit on AVX2 | A2 |
| Guess tokens | 1.5× [P] | A4 |
| Deal work out to cores as they finish | 1.38× on a CPU with fast and slow cores [P] | with A3 |
| Skip the zeros of the activation | 15 to 18 % [E] | after A3; not seen in the reference engine |
| Large pages, weights in the order they are read | a few % [E] | after A3 |
| Fuse several layers in one kernel | 10 to 15 % in all [E] | not a priority |
| Prefetch experts by instruction | a **loss** of 6 to 67 % [P] | avoid |
| 2-bit formats | faster, lower quality | only when memory is short |
| 1 bit | much lower quality, unless trained for it | set aside |

Trial AVX-512 kernels against the AVX2 ones of llama.cpp, on one core, in billions of 3-bit weights
per second [M]: 11 → 21 when writing, 8–11 → 113–122 when reading. On a whole model, expect
1.5 to 2.5× and 3 to 5× [E].

### The engine to beat

[me](https://github.com/haschka/me), by Thomas Haschka: written in C, CPU only, for Mistral 5 Nano
alone, under the MIT licence. On a Core Ultra 7 265 with 128 GB of DDR5 [P]:

| tokens/s | me | llama.cpp |
|---|---|---|
| Writing, tokens guessed | 20.9 | 9.2 |
| Writing | 13.4 | 5.4 |
| Reading a prompt | 275 | 72 |

Its journal, `ideas.md`, says what works and what fails. We take its ideas and its measurements;
any code ported would keep its copyright notice.

### Speeds aimed at for Nano on one 64 GB machine [E]

| Machine | Writing | Tokens guessed |
|---|---|---|
| 4 cores, DDR4 | 7 to 8 tokens/s | 10 to 13 |
| 8 cores, DDR5 | 13 to 15 | ~20 |
| Core Ultra 7, fast DDR5 | 17 to 20 | 25 to 30 |

## 7. Spreading a model

| Split | Exchanges per token | Effect | Network |
|---|---|---|---|
| **By slices of layers** | 1 per slice | the model fits; prompts read almost N times faster; writing no faster | gRPC is enough |
| **Inside layers** | 72 | writing goes faster too | under 0.5 ms, local network |
| **Experts apart** | ~40 | experts and core work at the same time | local network |
| **Reading and writing apart** | the state, once per prompt | a long prompt no longer holds up the others | high rate |
| **Islands** | depends on the island | sharing within a local network, slices between networks | mixed |

What travels, for Nano: about 18 KB per token between two slices (three streams, in 16 bits), 6 KB
per exchange inside a layer. The state of recurrent layers never travels.

### Transports

| | For | Note |
|---|---|---|
| **gRPC** | slices, Cloud Run, Kubernetes | one stream per conversation; prompts in chunks of 64 to 128 tokens |
| **TCP** | GPUs, where the network dominates | `TCP_NODELAY`, a lasting connection |
| **UDP** | sharing inside layers | local network only |
| **QUIC** | islands joined over the Internet | when the network loses packets |

Message considered for UDP: a 32-byte header (version, type, session, step, layer, part), aligned
data, a 16-byte seal, the answer standing for the acknowledgement. No general compression; go from
16 to 8 bits if the rate is short.

## 8. Where to host it

### One's own machines

- Two 32 GB machines are enough for Nano in 3 bits, 24 to 26 GB each [E].
- For layers shared between them, they should be alike, doing nothing else, and wired: 1 Gbit/s
  will do, 2.5 is better.

### Cloud Run

From its documentation: at most 8 vCPU and 32 GiB for a CPU instance, AVX2 the only extension
promised, 4 minutes to start, 60 minutes per request. No mention of receiving UDP was found.

| | Receives TCP | Shuts down by itself |
|---|---|---|
| Service | no (HTTP, HTTP/2, gRPC, WebSocket) | yes |
| Worker pool | yes, private network | no |
| Instance (preview) | yes, private network | to be checked |

Iowa prices, one conversation at a time; speeds are all [E]:

| Setup | Writing | Per hour | Per million tokens |
|---|---|---|---|
| **Qwen4-35B in 4 bits, 1 L4** | 60 to 80 tokens/s | ~$1.05 | ~$4 to 5 |
| **Nano, half an RTX PRO 6000** (preview) | ~100 | ~$1.70 | ~$5 |
| Nano, a whole RTX PRO 6000 | ~100 | ~$3.20 | ~$9 |
| Nano, 1 L4 and CPU memory | 25 to 40 | ~$1.40 | ~$10 to 16 |
| Nano, 4 CPU slices | 5 to 6 (~20 with four conversations) | ~$3 | ~$40 when full, ~$150 otherwise |
| Flash in 4 bits, 4 whole RTX PRO 6000 | 20 to 30 over gRPC, ~50 over TCP | ~$12.80 | ~$70 to 175 |

- **CPU on Cloud Run is for building the distribution,** not for saving money.
- **Splitting Nano over several GPUs slows it down:** the network dominates.
- **For permanent use,** a server rented by the month or one's own machines.

### Kubernetes

The operator would stand on [LeaderWorkerSet](https://github.com/kubernetes-sigs/lws), which already
handles groups of pods. It would add:

1. layers placed by the memory of the pods, as chosen by the orchestrator;
2. each conversation sent to the group that holds its cache;
3. conversations resumed after a failure;
4. whole groups added and removed;
5. real cores reserved.

vLLM and SGLang already spread a model over several GPUs: no point in doing the same again.

### Embedded

- A Rust crate in an application, a Raspberry Pi, WebAssembly.
- A graphical interface driven by the model (AG-UI): set aside for now.

## 9. Uses

**The poor man's agent.** On two machines, with C3: 30 s to 1 min per action, 8 to 15 min for a task of
15 actions [E]. Good for background work (sorting, extracting, watching, reporting), not for live
conversation or large code bases. What it takes:

- keep the state after the instructions on disk;
- cut the output of tools short;
- give the easy steps to a small model;
- hold tool calls to their JSON schema;
- stay at 3 bits: at 2.25 bits, Nano's score on programming tasks falls from 70.8 to 57.5 [P].

tract-llm already has tools, MCP, constrained JSON, the cache of prompts that start alike and many
conversations at once.

## 10. Later

- CUDA and Metal in tract-llm, then GPU and CPU mixed in one machine.
- Metal, CUDA and CPU machines in one group.
- LoRA, and speculative decoding with a second, small model.
- Compressing the cache of attention.
- Moving parts of tract-llm to tract: kernels and formats, the GGUF reader, the cache for several
  conversations.
- 1-bit and 2-bit kernels for x86, ARM, Metal and CUDA.

## 11. To be decided

1. Start with A1, B1 or D1, or several at once?
2. Which processors to aim at first? This sets the kernels of A2.
3. What budget for Cloud Run?
4. Which Kubernetes cluster for B4: existing, rented or local?
5. Is the orchestrator part of tract-llm, or a program of its own above it?

## Sources

- Mistral 5 Nano: [model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
  [3-bit version](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
- Engines by Thomas Haschka: [me](https://github.com/haschka/me),
  [qe2](https://github.com/haschka/qe2), [qe](https://github.com/haschka/qe)
- Cloud Run: [memory](https://docs.cloud.google.com/run/docs/configuring/services/memory-limits),
  [GPUs](https://docs.cloud.google.com/run/docs/configuring/services/gpu),
  [private network](https://docs.cloud.google.com/run/docs/configuring/vpc-direct-vpc),
  [containers](https://docs.cloud.google.com/run/docs/container-contract),
  [quotas](https://docs.cloud.google.com/run/quotas),
  [prices](https://cloud.google.com/run/pricing)
- Other work on CPUs: [SGLang and Intel](https://www.lmsys.org/blog/2025-07-14-intel-xeon-optimization),
  [HiNa-MoE](https://arxiv.org/pdf/2610.05123)
