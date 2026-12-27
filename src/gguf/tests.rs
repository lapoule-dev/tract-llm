use std::io::Cursor;

use tract_linalg::block_quant::{BlockQuant, Q4_0};
use tract_nnef::prelude::*;

use super::*;

/// Writes files, for want of any small enough to be kept with the code.
#[derive(Clone, Default)]
struct Writer {
    metadata: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
}

fn text(text: &str) -> Vec<u8> {
    [&(text.len() as u64).to_le_bytes(), text.as_bytes()].concat()
}

fn list(kind: u32, values: Vec<Vec<u8>>) -> Vec<u8> {
    let head = [&kind.to_le_bytes()[..], &(values.len() as u64).to_le_bytes()].concat();
    [head, values.concat()].concat()
}

impl Writer {
    fn set(&mut self, key: &str, kind: u32, value: Vec<u8>) {
        self.metadata.retain(|entry| entry.0 != key);
        self.metadata.push((key.into(), kind, value));
    }

    fn number(&mut self, key: &str, value: u32) {
        self.set(key, 4, value.to_le_bytes().into());
    }

    fn tensor(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensors.push((name.into(), shape.into(), 0, bytes));
    }

    fn bytes(&self) -> Vec<u8> {
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend((self.tensors.len() as u64).to_le_bytes());
        file.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, kind, value) in &self.metadata {
            file.extend([text(key), kind.to_le_bytes().into(), value.clone()].concat());
        }
        let mut data = vec![];
        for (name, shape, kind, bytes) in &self.tensors {
            file.extend(text(name));
            file.extend((shape.len() as u32).to_le_bytes());
            shape.iter().rev().for_each(|dim| file.extend((*dim as u64).to_le_bytes()));
            file.extend(kind.to_le_bytes());
            file.extend((data.len() as u64).to_le_bytes());
            data.extend(bytes);
            data.resize(data.len().next_multiple_of(32), 0);
        }
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(data);
        file
    }
}

const WIDTH: usize = 64;
const HEADS: usize = 4;
const HEAD: usize = 16;
const INNER: usize = 96;

/// Numbers with no order to them, the same each time.
fn noise(seed: usize, len: usize) -> Vec<f32> {
    let mut state = seed as u32 * 2 + 1;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / (1 << 24) as f32 - 0.5
    };
    (0..len).map(|_| next()).collect()
}

/// A small network, of two heads of queries for each one of keys, that writes `a` to `h`.
fn small(family: &str) -> Writer {
    let mut file = Writer::default();
    file.set("general.architecture", 8, text(family));
    for (key, value) in [
        ("block_count", 2),
        ("embedding_length", WIDTH),
        ("feed_forward_length", INNER),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", HEADS / 2),
        ("context_length", 128),
    ] {
        file.number(&format!("{family}.{key}"), value as u32);
    }
    let epsilon = 1e-5f32.to_le_bytes().into();
    file.set(&format!("{family}.attention.layer_norm_rms_epsilon"), 6, epsilon);
    file.set("tokenizer.ggml.model", 8, text("gpt2"));
    file.set("tokenizer.ggml.pre", 8, text("gpt-2"));
    let tokens: Vec<String> = ('a'..='h').map(String::from).chain(["<end>".into()]).collect();
    let vocabulary = tokens.len();
    file.set("tokenizer.ggml.tokens", 9, list(8, tokens.iter().map(|t| text(t)).collect()));
    let kinds = (0..vocabulary).map(|ix| if ix == 8 { 3i32 } else { 1 });
    file.set(
        "tokenizer.ggml.token_type",
        9,
        list(5, kinds.map(|k| k.to_le_bytes().into()).collect()),
    );
    file.set("tokenizer.ggml.merges", 9, list(8, vec![]));
    file.number("tokenizer.ggml.eos_token_id", 8);
    file.set("tokenizer.chat_template", 8, text("{{ messages[0].content }}{{ eos_token }}"));

    let shared = HEADS / 2 * HEAD;
    let mut tensors = vec![
        ("token_embd.weight".to_string(), vec![vocabulary, WIDTH]),
        ("output_norm.weight".into(), vec![WIDTH]),
    ];
    for layer in 0..2 {
        for (name, shape) in [
            ("attn_norm", vec![WIDTH]),
            ("attn_q", vec![HEADS * HEAD, WIDTH]),
            ("attn_k", vec![shared, WIDTH]),
            ("attn_v", vec![shared, WIDTH]),
            ("attn_output", vec![WIDTH, HEADS * HEAD]),
            ("ffn_norm", vec![WIDTH]),
            ("ffn_gate", vec![INNER, WIDTH]),
            ("ffn_up", vec![INNER, WIDTH]),
            ("ffn_down", vec![WIDTH, INNER]),
        ] {
            tensors.push((format!("blk.{layer}.{name}.weight"), shape));
        }
    }
    for (seed, (name, shape)) in tensors.into_iter().enumerate() {
        file.tensor(&name, &shape, &noise(seed, shape.iter().product()));
    }
    file
}

/// The scores after `tokens`, all given at once.
fn scores(file: &Writer, tokens: &[i64]) -> Vec<f32> {
    let loaded = load_from(Cursor::new(file.bytes())).unwrap();
    let plan = loaded.model.into_optimized().unwrap().into_runnable().unwrap();
    let tokens = Tensor::from_shape(&[1, tokens.len()], tokens).unwrap();
    let scores = plan.run(tvec!(tokens.into_tvalue())).unwrap();
    scores[0].to_plain_array_view::<f32>().unwrap().iter().copied().collect()
}

fn assert_close(found: &[f32], expected: &[f32]) {
    assert_eq!(found.len(), expected.len());
    let largest = expected.iter().fold(0f32, |a, b| a.max(b.abs()));
    for (found, expected) in found.iter().zip(expected) {
        assert!((found - expected).abs() < 1e-4 * largest, "{found} {expected}");
    }
}

/// What the book says of a family, and the file does not in a way that is read here.
#[derive(Clone)]
struct Book {
    pairs: bool,
    gelu: bool,
    embedded: f32,
    added: f32,
    scores: f32,
    attention: f32,
    /// How many numbers of a head turn.
    turned: usize,
    /// What those numbers are multiplied by.
    size: f32,
    /// How many positions the first layer sees, whose turns go down from 100 then.
    window: Option<usize>,
}

const PLAIN: Book = Book {
    pairs: false,
    gelu: false,
    embedded: 1.,
    added: 1.,
    scores: 1.,
    attention: 0.25,
    turned: HEAD,
    size: 1.,
    window: None,
};

fn by_the_book(file: &Writer, tokens: &[i64], pairs: bool) -> Vec<f32> {
    by_a_book(file, tokens, &Book { pairs, ..PLAIN })
}

/// The same network by the book, with nothing of tract.
fn by_a_book(file: &Writer, tokens: &[i64], book: &Book) -> Vec<f32> {
    let find = |name: &str| {
        let found = file.tensors.iter().find(|t| t.0 == name)?;
        let floats = found.3.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
        Some((floats.collect::<Vec<f32>>(), found.1.clone()))
    };
    let linear = |name: &str, x: &[f32]| -> Vec<f32> {
        let (weights, _) = find(&format!("{name}.weight")).unwrap();
        let rows = weights.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum());
        let bias = find(&format!("{name}.bias")).map(|b| b.0);
        rows.enumerate().map(|(ix, y): (_, f32)| y + bias.as_ref().map_or(0., |b| b[ix])).collect()
    };
    let norm = |name: &str, x: &[f32]| -> Vec<f32> {
        let Some((weights, _)) = find(&format!("{name}.weight")) else { return x.to_vec() };
        let mean = x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32;
        x.iter().zip(weights).map(|(x, w)| x * w / (mean + 1e-5).sqrt()).collect()
    };
    let factors = find("rope_freqs.weight").map(|f| f.0);
    let stretched = file.metadata.iter().any(|entry| entry.0.ends_with("rope.scaling.type"));
    let turn = |x: &mut [f32], position: usize, base: f32| {
        let turned = book.turned;
        for i in 0..turned / 2 {
            let factor = factors.as_ref().map_or(1., |f| f[i]);
            let mut angle = position as f32 / base.powf(2. * i as f32 / turned as f32) / factor;
            let mut size = book.size;
            if stretched {
                // YaRN by 4 from 512 positions: pairs are kept up to that of 32 turns, 0.81 taken
                // for 0, and slowed down fully from that of one, 3.82 taken for 4.
                let kept = (1. - i as f32 / 4.).max(0.);
                angle *= kept + (1. - kept) / 4.;
                size = 1. + 0.1 * 4f32.ln();
            }
            let (a, b) = if book.pairs { (2 * i, 2 * i + 1) } else { (i, i + turned / 2) };
            let (cos, sin) = (angle.cos() * size, angle.sin() * size);
            (x[a], x[b]) = (x[a] * cos - x[b] * sin, x[b] * cos + x[a] * sin);
        }
    };
    let (table, _) = find("token_embd.weight").unwrap();
    let row = |t: &i64| table[*t as usize * WIDTH..][..WIDTH].iter();
    let mut hidden: Vec<Vec<f32>> =
        tokens.iter().map(|t| row(t).map(|x| x * book.embedded).collect()).collect();
    let act = |x: f32| match book.gelu {
        true => {
            let inner = (2. / std::f32::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
            0.5 * x * (1. + inner.tanh())
        }
        false => x / (1. + (-x).exp()),
    };
    let feed_forward = |x: &[f32], [gate, up, down]: [&str; 3]| {
        let gated = linear(gate, x).into_iter().zip(linear(up, x)).map(|(g, u)| act(g) * u);
        linear(down, &gated.collect::<Vec<_>>())
    };
    for layer in 0..2 {
        let window = book.window.filter(|_| layer == 0);
        let base = if window.is_some() { 100. } else { 10000. };
        let name = |what: &str| format!("blk.{layer}.{what}");
        let normed: Vec<_> = hidden.iter().map(|x| norm(&name("attn_norm"), x)).collect();
        let heads = |what: &str| -> Vec<Vec<Vec<f32>>> {
            let turned = normed.iter().enumerate().map(|(position, x)| {
                let all = linear(&name(what), x);
                let heads = all.chunks(HEAD).map(|head| {
                    let mut head = norm(&name(&format!("{what}_norm")), head);
                    if what != "attn_v" {
                        turn(&mut head, position, base);
                    }
                    head
                });
                heads.collect()
            });
            turned.collect()
        };
        let [q, k, v] = ["attn_q", "attn_k", "attn_v"].map(heads);
        for (at, hidden) in hidden.iter_mut().enumerate() {
            let mut read = vec![];
            for head in 0..HEADS {
                let first = window.map_or(0, |window| (at + 1).saturating_sub(window));
                let weights = (first..=at).map(|from| {
                    let dot = q[at][head].iter().zip(&k[from][head / 2]).map(|(a, b)| a * b);
                    (dot.sum::<f32>() * book.attention).exp()
                });
                let weights: Vec<f32> = weights.collect();
                let total: f32 = weights.iter().sum();
                read.extend((0..HEAD).map(|i| {
                    let sum = weights.iter().zip(&v[first..]).map(|(w, v)| w * v[head / 2][i]);
                    sum.sum::<f32>() / total
                }));
            }
            let read = linear(&name("attn_output"), &read);
            let read = norm(&name("post_attention_norm"), &read);
            hidden.iter_mut().zip(read).for_each(|(x, y)| *x += y * book.added);
            let normed = norm(&name("ffn_norm"), hidden);
            let changed = match find(&name("ffn_gate_inp.weight")) {
                None => feed_forward(
                    &normed,
                    ["ffn_gate", "ffn_up", "ffn_down"].map(name).each_ref().map(|n| &**n),
                ),
                Some(_) => {
                    // The two best, by their parts of the two.
                    let suits = linear(&name("ffn_gate_inp"), &normed);
                    let mut best: Vec<usize> = (0..suits.len()).collect();
                    best.sort_by(|a, b| suits[*b].total_cmp(&suits[*a]));
                    let total: f32 = best[..2].iter().map(|e| suits[*e].exp()).sum();
                    let mut changed = vec![0.; WIDTH];
                    for e in &best[..2] {
                        let names = ["gate", "up", "down"].map(|w| name(&format!("ffn_{w}.{e}")));
                        let read = feed_forward(&normed, names.each_ref().map(|n| &**n));
                        let part = suits[*e].exp() / total;
                        changed.iter_mut().zip(read).for_each(|(x, y)| *x += y * part);
                    }
                    if find(&name("ffn_up_shexp.weight")).is_some() {
                        let names = ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].map(name);
                        let shared = feed_forward(&normed, names.each_ref().map(|n| &**n));
                        changed.iter_mut().zip(shared).for_each(|(x, y)| *x += y);
                    }
                    changed
                }
            };
            let changed = norm(&name("post_ffw_norm"), &changed);
            hidden.iter_mut().zip(changed).for_each(|(x, y)| *x += y * book.added);
        }
    }
    let last = norm("output_norm", hidden.last().unwrap());
    let head = if find("output.weight").is_some() { "output" } else { "token_embd" };
    linear(head, &last).into_iter().map(|score| score * book.scores).collect()
}

/// Token after token from the caches, as all at once.
fn assert_answers(file: &Writer) {
    let model = crate::Model::from_gguf_bytes(&file.bytes(), &Default::default()).unwrap();
    assert!(model.shares());
    let engine = crate::Engine::new(model).unwrap();
    let request = crate::Request { max_tokens: 12, ..crate::Request::new("dbebfc") };
    let answer = engine.generate(&request, |_| std::ops::ControlFlow::Continue(())).unwrap();
    let mut tokens = TOKENS.to_vec();
    for token in &answer.tokens {
        let scores = scores(file, &tokens);
        let best = (0..scores.len()).max_by(|a, b| scores[*a].total_cmp(&scores[*b])).unwrap();
        assert_eq!(best as u32, *token);
        tokens.push(best as i64);
    }
    assert!(answer.tokens.len() > 3, "{:?}", answer.tokens);
}

const TOKENS: [i64; 6] = [3, 1, 4, 1, 5, 2];

#[test]
fn networks_are_those_of_the_book() {
    assert_close(&scores(&small("llama"), &TOKENS), &by_the_book(&small("llama"), &TOKENS, true));
    assert_close(&scores(&small("qwen3"), &TOKENS), &by_the_book(&small("qwen3"), &TOKENS, false));
    let alone = scores(&small("llama"), &TOKENS[5..]);
    assert_close(&alone, &by_the_book(&small("llama"), &TOKENS[5..], true));

    // Qwen 3 scales queries and keys, Qwen 2 adds to its products.
    let mut scaled = small("qwen3");
    let mut added = small("qwen2");
    for layer in 0..2 {
        for (what, len) in [("q", HEADS * HEAD), ("k", HEADS / 2 * HEAD), ("v", HEADS / 2 * HEAD)] {
            let name = format!("blk.{layer}.attn_{what}");
            added.tensor(&format!("{name}.bias"), &[len], &noise(50 + layer, len));
            if what != "v" {
                scaled.tensor(&format!("{name}_norm.weight"), &[HEAD], &noise(60 + layer, HEAD));
            }
        }
    }
    assert_close(&scores(&scaled, &TOKENS), &by_the_book(&scaled, &TOKENS, false));
    assert_close(&scores(&added, &TOKENS), &by_the_book(&added, &TOKENS, false));

    // Llama may have scores apart from its table of tokens, and slow some of its turns down.
    let mut apart = small("llama");
    apart.tensor("output.weight", &[9, WIDTH], &noise(70, 9 * WIDTH));
    apart.tensor("rope_freqs.weight", &[HEAD / 2], &[1., 1., 2., 3., 5., 8., 8., 8.]);
    for layer in 0..2 {
        let len = HEADS * HEAD;
        apart.tensor(&format!("blk.{layer}.attn_q.bias"), &[len], &noise(80, len));
    }
    assert_close(&scores(&apart, &TOKENS), &by_the_book(&apart, &TOKENS, true));
}

fn float(value: f32) -> Vec<u8> {
    value.to_le_bytes().into()
}

/// Scales, norms after the attention and the feed-forward, and a layer that sees three positions.
#[test]
fn networks_of_gemma() {
    let mut file = small("gemma3");
    for layer in 0..2 {
        for (seed, what) in ["post_attention_norm", "post_ffw_norm"].into_iter().enumerate() {
            let values = noise(90 + seed + 2 * layer, WIDTH);
            file.tensor(&format!("blk.{layer}.{what}.weight"), &[WIDTH], &values);
        }
        for what in ["q", "k"] {
            let values = noise(60 + layer, HEAD);
            file.tensor(&format!("blk.{layer}.attn_{what}_norm.weight"), &[HEAD], &values);
        }
    }
    let mut book = Book { gelu: true, embedded: 8., ..PLAIN };
    let all = by_a_book(&file, &TOKENS, &book);
    assert_close(&scores(&file, &TOKENS), &all);
    file.number("gemma3.attention.sliding_window", 3);
    file.set("gemma3.rope.freq_base_swa", 6, float(100.));
    file.number("gemma3.attention.sliding_window_pattern", 2);
    book.window = Some(3);
    let near = by_a_book(&file, &TOKENS, &book);
    assert!(near.iter().zip(&all).any(|(a, b)| (a - b).abs() > 0.01));
    assert_close(&scores(&file, &TOKENS), &near);
    let layers = list(7, vec![vec![1], vec![0]]);
    file.set("gemma3.attention.sliding_window_pattern", 9, layers);
    assert_close(&scores(&file, &TOKENS), &near);
    assert_answers(&file);
    // Where the window ends the turns go down from 10000, whatever they do elsewhere.
    file.set("gemma3.rope.freq_base", 6, float(1e6));
    file.set("gemma3.rope.freq_base_swa", 6, float(1e4));
    let told = scores(&file, &TOKENS);
    file.metadata.retain(|entry| entry.0 != "gemma3.rope.freq_base_swa");
    assert_eq!(scores(&file, &TOKENS), told);
    // The first one has no window.
    let book = Book { window: None, ..book };
    let first = small("gemma");
    assert_close(&scores(&first, &TOKENS), &by_a_book(&first, &TOKENS, &book));
}

/// Queries, keys and values in one tensor, the feed-forward in two, and heads that turn in part.
#[test]
fn networks_of_phi() {
    let apart = small("phi3");
    let mut file = apart.clone();
    file.tensors.retain(|t| {
        !["attn_q.", "attn_k.", "attn_v.", "ffn_gate.", "ffn_up."].iter().any(|n| t.0.contains(n))
    });
    for layer in 0..2 {
        let join = |file: &mut Writer, names: &[&str], to: &str| {
            let parts = names.iter().map(|name| {
                let name = format!("blk.{layer}.{name}.weight");
                &apart.tensors.iter().find(|t| t.0 == name).unwrap().3
            });
            let bytes = parts.flatten().copied().collect::<Vec<u8>>();
            let shape = vec![bytes.len() / 4 / WIDTH, WIDTH];
            file.tensors.push((format!("blk.{layer}.{to}.weight"), shape, 0, bytes));
        };
        join(&mut file, &["attn_q", "attn_k", "attn_v"], "attn_qkv");
        join(&mut file, &["ffn_gate", "ffn_up"], "ffn_up");
    }
    assert_close(&scores(&file, &TOKENS), &by_the_book(&apart, &TOKENS, false));
    file.number("phi3.rope.dimension_count", 12);
    let book = Book { turned: 12, ..PLAIN };
    let expected = by_a_book(&apart, &TOKENS, &book);
    assert_close(&scores(&file, &TOKENS), &expected);
    // Each pair by a factor of its own.
    let factors = [1., 1.5, 2., 3., 5., 8.];
    file.set("phi3.rope.scaling.type", 8, text("longrope"));
    file.tensor("rope_factors_short.weight", &[6], &factors);
    file.tensor("rope_factors_long.weight", &[6], &[9.; 6]);
    let mut slowed = apart.clone();
    slowed.tensor("rope_freqs.weight", &[6], &factors);
    assert_close(&scores(&file, &TOKENS), &by_a_book(&slowed, &TOKENS, &book));
    // Numbers that turn are longer for it, the others not.
    file.set("phi3.rope.scaling.attn_factor", 6, float(1.5));
    let longer = Book { size: 1.5, ..book };
    assert_close(&scores(&file, &TOKENS), &by_a_book(&slowed, &TOKENS, &longer));
}

#[test]
fn networks_of_granite() {
    let mut file = small("granite");
    for (key, value) in [
        ("embedding_scale", 12.),
        ("residual_scale", 0.22),
        ("logit_scale", 8.),
        ("attention.scale", 0.1),
    ] {
        file.set(&format!("granite.{key}"), 6, float(value));
    }
    let book =
        Book { pairs: true, embedded: 12., added: 0.22, scores: 0.125, attention: 0.1, ..PLAIN };
    assert_close(&scores(&file, &TOKENS), &by_a_book(&file, &TOKENS, &book));
}

/// Two experts out of five, whose weights are in floats, or in blocks.
#[test]
fn networks_with_experts() {
    for (family, shared) in [("llama", false), ("qwen3moe", false), ("granitemoe", true)] {
        let mut file = small(family);
        file.tensors.retain(|t| !t.0.contains("ffn_") || t.0.contains("ffn_norm"));
        file.number(&format!("{family}.expert_count"), 5);
        file.number(&format!("{family}.expert_used_count"), 2);
        let mut alone = file.clone();
        for layer in 0..2 {
            let gate = (format!("blk.{layer}.ffn_gate_inp.weight"), noise(100 + layer, 5 * WIDTH));
            file.tensor(&gate.0, &[5, WIDTH], &gate.1);
            alone.tensor(&gate.0, &[5, WIDTH], &gate.1);
            for (seed, (what, m, k)) in
                [("gate", INNER, WIDTH), ("up", INNER, WIDTH), ("down", WIDTH, INNER)]
                    .into_iter()
                    .enumerate()
            {
                let name = |kind: &str| format!("blk.{layer}.ffn_{what}{kind}.weight");
                let all = noise(110 + 10 * layer + seed, 5 * m * k);
                file.tensor(&name("_exps"), &[5, m, k], &all);
                for (e, one) in all.chunks(m * k).enumerate() {
                    alone.tensor(&name(&format!(".{e}")), &[m, k], one);
                }
                if shared {
                    for file in [&mut file, &mut alone] {
                        file.tensor(&name("_shexp"), &[m, k], &noise(140 + seed, m * k));
                    }
                }
            }
        }
        let expected = by_the_book(&alone, &TOKENS, family != "qwen3moe");
        assert_close(&scores(&file, &TOKENS), &expected);
        assert_answers(&file);
        // In blocks, as in floats that have the same values.
        let mut blocks = file.clone();
        for tensor in blocks.tensors.iter_mut().filter(|t| t.0.contains("_exps")) {
            let floats: Vec<f32> =
                tensor.3.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            tensor.3 = Q4_0.quant_f32(&floats).unwrap().to_vec();
            tensor.2 = 2;
        }
        let mut rounded = file.clone();
        for (to, from) in rounded.tensors.iter_mut().zip(&blocks.tensors) {
            if from.2 == 2 {
                let floats = Q4_0.dequant_f32(&from.3).unwrap();
                let floats = floats.to_plain_array_view::<f32>().unwrap();
                to.3 = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
        }
        let expected = scores(&rounded, &TOKENS);
        let largest = expected.iter().fold(0f32, |a, b| a.max(b.abs()));
        for (found, expected) in scores(&blocks, &TOKENS).iter().zip(&expected) {
            assert!((found - expected).abs() < 0.03 * largest, "{family}: {found} {expected}");
        }
    }
}

#[test]
fn positions_stretched_by_yarn() {
    let mut file = small("qwen3");
    file.set("qwen3.rope.scaling.type", 8, text("yarn"));
    file.set("qwen3.rope.scaling.factor", 6, 4f32.to_le_bytes().into());
    file.number("qwen3.rope.scaling.original_context_length", 512);
    let expected = by_the_book(&file, &TOKENS, false);
    assert_close(&scores(&file, &TOKENS), &expected);
    // Not the same as without, for this to tell something.
    let plain = scores(&small("qwen3"), &TOKENS);
    assert!(plain.iter().zip(&expected).any(|(a, b)| (a - b).abs() > 0.01));
    // Made as sharp for the values as for the attention, the lengths do not change.
    let turning = |file: &Writer| {
        Gguf::open(Cursor::new(file.bytes())).unwrap().turning("qwen3", HEAD).unwrap()
    };
    assert!((turning(&file).size - 1.13863).abs() < 1e-5);
    file.set("qwen3.rope.scaling.yarn_log_multiplier", 6, 1f32.to_le_bytes().into());
    assert_eq!(turning(&file).size, 1.);
    // From 32 turns to one, unless told otherwise.
    let speeds = |file: &Writer| {
        let turning = Gguf::open(Cursor::new(file.bytes())).unwrap().turning("qwen3", 64).unwrap();
        turning.frequencies
    };
    let own = speeds(&file);
    for (key, usual, other) in [("yarn_beta_slow", 1f32, 2f32), ("yarn_beta_fast", 32., 8.)] {
        let mut told = file.clone();
        told.set(&format!("qwen3.rope.scaling.{key}"), 6, usual.to_le_bytes().into());
        assert_eq!(speeds(&told), own);
        told.set(&format!("qwen3.rope.scaling.{key}"), 6, other.to_le_bytes().into());
        assert_ne!(speeds(&told), own);
    }
}

/// A file cut in three, as `llama-gguf-split` does.
#[test]
fn files_in_several_parts() {
    let whole = small("llama");
    let part = |ix: u16, tensors: &[(String, Vec<usize>, u32, Vec<u8>)]| {
        let mut part = Writer { tensors: tensors.to_vec(), ..Default::default() };
        if ix == 0 {
            part.metadata = whole.metadata.clone();
        }
        part.set("split.no", 2, ix.to_le_bytes().into());
        part.set("split.count", 2, 3u16.to_le_bytes().into());
        let count = whole.tensors.len() as i32;
        part.set("split.tensors.count", 5, count.to_le_bytes().into());
        part
    };
    let parts = [
        part(0, &[]),
        part(1, &whole.tensors[..7]),
        part(2, &whole.tensors[7..]),
        part(2, &whole.tensors[8..]),
        part(2, &whole.tensors[6..]),
    ];
    let folder = std::env::temp_dir().join(format!("tract-llm-parts-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = |ix: usize| folder.join(format!("small-{ix:05}-of-00003.gguf"));
    let load_with = |three: [usize; 3]| {
        for (ix, part) in three.into_iter().enumerate() {
            std::fs::write(path(ix + 1), parts[part].bytes()).unwrap();
        }
        load(&path(1)).map(|loaded| {
            let plan = loaded.model.into_optimized().unwrap().into_runnable().unwrap();
            let scores = plan.run(tvec!(tensor2(&[TOKENS]).into_tvalue())).unwrap();
            scores[0].to_plain_array_view::<f32>().unwrap().iter().copied().collect::<Vec<f32>>()
        })
    };
    assert_eq!(load_with([0, 1, 2]).unwrap(), scores(&whole, &TOKENS));
    let error = |found: Result<Vec<f32>>| format!("{:#}", found.unwrap_err());
    assert!(error(load_with([0, 2, 1])).contains("says it is"));
    assert!(error(load_with([0, 1, 3])).contains("rather than"));
    assert!(error(load_with([0, 1, 4])).contains("in two parts"));
    let from = |path: &Path| format!("{:#}", load(path).err().unwrap());
    assert!(from(&path(2)).contains("load the first"));
    std::fs::remove_file(path(3)).unwrap();
    assert!(from(&path(1)).contains("00003-of-00003"));
    let alone = load_from(Cursor::new(parts[0].bytes())).err().unwrap();
    assert!(format!("{alone:#}").contains("1 of the 3 parts"));
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Weights in blocks have their rows put in order as those in floats have.
#[test]
fn weights_in_blocks() {
    let mut file = small("llama");
    let mut rounded = file.clone();
    for (ix, tensor) in file.tensors.iter_mut().enumerate() {
        let (shape, len) = (tensor.1.clone(), tensor.1.iter().product::<usize>());
        if shape.len() != 2 {
            continue;
        }
        let values = noise(ix, len);
        // One tensor out of two in Q4_1, which has a smallest value besides its scale.
        let (kind, blocks): (u32, Vec<u8>) = if ix % 2 == 0 {
            (2, Q4_0.quant_f32(&values).unwrap().to_vec())
        } else {
            let block = |block: &[f32]| {
                let smallest = block.iter().copied().fold(f32::INFINITY, f32::min);
                let largest = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let scale = (largest - smallest) / 15.;
                let code = |k: usize| ((block[k] - smallest) / scale).round() as u8;
                let codes = (0..16).map(move |k| code(k) | code(k + 16) << 4);
                let head = [scale, smallest].map(|x| f16::from_f32(x).to_le_bytes());
                head.concat().into_iter().chain(codes).collect::<Vec<u8>>()
            };
            (3, values.chunks(32).flat_map(block).collect())
        };
        let mut back = vec![];
        for block in blocks.chunks(if kind == 2 { 18 } else { 20 }) {
            let half = |at: usize| f16::from_le_bytes([block[at], block[at + 1]]).to_f32();
            let (smallest, codes) = if kind == 2 { (-8. * half(0), 2) } else { (half(2), 4) };
            back.extend((0..32).map(|k| {
                let byte = block[codes + k % 16];
                (if k < 16 { byte & 15 } else { byte >> 4 }) as f32 * half(0) + smallest
            }));
        }
        rounded.tensors[ix].3 = back.iter().flat_map(|v| v.to_le_bytes()).collect();
        (tensor.2, tensor.3) = (kind, blocks);
    }
    let (found, expected) = (scores(&file, &TOKENS), by_the_book(&rounded, &TOKENS, true));
    let largest = expected.iter().fold(0f32, |a, b| a.max(b.abs()));
    for (found, expected) in found.iter().zip(&expected) {
        // Q4_1 is kept in 8 bits, which rounds it again.
        assert!((found - expected).abs() < 0.03 * largest, "{found} {expected}");
    }
}

/// Weights in a format that no kernel reads, and that are kept in 8 bits.
#[test]
fn weights_in_small_blocks() {
    let mut file = small("llama");
    let mut plain = file.clone();
    let mut seed = 0;
    for (to, floats) in file.tensors.iter_mut().zip(&mut plain.tensors) {
        if to.1.len() < 2 {
            continue;
        }
        let blocks = to.3.len() / 4 / 32;
        seed += 1;
        // IQ4_NL: a scale, then 32 codes in 4 bits.
        let bytes = noise(200 + seed, blocks * 16);
        let bytes: Vec<u8> = bytes.iter().map(|x| ((x + 0.5) * 256.) as u8).collect();
        to.2 = 20;
        to.3 = bytes.chunks(16).flat_map(|codes| [&[0u8, 0x1c][..], codes].concat()).collect();
        let mut values = vec![0.; 32 * blocks];
        for (from, to) in to.3.chunks(18).zip(values.chunks_mut(32)) {
            small::read(20, from, to);
        }
        floats.3 = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    }
    let expected = by_the_book(&plain, &TOKENS, true);
    let largest = expected.iter().fold(0f32, |a, b| a.max(b.abs()));
    for (found, expected) in scores(&file, &TOKENS).iter().zip(&expected) {
        assert!((found - expected).abs() < 0.03 * largest, "{found} {expected}");
    }
}

#[test]
fn answers_come_with_no_other_file() {
    let bytes = small("llama").bytes();
    let model = crate::Model::from_gguf_bytes(&bytes, &Default::default()).unwrap();
    assert!(model.shares());
    assert_eq!(model.end_tokens(), [8]);
    assert_eq!(model.encode("abh<end>c").unwrap(), [0, 1, 7, 8, 2]);
    #[cfg(feature = "template")]
    {
        let template = crate::ChatTemplate::guess(&model).unwrap();
        let prompt = template.prompt(&[crate::Message::new("user", "hi")], None).unwrap();
        assert_eq!(prompt, "hi<end>");
    }
    assert_answers(&small("llama"));
    // A pair that makes no token of the file is left alone.
    let mut pairs = small("llama");
    pairs.set("tokenizer.ggml.merges", 9, list(8, vec![text("a b")]));
    let model = crate::Model::from_gguf_bytes(&pairs.bytes(), &Default::default()).unwrap();
    assert_eq!(model.encode("ab").unwrap(), [0, 1]);
}

#[test]
fn wrong_files_are_errors() {
    let good = small("llama");
    let bytes = good.bytes();
    let error = |bytes: &[u8]| format!("{:#}", load_from(Cursor::new(bytes)).err().unwrap());
    assert!(error(b"PK\x03\x04 and more").contains("Not a GGUF"));
    // Cut anywhere: in the head, then in the weights.
    for len in (0..bytes.len()).step_by(61) {
        error(&bytes[..len]);
    }
    // More entries than the file has room for.
    let mut huge = bytes.clone();
    huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(error(&huge).contains("do not fit"));

    let with = |change: &dyn Fn(&mut Writer)| {
        let mut file = good.clone();
        change(&mut file);
        error(&file.bytes())
    };
    let unknown = with(&|f| f.set("general.architecture", 8, text("rwkv")));
    assert!(unknown.contains("rwkv") && unknown.contains("qwen3"), "{unknown}");
    assert!(with(&|f| f.set("tokenizer.ggml.pre", 8, text("new"))).contains("\"new\""));
    let more = with(&|f| f.tensor("blk.1.attn_sub_norm.weight", &[WIDTH], &[1.; WIDTH]));
    assert!(more.contains("attn_sub_norm"), "{more}");
    assert!(with(&|f| f.set("llama.rope.scaling.type", 8, text("new"))).contains("not known: new"));
    assert!(with(&|f| f.number("llama.rope.dimension_count", 7)).contains("7 of 16"));
    assert!(with(&|f| f.number("llama.attention.sliding_window", 7)).contains("sliding_window"));
    assert!(with(&|f| f.tensors[3].2 = 19).contains("kind 19"));
    assert!(with(&|f| f.tensors[3].1 = vec![WIDTH / 2, 2 * WIDTH]).contains("rather than"));
    assert!(with(&|f| f.number("llama.attention.head_count", 0)).contains("0 heads"));
    assert!(with(&|f| f.number("llama.attention.head_count_kv", 3)).contains("shared"));
}

/// `TRACT_LLM_VOCABS` is where the `ggml-vocab-*.gguf` of llama.cpp are, with the texts and the
/// tokens expected.
#[test]
fn texts_are_cut_as_llama_cpp_cuts_them() {
    let Some(folder) = std::env::var_os("TRACT_LLM_VOCABS") else {
        return eprintln!("SKIPPED: no TRACT_LLM_VOCABS");
    };
    for name in ["gpt-2", "llama-bpe", "llama-spm", "qwen2", "qwen35", "refact", "starcoder"] {
        let path = Path::new(&folder).join(format!("ggml-vocab-{name}.gguf"));
        let tokenizer = Gguf::open(File::open(&path).unwrap()).unwrap().tokenizer().unwrap();
        let read = |more: &str| std::fs::read_to_string(format!("{}{more}", path.display()));
        let (texts, expected) = (read(".inp").unwrap(), read(".out").unwrap());
        let texts: Vec<_> = texts.split("\n__ggml_vocab_test__\n").collect();
        let mut wrong = 0;
        for (text, expected) in texts.iter().zip(expected.lines()) {
            let expected: Vec<u32> =
                expected.split_whitespace().map(|n| n.parse().unwrap()).collect();
            // The tokenizers of Qwen compose accents first. llama.cpp leaves this out.
            if name.starts_with("qwen") && text.contains(['\u{300}', '\u{301}']) {
                continue;
            }
            let found = tokenizer.encode(*text, false).unwrap();
            if found.get_ids() != expected {
                eprintln!("{name}: {text:?}\n  {:?}\n  {expected:?}", found.get_ids());
                wrong += 1;
            }
        }
        assert!(texts.len() > 20);
        assert_eq!(wrong, 0, "{name}");
    }
}
