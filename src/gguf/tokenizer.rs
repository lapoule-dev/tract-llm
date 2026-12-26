//! The tokenizer that a GGUF file holds, as a `tokenizer.json` would give it.

use std::io::{Read, Seek};

use anyhow::{Context, Result, anyhow, bail, ensure};
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::byte_level::ByteLevel;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::strip::Strip;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::normalizers::replace::{Replace, ReplacePattern};
use tokenizers::normalizers::unicode::NFC;
use tokenizers::normalizers::{Prepend, Sequence as Normalizers};
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::processors::template::TemplateProcessing;
use tokenizers::tokenizer::normalizer::SplitDelimiterBehavior;
use tokenizers::{AddedToken, DecoderWrapper, NormalizerWrapper, PreTokenizerWrapper, Tokenizer};

use super::{Gguf, Value};

/// What GGUF says a token is.
const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;

/// Up to three digits together, one digit alone, or letters with their marks: families differ in
/// little else.
macro_rules! words {
    ($letters:literal, $others:literal, $digits:literal) => {
        concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?",
            $letters,
            "+|",
            $digits,
            r"| ?[^\s",
            $others,
            r"]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
    };
}
const LLAMA_3: &str = words!(r"\p{L}", r"\p{L}\p{N}", r"\p{N}{1,3}");
const QWEN_2: &str = words!(r"\p{L}", r"\p{L}\p{N}", r"\p{N}");
const QWEN_35: &str = words!(r"[\p{L}\p{M}]", r"\p{L}\p{M}\p{N}", r"\p{N}");

/// A word changes where capitals follow small letters.
const GPT_4O: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// The expressions that cut a text before pairs are merged, by the name that GGUF gives them.
/// Whether every whole token is taken at once, and whether the text is first put in the NFC form.
fn words(name: &str) -> Result<(&'static [&'static str], bool, bool)> {
    Ok(match name {
        "llama-bpe" | "llama3" | "llama-v3" | "falcon3" | "lfm2" => (&[LLAMA_3], true, false),
        "dbrx" | "smaug-bpe" => (&[LLAMA_3], false, false),
        "qwen2" | "deepseek-r1-qwen" | "megrez" => (&[QWEN_2], false, true),
        "gpt-4o" => (&[GPT_4O], false, false),
        "qwen35" => (&[QWEN_35], false, true),
        "smollm" | "starcoder" | "refact" | "command-r" | "codeshell" | "exaone" => {
            (&[r"\p{N}"], false, false)
        }
        "gpt-2" | "phi-2" | "olmo" | "mpt" | "default" | "exaone4" => (&[], false, false),
        _ => bail!("How to cut a text into words is not known for \"{name}\""),
    })
}

impl<R: Read + Seek> Gguf<R> {
    pub(super) fn tokenizer(&self) -> Result<Tokenizer> {
        let tokens = self.strings("tokenizer.ggml.tokens")?;
        let kinds = match self.metadata.get("tokenizer.ggml.token_type") {
            Some(Value::Integers(kinds)) if kinds.len() == tokens.len() => &kinds[..],
            None => &[],
            _ => bail!("Not as many kinds of tokens as tokens"),
        };
        let kind = |id: usize| kinds.get(id).copied().unwrap_or(1);
        let mut vocabulary = Vocab::new();
        for (id, token) in tokens.iter().enumerate() {
            // Of two of the same name, the first is the one a text gives.
            vocabulary.entry(token.clone()).or_insert(id as u32);
        }
        let name = self.string("tokenizer.ggml.model")?;
        let mut tokenizer = match name {
            "gpt2" => self.byte_level(vocabulary)?,
            "llama" => self.sentence_piece(vocabulary, tokens, &kind)?,
            _ => bail!("Tokenizer of kind \"{name}\": gpt2 and llama are known"),
        };
        let added = |of: i64, special: bool| -> Vec<AddedToken> {
            let tokens = tokens.iter().enumerate().filter(|(id, _)| kind(*id) == of);
            tokens.map(|(_, t)| AddedToken::from(t.clone(), special).normalized(false)).collect()
        };
        tokenizer.add_special_tokens(added(CONTROL, true)).map_err(|e| anyhow!(e))?;
        tokenizer.add_tokens(added(USER_DEFINED, false)).map_err(|e| anyhow!(e))?;

        let [bos, eos] = ["bos", "eos"].map(|role| {
            let asked = self.bool(&format!("tokenizer.ggml.add_{role}_token"));
            // Files older than this entry are of families that start with the token.
            let first = role == "bos" && (name == "llama" || self.starts_with_bos());
            asked.unwrap_or(first).then(|| self.special(role)).flatten()
        });
        if bos.is_some() || eos.is_some() {
            let token = |id: u32| -> Result<(String, u32)> {
                Ok((tokens.get(id as usize).context("No such token")?.clone(), id))
            };
            let (bos, eos) = (bos.map(token).transpose()?, eos.map(token).transpose()?);
            let piece =
                |token: &Option<(String, u32)>| token.as_ref().map(|t| format!("{}:0", t.0));
            let template = [piece(&bos), Some("$A:0".to_string()), piece(&eos)];
            let template: Vec<String> = template.into_iter().flatten().collect();
            let special: Vec<_> = bos.into_iter().chain(eos).collect();
            let processor = TemplateProcessing::builder()
                .try_single(template)
                .map_err(|e| anyhow!(e))?
                .special_tokens(special)
                .build()?;
            tokenizer.with_post_processor(Some(processor));
        }
        Ok(tokenizer)
    }

    fn starts_with_bos(&self) -> bool {
        let name = self.string("tokenizer.ggml.pre").unwrap_or_default();
        matches!(name, "llama-bpe" | "llama3" | "llama-v3" | "falcon3" | "lfm2")
    }

    /// Pairs of bytes merged in a given order, as GPT-2 did first.
    fn byte_level(&self, vocabulary: Vocab) -> Result<Tokenizer> {
        let mut merges = vec![];
        for pair in self.strings("tokenizer.ggml.merges")? {
            let (left, right) = pair.split_once(' ').context("A pair with no space")?;
            // Some files have pairs that make no token of theirs.
            let made = format!("{left}{right}");
            if [left, right, &made].iter().all(|token| vocabulary.contains_key(*token)) {
                merges.push((left.to_string(), right.to_string()));
            }
        }
        let (splits, whole, nfc) = words(self.string("tokenizer.ggml.pre").unwrap_or("default"))?;
        let model = BPE::builder()
            .vocab_and_merges(vocabulary, merges)
            .ignore_merges(whole)
            .build()
            .map_err(|e| anyhow!(e))?;
        let mut tokenizer = Tokenizer::new(model);
        if nfc {
            tokenizer.with_normalizer(Some(NFC)).map_err(|e| anyhow!(e))?;
        }
        let mut steps: Vec<PreTokenizerWrapper> = vec![];
        for split in splits {
            let split = SplitPattern::Regex(split.to_string());
            let split = Split::new(split, SplitDelimiterBehavior::Isolated, false);
            steps.push(split.map_err(|e| anyhow!(e))?.into());
        }
        // The words of GPT-2 itself, where no others are given or only digits are apart.
        let own_words = splits.is_empty() || splits[0] == r"\p{N}";
        steps.push(ByteLevel::new(false, true, own_words).into());
        tokenizer.with_pre_tokenizer(Some(Sequence::new(steps)));
        tokenizer.with_decoder(Some(ByteLevel::new(false, true, own_words)));
        Ok(tokenizer)
    }

    /// SentencePiece: tokens have scores, and the pair that makes the best one is merged first.
    fn sentence_piece(
        &self,
        vocabulary: Vocab,
        tokens: &[String],
        kind: &dyn Fn(usize) -> i64,
    ) -> Result<Tokenizer> {
        let Some(Value::Floats(scores)) = self.metadata.get("tokenizer.ggml.scores") else {
            bail!("The tokens have no scores");
        };
        ensure!(scores.len() == tokens.len(), "Not as many scores as tokens");
        let mut merges = vec![];
        for (id, token) in tokens.iter().enumerate().filter(|(id, _)| kind(*id) == 1) {
            for (at, _) in token.char_indices().skip(1) {
                let (left, right) = token.split_at(at);
                if let (Some(l), Some(r)) = (vocabulary.get(left), vocabulary.get(right)) {
                    merges.push((scores[id], *l, *r, left.to_string(), right.to_string()));
                }
            }
        }
        merges.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let merges: Vec<_> = merges.into_iter().map(|(.., left, right)| (left, right)).collect();
        let unknown = (0..tokens.len()).find(|id| kind(*id) == UNKNOWN);
        let mut model =
            BPE::builder().vocab_and_merges(vocabulary, merges).byte_fallback(true).fuse_unk(true);
        if let Some(id) = unknown {
            model = model.unk_token(tokens[id].clone());
        }
        let mut tokenizer = Tokenizer::new(model.build().map_err(|e| anyhow!(e))?);

        let replace = |from: &str, to: &str| {
            Replace::new(ReplacePattern::String(from.into()), to).map_err(|e| anyhow!(e))
        };
        let prefix = self.bool("tokenizer.ggml.add_space_prefix").unwrap_or(true);
        let mut normalizers: Vec<NormalizerWrapper> = vec![];
        if prefix {
            normalizers.push(Prepend::new("▁".into()).into());
        }
        normalizers.push(replace(" ", "▁")?.into());
        let normalizers = Normalizers::new(normalizers);
        tokenizer.with_normalizer(Some(normalizers)).map_err(|e| anyhow!(e))?;
        let mut decoders: Vec<DecoderWrapper> =
            vec![replace("▁", " ")?.into(), ByteFallback::new().into(), Fuse::new().into()];
        if prefix {
            decoders.push(Strip::new(' ', 1, 0).into());
        }
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(decoders)));
        Ok(tokenizer)
    }
}
