# btok

A HuggingFace-tokenizers-compatible tokenizer library and CLI written in [Blood](https://github.com/blood-lang/blood). Byte-level BPE, WordPiece and Unigram, loading HuggingFace `tokenizer.json` (including SentencePiece-style models) and GGUF vocabularies (via `pkg/gguf`), with truncation, padding, pair templates, a compatibility suite against HuggingFace tokenizers 0.23.3 and benchmarks.

- **Compatible** — matches HuggingFace tokenizers 0.23.3 on 791/791 corpus cases × 9 checks (encode, encode without special tokens, decode, decode keeping special tokens, pair encode, pair encode without special tokens, truncate+pad, left truncate+pad, pair truncate+pad) for nine `tokenizer.json` model families and two GGUF vocabularies.
- **Fast** — 4.3–13.0× faster encoding, 3.3–5.9× faster decoding and 1.8–4.5× faster loading than the Python `tokenizers` library across the nine models in the benchmark.
- **Small** — a single ~1.35 MB native binary with no runtime dependencies beyond the Blood standard library.
- **Practical** — byte-level and SentencePiece BPE, WordPiece, Unigram (Viterbi), `ignore_merges`, byte fallback, `fuse_unk`, added/special tokens, post-processors (single and pair templates), decoders, truncation and padding (including `tokenizer.json` config), GGUF metadata loading, and a CLI with JSON output.

## Quick start

Requires the Blood 0.0.22 toolchain (`blood` on `PATH`).

```sh
blood build btok.main --release --lto full -o btok.exe
./btok.exe --help
```

Encode, decode, count and inspect a HuggingFace `tokenizer.json` or a GGUF file (auto-detected):

```sh
$ btok encode gpt2.tokenizer.json "Hello, world!"
15496 11 995 0

$ btok decode gpt2.tokenizer.json 15496 11 995 0
Hello, world!

$ btok encode bert-base-uncased.tokenizer.json "Hello, world!"
101 7592 1010 2088 999 102

$ btok decode bert-base-uncased.tokenizer.json 101 7592 1010 2088 999 102
hello, world!

$ btok count gpt2.tokenizer.json "Hello, world!"
4

$ btok info bert-base-uncased.tokenizer.json
source: tokenizer.json
model: WordPiece
vocab_size: 30522
merges: 0
added_tokens: 5
special_tokens: 5
bos_id: -1
eos_id: -1
unk_id: 100
pad_id: -1
normalizer: BertNormalizer(clean_text=true, handle_chinese_chars=true, lowercase=true, strip_accents=true)
pre_tokenizer: BertPreTokenizer
decoder: WordPiece(prefix=##, cleanup=true)
post_processor: TemplateProcessing(#101 A #102 | #101 A #102 B #102)
truncation: none
padding: none
```

Pairs, truncation and padding:

```sh
$ btok encode bert-base-uncased.tokenizer.json "Hello, world!" --pair "How are you?"
101 7592 1010 2088 999 102 2129 2024 2017 1029 102

$ btok encode bert-base-uncased.tokenizer.json "Hello, world!" --max-length 4
101 7592 1010 102

$ btok encode bert-base-uncased.tokenizer.json "Hello, world!" --max-length 4 --pad-to 8
101 7592 1010 102 0 0 0 0

$ btok encode bert-base-uncased.tokenizer.json "Hello, world!" --pair "How are you?" --json
{"ids":[101,7592,1010,2088,999,102,2129,2024,2017,1029,102],"count":11}

$ btok count bert-base-uncased.tokenizer.json "Hello, world!" --max-length 4
4

$ btok encode gpt2.tokenizer.json "Hello, world!" --max-length 3 --pad-to 5 --pad-token '<|endoftext|>'
15496 11 995 50256 50256
```

Text can come from stdin (`-`), and `--json` emits machine-readable output:

```sh
$ echo "Hello, world!" | btok encode gpt2.tokenizer.json - --json
{"ids":[15496,11,995,0,198],"count":5}

$ echo "15496 11 995" | btok decode gpt2.tokenizer.json -
Hello, world

$ btok info gpt2.tokenizer.json --json
{"source":"tokenizer.json","model":"BPE","vocab_size":50257,"merges":50000,"added_tokens":1,"special_tokens":1,"bos_id":-1,"eos_id":-1,"unk_id":-1,"pad_id":-1,"normalizer":"none","pre_tokenizer":"ByteLevel(add_prefix_space=false, use_regex=true)","decoder":"ByteLevel","post_processor":"none","truncation":"none","padding":"none"}
```

## CLI

```
btok encode <tokenizer> <text|-> [--pair <text>] [--json] [--no-special-tokens]
            [--max-length N | --truncation N]
            [--truncation-strategy longest_first|only_first|only_second]
            [--truncation-direction right|left] [--stride N]
            [--pad-to N | --padding N] [--pad-id N] [--pad-token S]
            [--pad-direction right|left] [--pad-to-multiple-of N]
btok decode <tokenizer> <ids...|-> [--json] [--keep-special-tokens]
btok count <tokenizer> <text|-> [--pair <text>] [--json] [--no-special-tokens]
           [--max-length N] [--pad-to N] ...
btok info <tokenizer> [--json]
btok --version
btok --help
```

- `<tokenizer>` is a HuggingFace `tokenizer.json` or a GGUF file; the format is detected from the file header.
- `encode` writes space-separated token ids and a newline. It adds special tokens the way `tokenizer.encode(text)` does (e.g. BERT's `[CLS] ... [SEP]`); `--no-special-tokens` matches `encode(text, add_special_tokens=False)`.
- `--pair <text>` encodes a text pair with the tokenizer's pair template (e.g. `[CLS] A [SEP] B [SEP]`), matching `tokenizer.encode(text_a, text_b)`.
- `--max-length N` (alias `--truncation N`) truncates to `N` tokens, counting post-processor special tokens the way HuggingFace does. `--truncation-strategy` selects `longest_first` (default), `only_first` or `only_second` for pairs; `--truncation-direction left` keeps the end of the sequence; `--stride N` sets the stride recorded in the truncation config.
- `--pad-to N` (alias `--padding N`) pads to `N` tokens; `--pad-direction left` pads on the left; `--pad-to-multiple-of N` rounds the length up to a multiple of `N`. The pad id comes from `--pad-id`, or from `--pad-token` resolved against the vocabulary (an unknown token is an error), or defaults to `0` (matching HuggingFace's `enable_padding()` default).
- Truncation and padding configured inside a `tokenizer.json` are applied by default; the flags above override or add to them.
- `decode` reads ids as arguments or from stdin (whitespace- or comma-separated) and writes the decoded text. It skips special tokens the way `tokenizer.decode(ids)` does by default; `--keep-special-tokens` matches `decode(ids, skip_special_tokens=False)`.
- `count` prints the number of ids `encode` would produce (including truncation and padding).
- `info` prints vocabulary size, merge count, added/special token counts, BOS/EOS/UNK/PAD ids and the normalizer, pre-tokenizer, decoder, post-processor, truncation and padding descriptions.
- Exit codes: `0` success, `1` tokenizer/input error, `2` usage error.
- `btok batch <tokenizer>` and `btok batch-pair <tokenizer>` are line-oriented helpers used by the compatibility harness (hex-encoded UTF-8 lines in, JSON lines / hex lines out).

## Library

Add the package to a Blood project:

```sh
blood pkg add github:Markgatcha/btok@v0.1.1 --caps Fs,Stdio,Env,Clock
```

Blood grants external packages no capabilities by default. The library itself only needs `.Fs`; the package also ships the CLI and benchmark drivers, which need `.Stdio`, `.Env` and `.Clock`, so the dependency is granted all four.

Then call the `btok` namespace directly (no import statement):

```blood
fn run() -> u8 needs { std.sys.Fs, std.sys.Stdio } {
    let tok = btok.load("gpt2.tokenizer.json") catch {
        btok.Error { message } => { std.sys.Stdio.eprintln(message); return 1 },
    }
    let ids = btok.encode(tok, "Hello, world!")
    let text = btok.decode(tok, ids)
    std.sys.Stdio.write_out("${ids.len()} tokens -> $text\n") catch { std.sys.IoError { .. } => return 1 }
    0
}

pub fn main() -> u8 {
    provide { std.sys.Host } {
        run()
    }
}
```

### Public API

| Item | Description |
| --- | --- |
| `load(path) -> Tokenizer` | Load a HuggingFace `tokenizer.json` file. |
| `load_gguf(path) -> Tokenizer` | Load a tokenizer from GGUF metadata (`tokenizer.ggml.*`). Only the header prefix is read, so multi-gigabyte models load quickly. |
| `load_auto(path) -> Tokenizer` | Load either format, detected from the file header. |
| `encode(tok, text) -> Vec<u32>` | Encode text, applying the post-processor (e.g. BERT's `[CLS] ... [SEP]`), truncation and padding. |
| `encode_pair(tok, text_a, text_b) -> Vec<u32>` | Encode a text pair with the pair template, truncation and padding. |
| `decode(tok, ids) -> str` | Decode ids, skipping special tokens. |
| `count(tok, text) -> u64` | Number of ids `encode` produces. |
| `info(tok) -> Info` | Vocabulary and configuration summary. |
| `Tokenizer.encode_with(text, add_special_tokens) -> Vec<u32>` | Encode with or without special tokens. |
| `Tokenizer.encode_pair_with(text_a, text_b, add_special_tokens) -> Vec<u32>` | Pair encode with or without special tokens. |
| `Tokenizer.decode_with(ids, skip_special_tokens) -> str` | Decode with or without special tokens. |
| `Tokenizer.enable_truncation(max_length, strategy, stride, direction)` / `Tokenizer.disable_truncation()` | Configure truncation (`strategy`: `longest_first`, `only_first`, `only_second`; `direction`: `right`, `left`). |
| `Tokenizer.enable_padding(length, pad_id, pad_token, direction, pad_to_multiple_of)` / `Tokenizer.disable_padding()` | Configure padding (`length` 0 pads to the longest sequence in a batch). |
| `Tokenizer.truncation_desc()` / `Tokenizer.padding_desc()` | Human-readable truncation/padding descriptions. |
| `Tokenizer.vocab_size() -> u64` | Number of tokens in the vocabulary (including added tokens). |
| `Tokenizer.token_to_id(token) -> Option<u32>` / `Tokenizer.id_to_token(id) -> Option<str>` | Vocabulary lookup. |
| `Tokenizer.is_special(id) -> bool` | Whether an id is a special token. |
| `Tokenizer.bos_id()` / `eos_id()` / `unk_id()` / `pad_id()` | `Option<u32>` special ids. |
| `Info { source, model, vocab_size, merges, added_tokens, special_tokens, bos_id, eos_id, unk_id, pad_id, normalizer, pre_tokenizer, decoder, post_processor }` | Summary returned by `info`. |
| `Error { message }` | Load or runtime error. |
| `ModelKind`, `Normalizer`, `SplitBehavior`, `PreTok`, `PostItem`, `PostProc`, `Decoder`, `TruncStrategy`, `TruncDirection`, `PadDirection`, `Truncation`, `Padding`, `AddedToken` | Configuration types exposed on `Tokenizer`. |

All load functions fail with `Error` and need `std.sys.Fs`.

### Supported tokenizer features

- **Models** — byte-level BPE (GPT-2, Qwen2, Llama-3 style), SentencePiece-style BPE (Gemma 4, GGUF `llama` vocabularies), WordPiece (BERT), Unigram (SentencePiece `tokenizer.json`, Viterbi decoding with `unk_score = min_score - 10`), `ignore_merges`, `byte_fallback` and `fuse_unk`.
- **Normalizers** — `BertNormalizer` (`clean_text`, `handle_chinese_chars`, `lowercase`, `strip_accents`), `Lowercase`, `StripAccents`, `Replace` (string and regex), `Prepend`, `Strip`, `NFC`, `NFD`, `NFKC`, `NFKD`, `Sequence`.
- **Pre-tokenizers** — `ByteLevel`, `Split` (GPT-2, Qwen2 and Llama-3 patterns are hand-written scanners; other regex patterns go through `pkg/regex` PCRE), `Split` with literal patterns, `Metaspace`, `Digits`, `BertPreTokenizer`, `Whitespace`, `WhitespaceSplit`, `Punctuation`, `Sequence`.
- **Post-processors** — `TemplateProcessing` (single and pair templates, with special-token ids and type ids), `BertProcessing`, `RobertaProcessing`.
- **Decoders** — `ByteLevel`, `WordPiece` (with cleanup), `Metaspace`, `Replace`, `ByteFallback`, `Fuse`, `Strip`, `Spm`, `Sequence`.
- **Truncation / padding** — `tokenizer.json` `truncation` and `padding` configs (including `{"strategy": {"Fixed": N}}`), `LongestFirst` / `OnlyFirst` / `OnlySecond`, left/right directions, stride, `pad_to_multiple_of`, and library/CLI configuration.
- **Added tokens** — matched atomically before the model with leftmost-longest Aho-Corasick matching, `special`, `single_word`, `lstrip`, `rstrip`, `normalized`.
- **GGUF** — reads `tokenizer.ggml.{model,pre,tokens,token_type,merges,scores,bos_token_id,eos_token_id,unknown_token_id,padding_token_id,add_bos_token,add_eos_token,add_space_prefix}`; maps `gpt2`/`qwen2`/`pixtral`/`tekken`/`llama3`/`lfm2` pre-tokenizers, `bert` WordPiece and `llama` SentencePiece BPE.

## Compatibility

`compat/run.py` compares btok with HuggingFace tokenizers 0.23.3 on every case in `compat/corpus.json` (791 committed cases: curated edge cases, random strings over a mixed alphabet, and random Unicode codepoint strings). For each model it checks nine operations:

| Check | btok | HuggingFace reference |
| --- | --- | --- |
| `encode` | `btok encode` | `tok.encode(text).ids` |
| `encode_no_special` | `btok encode --no-special-tokens` | `tok.encode(text, add_special_tokens=False).ids` |
| `decode` | `btok decode` | `tok.decode(ids, skip_special_tokens=True)` |
| `decode_keep_special` | `btok decode --keep-special-tokens` | `tok.decode(ids, skip_special_tokens=False)` |
| `encode_pair` | `btok encode --pair PAIR` | `tok.encode(text, PAIR).ids` |
| `encode_pair_no_special` | `btok encode --pair PAIR --no-special-tokens` | `tok.encode(text, PAIR, add_special_tokens=False).ids` |
| `encode_trunc_pad` | `btok encode --max-length 16 --pad-to 24` | `enable_truncation(16)` + `enable_padding(length=24)` |
| `encode_trunc_pad_left` | `btok encode --max-length 16 --truncation-direction left --pad-to 24 --pad-direction left` | left truncation + left padding |
| `encode_pair_trunc_pad` | `btok encode --pair PAIR --max-length 16 --pad-to 24` | pair encode with truncation + padding |

```
$ python compat/run.py --models gpt2,bert,dory2,deepseek,qwen4,glm,gemma4,muse,lfm3 --offline
...
compat: 7119/7119 cases passed (100.0%)
```

Results on the models tested (791/791 cases × 9 checks = 100% each):

| Model | Source | Cases (× 9 checks) |
| --- | --- | --- |
| `openai-community/gpt2` | `tokenizer.json` | 791/791 (100%) |
| `google-bert/bert-base-uncased` | `tokenizer.json` | 791/791 (100%) |
| `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` | `tokenizer.json` | 791/791 (100%) |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `tokenizer.json` | 791/791 (100%) |
| `Qwen/Qwen4-35B-A3B` | `tokenizer-compat/tokenizer.json` | 791/791 (100%) |
| `zai-org/GLM-5.4` | `tokenizer.json` | 791/791 (100%) |
| `google/gemma-4-E2B-it` | `tokenizer.json` | 791/791 (100%) |
| `meta-models/Muse-Glimmer-1.5-30B` | `tokenizer.json` | 791/791 (100%) |
| `LiquidAI/LFM3-1.7B` | `tokenizer.json` | 791/791 (100%) |
| `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` | GGUF (`tokenizer.ggml.*`) | 791/791 (100%) |
| `Akahsizrr/voltron-1.4-mini-GGUF` (Voltron 1.4 Mini) | GGUF, compared with `LiquidAI/LFM3-1.7B` `tokenizer.json` | 791/791 (100%) |

Model files are downloaded into `compat/models/` on first use (gitignored); `--offline` uses only local files, and `BTOK_MODEL_<NAME>` can point at an existing file. The GGUF comparison is:

```sh
python compat/run.py --gguf path/to/model.gguf --gguf-model dory2
python compat/run.py --gguf path/to/voltron.gguf --gguf-model lfm3
```

Synthetic fixtures exercise the paths the nine production models do not use, each checked against HuggingFace on the same 9 operations (100%): a Unigram `tokenizer.json` with Metaspace and byte fallback, a SentencePiece-style BPE `tokenizer.json` with `byte_fallback`, `fuse_unk` and a `Sequence[Replace, ByteFallback, Fuse]` decoder, and an `ignore_merges` tokenizer on the 791-case corpus (791/791 each); NFC/NFD/NFKC/NFKD normalizers (on both WordPiece and BPE bases), `Digits` pre-tokenizers (runs and individual digits), `RobertaProcessing`, and a `Sequence[NFKC, Lowercase, Strip]` normalizer chain on a 197-case normalization corpus (197/197 each).

A harsher fuzz pass samples random codepoints across the whole Unicode range (`--fuzz 6000 --fuzz-seed 99`, 6,791 cases total):

| Model | Cases (× 9 checks) |
| --- | --- |
| gpt2 | 6791/6791 (100%) |
| dory2 | 6791/6791 (100%) |
| deepseek | 6791/6791 (100%) |
| qwen4 | 6791/6791 (100%) |
| glm | 6791/6791 (100%) |
| gemma4 | 6791/6791 (100%) |
| muse | 6791/6791 (100%) |
| lfm3 | 6791/6791 (100%) |
| bert | 6787/6791 (99.94%) |

The 4 BERT mismatches are all single strings where HuggingFace's bundled Unicode category tables disagree with Unicode 16.0 (which btok generates its tables from via `tools/gen_unicode.py`):

- **Newer punctuation** (U+2E59 `Ps`, U+16FE2 `Po`, U+11B04 `Po`): btok splits on them as punctuation; HuggingFace keeps them inside the word, producing `[UNK]`.
- **Newly assigned combining marks** (e.g. U+11A51 `Mn`): btok strips them as `Mn` under `strip_accents`; HuggingFace's older table does not know them and keeps them, producing `[UNK]`.
- **Unassigned codepoints** (e.g. U+CAF59 `Cn`): btok removes them as control characters under `clean_text`; HuggingFace keeps them.

The same Unicode-version differences apply to `strip_accents` on marks added after HuggingFace's table snapshot. All curated corpus cases pass 100% on every model.

### Differences from HuggingFace tokenizers

- **Unicode tables** — generated from Python 3.14's Unicode 16.0 database (`tools/gen_unicode.py`) rather than HuggingFace's older bundled tables; see the gaps above.
- **Unsupported model types** — BPE, WordPiece and Unigram are implemented; other model types are rejected with an error naming the type.
- **Unsupported normalizer/pre-tokenizer/decoder types** — unknown types fail at load time with a message naming the type; `Split` patterns other than GPT-2/Qwen2/Llama-3 go through `pkg/regex` PCRE, which may reject exotic regex syntax.
- **Precompiled normalizers** — SentencePiece `Precompiled` normalizers are not implemented; `tokenizer.json` files that use one fail at load time.
- **GGUF Unigram** — GGUF vocabularies with `tokenizer.ggml.model = "llama"` are loaded as SentencePiece BPE; Unigram scoring from the GGUF `scores` array is not implemented (Unigram is supported through `tokenizer.json`).
- **Truncation** — `encode` returns the truncated sequence; overflowing-token stride windows (`return_overflowing_tokens`) are not exposed. `--stride` is stored in the truncation config and reported by `info`.
- **Padding** — single-sequence padding and `pad_to_multiple_of` are supported; batch-longest padding (`length = 0`) pads to the sequence's own length when encoding one text at a time.
- **Voltron 1.4 Mini GGUF** — the GGUF metadata marks `<|tool_call_start|>` (124905) and `<|tool_call_end|>` (124906) as special tokens while `LiquidAI/LFM3-1.7B`'s `tokenizer.json` marks them non-special; the GGUF also carries 2,967 unused `[PAD...]` tokens (128,000 vs 125,033) and explicit BOS/EOS/PAD ids (124894/124900/124893). Base vocabulary, merges and added-token contents match, and the 791-case corpus (which does not contain those two tokens) passes 100%; decoding ids that contain 124905/124906 with `skip_special_tokens=True` is the one place the two sources differ.

## Benchmarks

`bench/run_all.py` benchmarks btok and the Python `tokenizers` library on the same 262,283-byte mixed-text corpus (`bench/data/bench.txt`, 3,336 lines of prose, code, JSON, numbers, punctuation and Unicode), 20 iterations per run, 5 runs per engine, reporting the median. Each engine loads the tokenizer, warms up twice, then times encode and decode separately.

Median of 5 runs (Windows 11 x86_64, Blood 0.0.22 `--release --lto full`, Python 3.14.10 + tokenizers 0.23.3):

| Engine | Model | Encode ms | Decode ms | Encode MB/s | Decode MB/s | Encode tok/s | Decode tok/s | Load ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **btok** | gpt2 | **11.14** | **5.49** | **23.5** | **47.6** | **11.11 M** | **22.53 M** | **32.4** |
| hf-python | gpt2 | 144.64 | 19.60 | 1.8 | 13.3 | 0.86 M | 6.31 M | 84.8 |
| **btok** | bert | **32.29** | **17.05** | **8.1** | **16.1** | **3.29 M** | **6.23 M** | **6.8** |
| hf-python | bert | 233.07 | 100.03 | 1.1 | 2.7 | 0.46 M | 1.06 M | 30.5 |
| **btok** | dory2 | **12.41** | **5.31** | **21.1** | **49.3** | **8.58 M** | **20.08 M** | **201.0** |
| hf-python | dory2 | 140.27 | 17.40 | 1.9 | 15.0 | 0.76 M | 6.12 M | 508.0 |
| **btok** | deepseek | **24.62** | **4.84** | **10.7** | **54.2** | **3.73 M** | **18.97 M** | **113.9** |
| hf-python | deepseek | 167.24 | 17.31 | 1.6 | 15.2 | 0.55 M | 5.30 M | 205.0 |
| **btok** | qwen4 | **20.26** | **4.10** | **12.9** | **63.1** | **4.71 M** | **23.27 M** | **175.8** |
| hf-python | qwen4 | 150.75 | 15.38 | 1.7 | 16.8 | 0.63 M | 6.20 M | 520.4 |
| **btok** | glm | **21.11** | **4.63** | **12.4** | **56.4** | **4.37 M** | **19.89 M** | **201.9** |
| hf-python | glm | 144.45 | 17.92 | 1.8 | 14.6 | 0.64 M | 5.14 M | 612.9 |
| **btok** | gemma4 | **28.57** | **7.93** | **9.2** | **33.1** | **3.36 M** | **12.09 M** | **474.8** |
| hf-python | gemma4 | 121.54 | 45.90 | 2.2 | 5.7 | 0.79 M | 2.09 M | 1129.8 |
| **btok** | muse | **25.61** | **4.27** | **10.2** | **61.5** | **3.27 M** | **19.60 M** | **292.2** |
| hf-python | muse | 141.17 | 16.19 | 1.9 | 16.2 | 0.59 M | 5.17 M | 787.2 |
| **btok** | lfm3 | **20.52** | **4.77** | **12.8** | **54.8** | **4.47 M** | **19.24 M** | **205.2** |
| hf-python | lfm3 | 154.09 | 17.48 | 1.7 | 15.0 | 0.60 M | 5.25 M | 570.4 |
| **btok** | dory2-gguf | **13.52** | **4.94** | **19.4** | **53.0** | **7.88 M** | **21.57 M** | **119.1** |
| **btok** | voltron-gguf | **24.81** | **5.57** | **10.6** | **46.9** | **3.70 M** | **16.46 M** | **123.8** |

- btok encodes **13.0×** faster than Python on gpt2, **7.2×** on bert, **11.3×** on dory2, **6.8×** on deepseek, **7.4×** on qwen4, **6.8×** on glm, **4.3×** on gemma4, **5.5×** on muse and **7.5×** on lfm3; decodes **3.6×**, **5.9×**, **3.3×**, **3.6×**, **3.8×**, **3.9×**, **5.8×**, **3.8×** and **3.7×** faster.
- btok loads tokenizers **2.6×** faster on gpt2, **4.5×** on bert, **2.5×** on dory2, **1.8×** on deepseek, **3.0×** on qwen4, **3.0×** on glm, **2.4×** on gemma4, **2.7×** on muse and **2.8×** on lfm3. The Dory2 GGUF vocabulary loads in **119 ms** from the 4.64 GB model file; the Voltron 1.4 Mini GGUF vocabulary loads in **124 ms** from the 3.99 GB file.
- On the Dory2 GGUF file, `llama-tokenize` (llama.cpp, `--no-escape`) produces the same 106,532 token ids as btok on the benchmark text, in 1,089 ms wall time including loading the model, versus btok's 13.5 ms encode after a 119 ms load.
- Startup: `btok --version` takes **11 ms** (median), `btok info gpt2.tokenizer.json` **51 ms**; `python -c "import tokenizers"` takes **127 ms** and loading gpt2 in Python **208 ms**.
- Binary size: `btok.exe` is **1,347,584 bytes** (~1.29 MiB).
- An A/B run against the v0.1.0 benchmark binary on gpt2 shows no regression (v0.1.1 7.5–7.6 ms encode vs v0.1.0 7.7–8.6 ms across alternating runs; the table above is a single all-models session and reflects machine noise).

Raw medians, min and max are in [`bench/results.json`](bench/results.json).

### Reproducing

```sh
# btok benchmark binary
blood build btok.bench.main --release --lto full -o bench/btok_bench.exe

# benchmark corpus (deterministic)
python bench/make_data.py

# run btok and HF tokenizers (5 runs, medians), write results.json
python bench/run_all.py --runs 5 --iters 20 \
  --models gpt2,bert,dory2,deepseek,qwen4,glm,gemma4,muse,lfm3 \
  --json-out bench/results.json

# optional: benchmark a GGUF vocabulary and compare ids with llama.cpp's llama-tokenize
python bench/run_all.py --runs 5 --iters 20 --models gpt2,bert,dory2 \
  --gguf path/to/model.gguf --llama-tokenize path/to/llama-tokenize --json-out bench/results.json
```

`bench/bench.blood` is the btok benchmark driver (standalone binary), `bench/bench.py` is the Python `tokenizers` driver, and `bench/make_data.py` regenerates `bench/data/bench.txt`.

## Project layout

```
btok/
  package.blood        package manifest (name, version, entry, toolchain, deps)
  package.lock         locked dependency graph (gguf, regex)
  blood-lint.json      lint configuration (allows unwired_export)
  lib.blood            public API: Tokenizer, load/encode/decode/count/info, types
  main.blood           CLI entry point (encode, decode, count, info, batch)
  json_load.blood      HuggingFace tokenizer.json parser
  gguf_load.blood      GGUF tokenizer metadata loader (via pkg/gguf)
  encode.blood         normalize + pre-tokenize + model + truncation/padding pipeline
  decode.blood         decoders (ByteLevel, WordPiece, Metaspace, Replace, ByteFallback, Fuse, Strip, Spm, Sequence)
  bpe.blood            byte-level and SentencePiece BPE: byte tables, merge heap, byte fallback, fuse_unk
  unigram.blood        Unigram Viterbi model with byte fallback and fuse_unk
  wordpiece.blood      WordPiece greedy longest-match
  pretok.blood         normalizers (incl. NFC/NFD/NFKC/NFKD) and pre-tokenizer scanners
  added.blood          added-token splitting (Aho-Corasick, leftmost-longest)
  describe.blood       human-readable descriptions for info
  unicode.blood        Unicode classification, case mapping, accent stripping, normalization
  unicode_data.blood   generated Unicode tables (from tools/gen_unicode.py)
  tools/
    gen_unicode.py     regenerates unicode_data.blood from Python's unicodedata
  btok_tests.blood     unit, property and GGUF tests (24 tests)
  compat/
    corpus.json        791-case compatibility corpus
    make_corpus.py     regenerates corpus.json
    run.py             compares btok with HF tokenizers on the corpus
  bench/
    bench.blood        btok benchmark driver (standalone binary)
    bench.py           Python tokenizers benchmark driver
    make_data.py       regenerates bench/data/bench.txt
    run_all.py         runs both engines, reports medians, writes results.json
    data/bench.txt     262 KB mixed-text benchmark corpus
    results.json       latest benchmark medians
  LICENSE              MIT
```

## Tests

```sh
blood test            # 24 unit, property and GGUF tests
python compat/run.py --models gpt2,bert,dory2,deepseek,qwen4,glm,gemma4,muse,lfm3 --offline
```

The Blood test suite uses small synthetic tokenizer fixtures (no external files): byte-level BPE round trips, merge rank priority, byte-level mapping for non-ASCII bytes, added and special tokens, WordPiece segmentation and post-processing, `max_input_chars_per_word`, metadata and lookup, empty input and unknown ids, malformed input errors, a synthetic GGUF file parsed through `pkg/gguf`, a deterministic property test over 200 pseudo-random strings, Unigram Viterbi with byte fallback and Metaspace, SentencePiece-style BPE with `byte_fallback` and a sequence decoder, `ignore_merges`, truncation and padding, post-processor added tokens counting against truncation, pair templates, `tokenizer.json` truncation/padding config, the strip decoder, Unicode normalization forms (NFC/NFD/NFKC/NFKD), the `Digits` pre-tokenizer, `RobertaProcessing`, and the GGUF `lfm2` pre-tokenizer with `ignore_merges`.

## Building notes (Windows)

- Blood 0.0.22 needs LLVM on `PATH` (`C:\Program Files\LLVM\bin`) and the Blood `bin` folder.
- Native Windows binaries need Windows paths for file arguments; Git Bash `/tmp/...` paths are not understood by the binary.
- `blood build btok.main --release --lto full -o btok.exe` produces a ~1.35 MB standalone executable.
- `blood pkg lock` regenerates `package.lock` after dependency changes.

## License

MIT © 2026 Mark Gatcha. See [LICENSE](LICENSE).
