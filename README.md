# btok

A HuggingFace-tokenizers-compatible tokenizer library and CLI written in [Blood](https://github.com/blood-lang/blood). Byte-level BPE, WordPiece and SentencePiece, loading HuggingFace `tokenizer.json` and GGUF vocabularies (via `pkg/gguf`), with a compatibility suite against HuggingFace tokenizers 0.23.3 and benchmarks.

- **Compatible** — matches HuggingFace tokenizers 0.23.3 on 791/791 corpus cases × 4 checks (encode, encode without special tokens, decode, decode keeping special tokens) for GPT-2, BERT and Dory2 `tokenizer.json`, and for the Dory2 GGUF vocabulary.
- **Fast** — 7.7–15.9× faster encoding and 3.3–5.8× faster decoding than the Python `tokenizers` library on the included benchmark, with 2–5× faster model loading.
- **Small** — a single ~1.05 MB native binary with no runtime dependencies beyond the Blood standard library.
- **Practical** — byte-level BPE with rank-ordered merges, WordPiece with BERT normalization, added/special tokens, post-processors, decoders, GGUF metadata loading, and a CLI with JSON output.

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
post_processor: TemplateProcessing(#101 A #102)
```

Text can come from stdin (`-`), and `--json` emits machine-readable output:

```sh
$ echo "Hello, world!" | btok encode gpt2.tokenizer.json - --json
{"ids":[15496,11,995,0,198],"count":5}

$ echo "15496 11 995" | btok decode gpt2.tokenizer.json -
Hello, world

$ btok info gpt2.tokenizer.json --json
{"source":"tokenizer.json","model":"BPE","vocab_size":50257,"merges":50000,"added_tokens":1,"special_tokens":1,"bos_id":-1,"eos_id":-1,"unk_id":-1,"pad_id":-1,"normalizer":"none","pre_tokenizer":"ByteLevel(add_prefix_space=false, use_regex=true)","decoder":"ByteLevel","post_processor":"none"}
```

## CLI

```
btok encode <tokenizer> <text|-> [--json] [--no-special-tokens]
btok decode <tokenizer> <ids...|-> [--json] [--keep-special-tokens]
btok count <tokenizer> <text|-> [--json] [--no-special-tokens]
btok info <tokenizer> [--json]
btok --version
btok --help
```

- `<tokenizer>` is a HuggingFace `tokenizer.json` or a GGUF file; the format is detected from the file header.
- `encode` writes space-separated token ids and a newline. It adds special tokens the way `tokenizer.encode(text)` does (e.g. BERT's `[CLS] ... [SEP]`); `--no-special-tokens` matches `encode(text, add_special_tokens=False)`.
- `decode` reads ids as arguments or from stdin (whitespace- or comma-separated) and writes the decoded text. It skips special tokens the way `tokenizer.decode(ids)` does by default; `--keep-special-tokens` matches `decode(ids, skip_special_tokens=False)`.
- `count` prints the number of ids `encode` would produce.
- `info` prints vocabulary size, merge count, added/special token counts, BOS/EOS/UNK/PAD ids and the normalizer, pre-tokenizer, decoder and post-processor descriptions.
- Exit codes: `0` success, `1` tokenizer/input error, `2` usage error.
- `btok batch <tokenizer>` and `btok batch-decode <tokenizer>` are line-oriented helpers used by the compatibility harness (hex-encoded UTF-8 lines in, JSON lines / hex lines out).

## Library

Add the package to a Blood project:

```sh
blood pkg add github:Markgatcha/btok@v0.1.0 --caps Fs,Stdio,Env,Clock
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
| `encode(tok, text) -> Vec<u32>` | Encode text, applying the post-processor (e.g. BERT's `[CLS] ... [SEP]`). |
| `decode(tok, ids) -> str` | Decode ids, skipping special tokens. |
| `count(tok, text) -> u64` | Number of ids `encode` produces. |
| `info(tok) -> Info` | Vocabulary and configuration summary. |
| `Tokenizer.encode_with(text, add_special_tokens) -> Vec<u32>` | Encode with or without special tokens. |
| `Tokenizer.decode_with(ids, skip_special_tokens) -> str` | Decode with or without special tokens. |
| `Tokenizer.vocab_size() -> u64` | Number of tokens in the vocabulary (including added tokens). |
| `Tokenizer.token_to_id(token) -> Option<u32>` / `Tokenizer.id_to_token(id) -> Option<str>` | Vocabulary lookup. |
| `Tokenizer.is_special(id) -> bool` | Whether an id is a special token. |
| `Tokenizer.bos_id()` / `eos_id()` / `unk_id()` / `pad_id()` | `Option<u32>` special ids. |
| `Info { source, model, vocab_size, merges, added_tokens, special_tokens, bos_id, eos_id, unk_id, pad_id, normalizer, pre_tokenizer, decoder, post_processor }` | Summary returned by `info`. |
| `Error { message }` | Load or runtime error. |
| `ModelKind`, `Normalizer`, `SplitBehavior`, `PreTok`, `PostProc`, `Decoder`, `AddedToken` | Configuration types exposed on `Tokenizer`. |

All load functions fail with `Error` and need `std.sys.Fs`.

### Supported tokenizer features

- **Models** — byte-level BPE (GPT-2, Qwen2, Llama-3 style), WordPiece (BERT), SentencePiece BPE (GGUF `llama` vocabularies, best-effort).
- **Normalizers** — `BertNormalizer` (`clean_text`, `handle_chinese_chars`, `lowercase`, `strip_accents`), `Lowercase`, `StripAccents`, `Replace`, `Prepend`, `Sequence`.
- **Pre-tokenizers** — `ByteLevel`, `Split` (GPT-2 and Qwen2 patterns are hand-written scanners; other regex patterns go through `pkg/regex` PCRE), `BertPreTokenizer`, `Whitespace`, `WhitespaceSplit`, `Punctuation`, `Sequence`.
- **Post-processors** — `TemplateProcessing`, `BertProcessing`.
- **Decoders** — `ByteLevel`, `WordPiece` (with cleanup), `Spm`, `Sequence`.
- **Added tokens** — matched atomically before the model with leftmost-longest Aho-Corasick matching, `special`, `single_word`, `lstrip`, `rstrip`.
- **GGUF** — reads `tokenizer.ggml.{model,pre,tokens,token_type,merges,scores,bos_token_id,eos_token_id,unknown_token_id,padding_token_id,add_bos_token,add_eos_token,add_space_prefix}`; maps `gpt2`/`qwen2`/`pixtral`/`tekken`/`llama3` pre-tokenizers, `bert` WordPiece and `llama` SentencePiece.

## Compatibility

`compat/run.py` compares btok with HuggingFace tokenizers 0.23.3 on every case in `compat/corpus.json` (791 committed cases: curated edge cases, random strings over a mixed alphabet, and random Unicode codepoint strings). For each model it checks four operations:

| Check | btok | HuggingFace reference |
| --- | --- | --- |
| `encode` | `btok encode` | `tok.encode(text).ids` |
| `encode_no_special` | `btok encode --no-special-tokens` | `tok.encode(text, add_special_tokens=False).ids` |
| `decode` | `btok decode` | `tok.decode(ids, skip_special_tokens=True)` |
| `decode_keep_special` | `btok decode --keep-special-tokens` | `tok.decode(ids, skip_special_tokens=False)` |

```
$ python compat/run.py
gpt2: 791/791 cases match all four checks (100.00%)
bert: 791/791 cases match all four checks (100.00%)

compat: 1582/1582 cases passed (100.0%)
```

Results on the models tested:

| Model | Source | Cases (× 4 checks) |
| --- | --- | --- |
| `openai-community/gpt2` | `tokenizer.json` | 791/791 (100%) |
| `google-bert/bert-base-uncased` | `tokenizer.json` | 791/791 (100%) |
| `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` | `tokenizer.json` | 791/791 (100%) |
| `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` | GGUF (`tokenizer.ggml.*`) | 791/791 (100%) |

Model files are downloaded into `compat/models/` on first use (gitignored); `--offline` uses only local files, and `BTOK_MODEL_<NAME>` can point at an existing file. The GGUF comparison is:

```sh
python compat/run.py --gguf path/to/model.gguf --gguf-model dory2
```

A harsher fuzz pass samples random codepoints across the whole Unicode range (`--fuzz 6000 --fuzz-seed 99`):

| Model | Cases (× 4 checks) |
| --- | --- |
| gpt2 | 6791/6791 (100%) |
| dory2 | 6791/6791 (100%) |
| bert | 6787/6791 (99.94%) |

The 4 BERT mismatches are 2 strings where HuggingFace's bundled Unicode category tables disagree with Unicode 16.0 (which btok generates its tables from via `tools/gen_unicode.py`):

- **Newly assigned combining marks** (e.g. U+1DA51): btok strips them as `Mn` under `strip_accents`; HuggingFace's older table does not know them and keeps them, producing `[UNK]`.
- **Newly assigned punctuation** (e.g. U+2E59): btok splits on it as punctuation; HuggingFace keeps it inside the word, producing `[UNK]`.
- **Private-use / unassigned codepoints** (e.g. U+CAF59): btok removes `Co` as a control character; HuggingFace keeps them.

The same Unicode-version differences apply to `strip_accents` on marks added after HuggingFace's table snapshot. All curated corpus cases pass 100% on every model.

### Differences from HuggingFace tokenizers

- **Unicode tables** — generated from Python 3.14's Unicode 16.0 database (`tools/gen_unicode.py`) rather than HuggingFace's older bundled tables; see the gaps above.
- **Unsupported model types** — only BPE and WordPiece are implemented; `Unigram` and other model types are rejected with an error.
- **Unsupported normalizer/pre-tokenizer/decoder types** — unknown types fail at load time with a message naming the type; `Split` patterns other than GPT-2/Qwen2 go through `pkg/regex` PCRE, which may reject exotic regex syntax.
- **SentencePiece** — the GGUF `llama` path is best-effort and has not been validated against a real SentencePiece model; `tokenizer.json` SentencePiece models are not supported.
- **Truncation / padding** — not implemented; the CLI and library encode and decode whole inputs.
- **Pair encoding** — `TemplateProcessing` only implements the single-sequence template (`single`); pair templates are not applied.

## Benchmarks

`bench/run_all.py` benchmarks btok and the Python `tokenizers` library on the same 262,283-byte mixed-text corpus (`bench/data/bench.txt`, 3,336 lines of prose, code, JSON, numbers, punctuation and Unicode), 20 iterations per run, 5 runs per engine, reporting the median. Each engine loads the tokenizer, warms up twice, then times encode and decode separately.

Median of 5 runs (Windows 11 x86_64, Blood 0.0.22 `--release --lto full`, Python 3.14.10 + tokenizers 0.23.3):

| Engine | Model | Encode ms | Decode ms | Encode MB/s | Decode MB/s | Encode tok/s | Decode tok/s | Load ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **btok** | gpt2 | **8.95** | **5.28** | **29.3** | **49.5** | **13.83 M** | **23.44 M** | **32.1** |
| hf-python | gpt2 | 142.08 | 17.52 | 1.8 | 14.9 | 0.87 M | 7.06 M | 78.4 |
| **btok** | bert | **27.21** | **13.14** | **9.6** | **20.9** | **3.90 M** | **8.08 M** | **6.4** |
| hf-python | bert | 210.17 | 75.59 | 1.2 | 3.6 | 0.50 M | 1.40 M | 25.3 |
| **btok** | dory2 | **11.52** | **4.73** | **22.8** | **55.3** | **9.24 M** | **22.51 M** | **186.4** |
| hf-python | dory2 | 139.36 | 15.37 | 1.9 | 17.0 | 0.76 M | 6.93 M | 509.3 |
| **btok** | dory2-gguf | **11.20** | **4.85** | **23.4** | **54.0** | **9.52 M** | **21.97 M** | **122.4** |

- btok encodes **15.9×** faster than Python on gpt2, **7.7×** on bert and **12.1×** on dory2; decodes **3.3×**, **5.8×** and **3.3×** faster.
- btok loads tokenizers **2.4×** faster on gpt2, **4.0×** on bert and **2.7×** on dory2; the Dory2 GGUF vocabulary loads in **122 ms** from the 4.64 GB model file.
- On the Dory2 GGUF file, `llama-tokenize` (llama.cpp, `--no-escape`) produces the same 106,532 token ids as btok on the benchmark text, in 1,063 ms wall time including loading the model, versus btok's 11.2 ms encode after a 122 ms load.
- Startup: `btok --version` takes **12 ms** (median), `btok info gpt2.tokenizer.json` **55 ms**; `python -c "import tokenizers"` takes **107 ms** and loading gpt2 in Python **204 ms**.
- Binary size: `btok.exe` is **1,104,896 bytes** (~1.05 MB).

Raw medians, min and max are in [`bench/results.json`](bench/results.json).

### Reproducing

```sh
# btok benchmark binary
blood build btok.bench.main --release --lto full -o bench/btok_bench.exe

# benchmark corpus (deterministic)
python bench/make_data.py

# run btok and HF tokenizers (5 runs, medians), write results.json
python bench/run_all.py --runs 5 --iters 20 --models gpt2,bert,dory2 --json-out bench/results.json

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
  lib.blood            public API: Tokenizer, load/encode/decode/count/info, types
  main.blood           CLI entry point (encode, decode, count, info, batch)
  json_load.blood      HuggingFace tokenizer.json parser
  gguf_load.blood      GGUF tokenizer metadata loader (via pkg/gguf)
  encode.blood         normalize + pre-tokenize + model pipeline
  decode.blood         decoders (ByteLevel, WordPiece, Spm, Sequence)
  bpe.blood            byte-level BPE: byte tables, merge heap, SentencePiece pieces
  wordpiece.blood      WordPiece greedy longest-match
  pretok.blood         normalizers and pre-tokenizer scanners (GPT-2, Qwen2, BERT, ...)
  added.blood          added-token splitting (Aho-Corasick, leftmost-longest)
  describe.blood       human-readable descriptions for info
  unicode.blood        Unicode classification, case mapping, accent stripping
  unicode_data.blood   generated Unicode tables (from tools/gen_unicode.py)
  tools/
    gen_unicode.py     regenerates unicode_data.blood from Python's unicodedata
  btok_tests.blood     unit, property and GGUF tests (12 tests)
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
blood test            # 12 unit, property and GGUF tests
python compat/run.py  # 791/791 gpt2 and bert compatibility cases
```

The Blood test suite uses small synthetic tokenizer fixtures (no external files): byte-level BPE round trips, merge rank priority, byte-level mapping for non-ASCII bytes, added and special tokens, WordPiece segmentation and post-processing, `max_input_chars_per_word`, metadata and lookup, empty input and unknown ids, malformed input errors, a synthetic GGUF file parsed through `pkg/gguf`, and a deterministic property test over 200 pseudo-random strings.

## Building notes (Windows)

- Blood 0.0.22 needs LLVM on `PATH` (`C:\Program Files\LLVM\bin`) and the Blood `bin` folder.
- Native Windows binaries need Windows paths for file arguments; Git Bash `/tmp/...` paths are not understood by the binary.
- `blood build btok.main --release --lto full -o btok.exe` produces a ~1.05 MB standalone executable.
- `blood pkg lock` regenerates `package.lock` after dependency changes.

## License

MIT © 2026 Mark Gatcha. See [LICENSE](LICENSE).
