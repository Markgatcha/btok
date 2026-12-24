#!/usr/bin/env python3
"""HuggingFace tokenizers benchmark driver (reference for bench/bench.blood).

Usage: python bench/bench.py <label> <tokenizer> <text> [iters]

Prints one line in the same format as the btok benchmark binary:
  hf-python <label> bytes=... tokens=... iters=... load_ns=... encode_ns=...
            decode_ns=... encode_mb_s=... decode_mb_s=... encode_tokens_s=...
            decode_tokens_s=...
"""
import sys
import time

from tokenizers import Tokenizer


def main():
    if len(sys.argv) < 4:
        print("usage: bench.py <label> <tokenizer> <text> [iters]", file=sys.stderr)
        return 2
    label, tok_path, text_path = sys.argv[1], sys.argv[2], sys.argv[3]
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    with open(text_path, encoding="utf-8", newline="") as f:
        text = f.read()
    t0 = time.perf_counter_ns()
    tok = Tokenizer.from_file(tok_path)
    load_ns = time.perf_counter_ns() - t0
    for _ in range(2):
        ids = tok.encode(text).ids
        tok.decode(ids)
    t0 = time.perf_counter_ns()
    total_tokens = 0
    for _ in range(iters):
        ids = tok.encode(text).ids
        total_tokens += len(ids)
    enc_ns = time.perf_counter_ns() - t0
    ids = tok.encode(text).ids
    tokens = len(ids)
    t0 = time.perf_counter_ns()
    total_bytes = 0
    for _ in range(iters):
        s = tok.decode(ids)
        total_bytes += len(s.encode("utf-8"))
    dec_ns = time.perf_counter_ns() - t0
    bytes_ = len(text.encode("utf-8"))
    enc_per = enc_ns // iters
    dec_per = dec_ns // iters
    enc_mb_s = (bytes_ * iters / 1e6) / (enc_ns / 1e9)
    dec_mb_s = (total_bytes / 1e6) / (dec_ns / 1e9)
    enc_tok_s = total_tokens / (enc_ns / 1e9)
    dec_tok_s = (tokens * iters) / (dec_ns / 1e9)
    print(
        f"hf-python {label} bytes={bytes_} tokens={tokens} iters={iters} load_ns={load_ns} "
        f"encode_ns={enc_per} decode_ns={dec_per} encode_mb_s={enc_mb_s:.1f} decode_mb_s={dec_mb_s:.1f} "
        f"encode_tokens_s={enc_tok_s:.0f} decode_tokens_s={dec_tok_s:.0f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
