#!/usr/bin/env python3
"""Compatibility harness: compare btok with HuggingFace tokenizers on compat/corpus.json.

For every model and every corpus case the harness compares nine operations
against the reference `tokenizers` Python library:

  encode                btok encode (with special tokens)          vs tok.encode(text).ids
  encode_no_special     btok encode --no-special-tokens            vs tok.encode(text, add_special_tokens=False).ids
  decode                btok decode (skip special tokens)          vs tok.decode(ids, skip_special_tokens=True)
  decode_keep_special   btok decode --keep-special-tokens          vs tok.decode(ids, skip_special_tokens=False)
  encode_pair           btok encode --pair PAIR                    vs tok.encode(text, PAIR).ids
  encode_pair_no_special btok encode --pair PAIR --no-special-tokens vs tok.encode(text, PAIR, add_special_tokens=False).ids
  encode_trunc_pad      btok encode --max-length 16 --pad-to 24    vs tok.enable_truncation(16); tok.enable_padding(length=24)
  encode_trunc_pad_left btok encode --max-length 16 --truncation-direction left
                                 --pad-to 24 --pad-direction left  vs tok.enable_truncation(16, direction='left'); tok.enable_padding(length=24, direction='left')
  encode_pair_trunc_pad btok encode --pair PAIR --max-length 16 --pad-to 24
                                                                   vs pair encode with truncation(16) + padding(24)

Usage:
  python compat/run.py [--btok PATH] [--models gpt2,bert,...] [--corpus PATH]
                       [--filter TAG] [--verbose] [--max-report N]
                       [--json-out PATH] [--offline]
  python compat/run.py --gguf PATH --gguf-model lfm3

Model files are downloaded into compat/models/ on first use (gitignored).
Requires: pip install tokenizers==0.23.3
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS_DIR = os.path.join(HERE, "models")
PAIR_TEXT = "What is your name?"

MODELS = {
    "gpt2": {
        "repo": "openai-community/gpt2",
        "url": "https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json",
    },
    "bert": {
        "repo": "google-bert/bert-base-uncased",
        "url": "https://huggingface.co/google-bert/bert-base-uncased/resolve/main/tokenizer.json",
    },
    "dory2": {
        "repo": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4",
        "url": "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/resolve/main/tokenizer.json",
    },
    "deepseek": {
        "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/tokenizer.json",
    },
    "qwen4": {
        "repo": "Qwen/Qwen4-35B-A3B",
        "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json",
    },
    "glm": {
        "repo": "zai-org/GLM-5.4",
        "url": "https://huggingface.co/zai-org/GLM-5.4/resolve/main/tokenizer.json",
    },
    "gemma4": {
        "repo": "google/gemma-4-E2B-it",
        "url": "https://huggingface.co/google/gemma-4-E2B-it/resolve/main/tokenizer.json",
    },
    "muse": {
        "repo": "meta-models/Muse-Glimmer-1.5-30B",
        "url": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/main/tokenizer.json",
    },
    "lfm3": {
        "repo": "LiquidAI/LFM3-1.7B",
        "url": "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/tokenizer.json",
    },
}

CHECKS = (
    "encode",
    "encode_no_special",
    "decode",
    "decode_keep_special",
    "encode_pair",
    "encode_pair_no_special",
    "encode_trunc_pad",
    "encode_trunc_pad_left",
    "encode_pair_trunc_pad",
)

TRUNC_PAD = ["--max-length", "16", "--pad-to", "24"]
TRUNC_PAD_LEFT = ["--max-length", "16", "--truncation-direction", "left", "--pad-to", "24", "--pad-direction", "left"]


def find_btok(explicit):
    if explicit:
        return explicit
    env = os.environ.get("BTOK")
    if env:
        return env
    for cand in ("btok.exe", "btok"):
        p = os.path.join(ROOT, cand)
        if os.path.exists(p):
            return p
    return "btok"


def model_path(name, offline):
    env = os.environ.get("BTOK_MODEL_" + name.upper())
    if env and os.path.exists(env):
        return env
    path = os.path.join(MODELS_DIR, name + ".tokenizer.json")
    if os.path.exists(path):
        return path
    if offline:
        print(f"missing model file {path} (run without --offline to download)", file=sys.stderr)
        sys.exit(2)
    os.makedirs(MODELS_DIR, exist_ok=True)
    url = MODELS[name]["url"]
    print(f"downloading {name} tokenizer.json from {MODELS[name]['repo']} ...", file=sys.stderr)
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    return path


def run_batch(btok, tok_path, extra_args, lines):
    cmd = [btok, "batch", tok_path] + extra_args
    proc = subprocess.run(cmd, input="\n".join(lines).encode("utf-8") + b"\n", capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'replace')[:500]}")
    out = []
    for line in proc.stdout.decode("utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def run_batch_pair(btok, tok_path, extra_args, lines):
    cmd = [btok, "batch-pair", tok_path] + extra_args
    proc = subprocess.run(cmd, input="\n".join(lines).encode("utf-8") + b"\n", capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'replace')[:500]}")
    out = []
    for line in proc.stdout.decode("utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def run_batch_decode(btok, tok_path, extra_args, id_lines):
    cmd = [btok, "batch-decode", tok_path] + extra_args
    proc = subprocess.run(cmd, input="\n".join(id_lines).encode("utf-8") + b"\n", capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'replace')[:500]}")
    out = []
    for line in proc.stdout.decode("utf-8").splitlines():
        out.append(bytes.fromhex(line.strip()).decode("utf-8", "replace"))
    return out


def compare_model(btok, name, tok_path, cases, args, ref_path=None):
    from tokenizers import Tokenizer

    ref = Tokenizer.from_file(ref_path or tok_path)
    texts = [c["text"] for c in cases]
    hex_lines = [t.encode("utf-8").hex() for t in texts]
    pair_hex = PAIR_TEXT.encode("utf-8").hex()
    pair_lines = [f"{h}\t{pair_hex}" for h in hex_lines]

    got_enc = [r["ids"] for r in run_batch(btok, tok_path, [], hex_lines)]
    got_enc_ns = [r["ids"] for r in run_batch(btok, tok_path, ["--no-special-tokens"], hex_lines)]
    got_pair = [r["ids"] for r in run_batch_pair(btok, tok_path, [], pair_lines)]
    got_pair_ns = [r["ids"] for r in run_batch_pair(btok, tok_path, ["--no-special-tokens"], pair_lines)]
    got_tp = [r["ids"] for r in run_batch(btok, tok_path, TRUNC_PAD, hex_lines)]
    got_tp_left = [r["ids"] for r in run_batch(btok, tok_path, TRUNC_PAD_LEFT, hex_lines)]
    got_pair_tp = [r["ids"] for r in run_batch_pair(btok, tok_path, TRUNC_PAD, pair_lines)]

    exp_enc = []
    exp_enc_ns = []
    exp_pair = []
    exp_pair_ns = []
    for t in texts:
        exp_enc.append(ref.encode(t).ids)
        exp_enc_ns.append(ref.encode(t, add_special_tokens=False).ids)
        exp_pair.append(ref.encode(t, PAIR_TEXT).ids)
        exp_pair_ns.append(ref.encode(t, PAIR_TEXT, add_special_tokens=False).ids)

    id_lines = [" ".join(str(i) for i in ids) for ids in exp_enc]
    got_dec = run_batch_decode(btok, tok_path, [], id_lines)
    got_dec_keep = run_batch_decode(btok, tok_path, ["--keep-special-tokens"], id_lines)
    exp_dec = [ref.decode(ids, skip_special_tokens=True) for ids in exp_enc]
    exp_dec_keep = [ref.decode(ids, skip_special_tokens=False) for ids in exp_enc]

    ref_tp = Tokenizer.from_file(ref_path or tok_path)
    ref_tp.enable_truncation(max_length=16)
    ref_tp.enable_padding(length=24)
    exp_tp = [ref_tp.encode(t).ids for t in texts]
    exp_pair_tp = [ref_tp.encode(t, PAIR_TEXT).ids for t in texts]

    ref_tpl = Tokenizer.from_file(ref_path or tok_path)
    ref_tpl.enable_truncation(max_length=16, direction="left")
    ref_tpl.enable_padding(length=24, direction="left")
    exp_tp_left = [ref_tpl.encode(t).ids for t in texts]

    got = {
        "encode": got_enc,
        "encode_no_special": got_enc_ns,
        "decode": got_dec,
        "decode_keep_special": got_dec_keep,
        "encode_pair": got_pair,
        "encode_pair_no_special": got_pair_ns,
        "encode_trunc_pad": got_tp,
        "encode_trunc_pad_left": got_tp_left,
        "encode_pair_trunc_pad": got_pair_tp,
    }
    exp = {
        "encode": exp_enc,
        "encode_no_special": exp_enc_ns,
        "decode": exp_dec,
        "decode_keep_special": exp_dec_keep,
        "encode_pair": exp_pair,
        "encode_pair_no_special": exp_pair_ns,
        "encode_trunc_pad": exp_tp,
        "encode_trunc_pad_left": exp_tp_left,
        "encode_pair_trunc_pad": exp_pair_tp,
    }

    per_check = {k: 0 for k in CHECKS}
    per_tag = {}
    mismatches = []
    all_ok = 0
    for i, c in enumerate(cases):
        case_ok = True
        for k in CHECKS:
            if got[k][i] == exp[k][i]:
                per_check[k] += 1
            else:
                case_ok = False
                if len(mismatches) < args.max_report:
                    mismatches.append({
                        "index": i, "check": k, "text": c["text"], "tags": c["tags"],
                        "expected": exp[k][i], "got": got[k][i],
                    })
        if case_ok:
            all_ok += 1
        for tag in c["tags"]:
            t = per_tag.setdefault(tag, {"total": 0, "ok": 0})
            t["total"] += 1
            if case_ok:
                t["ok"] += 1

    total = len(cases)
    return {
        "model": name,
        "tokenizer": tok_path,
        "total": total,
        "cases_ok": all_ok,
        "checks": {k: {"passed": per_check[k], "total": total} for k in CHECKS},
        "tags": per_tag,
        "mismatches": mismatches,
    }


def print_result(res, verbose, max_report):
    total = res["total"]
    ok = res["cases_ok"]
    print(f"\n{res['model']}: {ok}/{total} cases match all {len(CHECKS)} checks ({100.0 * ok / total:.2f}%)")
    for k, v in res["checks"].items():
        print(f"  {k:<24} {v['passed']}/{v['total']} ({100.0 * v['passed'] / v['total']:.2f}%)")
    bad_tags = [(tag, v) for tag, v in sorted(res["tags"].items()) if v["ok"] != v["total"]]
    if bad_tags:
        print("  failing tags: " + ", ".join(f"{tag} {v['ok']}/{v['total']}" for tag, v in bad_tags))
    if verbose:
        for tag, v in sorted(res["tags"].items()):
            print(f"    tag {tag:<12} {v['ok']}/{v['total']}")
    for m in res["mismatches"][:max_report]:
        print(f"  MISMATCH #{m['index']} [{m['check']}] {m['text']!r}")
        print(f"    expected: {m['expected']!r}")
        print(f"    got     : {m['got']!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--btok", default=None)
    ap.add_argument("--models", default="gpt2,bert")
    ap.add_argument("--corpus", default=os.path.join(HERE, "corpus.json"))
    ap.add_argument("--filter", default=None, help="only run cases carrying this tag")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--max-report", type=int, default=10)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--tokenizer", default=None, help="compare an arbitrary tokenizer.json file (with --name)")
    ap.add_argument("--name", default=None, help="display name for --tokenizer")
    ap.add_argument("--gguf", default=None, help="compare a GGUF file's tokenizer against --gguf-model's tokenizer.json")
    ap.add_argument("--gguf-model", default="dory2")
    ap.add_argument("--fuzz", type=int, default=0, help="also run N seeded random-codepoint strings")
    ap.add_argument("--fuzz-seed", type=int, default=20261224)
    args = ap.parse_args()

    btok = find_btok(args.btok)
    with open(args.corpus, encoding="utf-8") as f:
        corpus = json.load(f)
    cases = corpus["cases"]
    if args.fuzz > 0:
        import random
        rng = random.Random(args.fuzz_seed)
        for i in range(args.fuzz):
            if i % 3 != 2:
                cp = rng.randint(0x20, 0x10FFFF)
                if 0xD800 <= cp <= 0xDFFF:
                    cp = 0x41
                s = chr(cp)
            else:
                s = "a"
                for _ in range(rng.randint(1, 6)):
                    cp = rng.randint(0x20, 0x10FFFF)
                    if 0xD800 <= cp <= 0xDFFF:
                        cp = 0x41
                    s += chr(cp)
                s += "b"
            cases.append({"text": s, "tags": ["fuzz"]})
    if args.filter:
        cases = [c for c in cases if args.filter in c["tags"]]
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2

    results = []
    if args.tokenizer:
        res = compare_model(btok, args.name or os.path.basename(args.tokenizer), args.tokenizer, cases, args)
        results.append(res)
        print_result(res, args.verbose, args.max_report)
    elif args.gguf:
        ref_path = model_path(args.gguf_model, args.offline)
        res = compare_model(btok, f"gguf:{os.path.basename(args.gguf)}", args.gguf, cases, args, ref_path=ref_path)
        results.append(res)
        print_result(res, args.verbose, args.max_report)
    else:
        names = [m.strip() for m in args.models.split(",") if m.strip()]
        for name in names:
            if name not in MODELS:
                print(f"unknown model {name!r} (known: {', '.join(MODELS)})", file=sys.stderr)
                return 2
            path = model_path(name, args.offline)
            res = compare_model(btok, name, path, cases, args)
            results.append(res)
            print_result(res, args.verbose, args.max_report)

    total = sum(r["total"] for r in results)
    ok = sum(r["cases_ok"] for r in results)
    print(f"\ncompat: {ok}/{total} cases passed ({100.0 * ok / total:.1f}%)")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"passed": ok, "total": total, "results": results}, f, indent=1)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
