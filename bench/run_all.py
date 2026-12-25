#!/usr/bin/env python3
"""Run the btok and HuggingFace tokenizers benchmarks and report medians.

Usage:
  python bench/run_all.py [--runs 5] [--iters 20] [--models gpt2,bert]
                          [--gguf PATH] [--llama-tokenize PATH]
                          [--json-out bench/results.json] [--skip-hf] [--offline]

Prerequisites (run from the repo root):
  blood build btok.bench.main --release --lto full -o bench/btok_bench.exe
  python bench/make_data.py            # writes bench/data/bench.txt
  pip install tokenizers==0.23.3       # HF reference

Model tokenizer.json files are downloaded into compat/models/ on first use
(gitignored). `--gguf` additionally benchmarks btok loading a GGUF file, and
`--llama-tokenize` compares its token ids and wall time against btok.
"""
import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS_DIR = os.path.join(ROOT, "compat", "models")
TEXT_PATH = os.path.join(HERE, "data", "bench.txt")

MODELS = {
    "gpt2": "https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json",
    "bert": "https://huggingface.co/google-bert/bert-base-uncased/resolve/main/tokenizer.json",
    "dory2": "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/resolve/main/tokenizer.json",
    "deepseek": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/tokenizer.json",
    "qwen4": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json",
    "glm": "https://huggingface.co/zai-org/GLM-5.4/resolve/main/tokenizer.json",
    "gemma4": "https://huggingface.co/google/gemma-4-E2B-it/resolve/main/tokenizer.json",
    "muse": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/main/tokenizer.json",
    "lfm3": "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/tokenizer.json",
}

NUMERIC = ("load_ns", "encode_ns", "decode_ns", "encode_mb_s", "decode_mb_s", "encode_tokens_s", "decode_tokens_s", "bytes", "tokens")
LINE_RE = re.compile(r"^(\S+) (\S+) (.*)$")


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
    print(f"downloading {name} tokenizer.json ...", file=sys.stderr)
    tmp = path + ".part"
    with urllib.request.urlopen(MODELS[name], timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    return path


def parse_line(line):
    m = LINE_RE.match(line.strip())
    if not m:
        return None
    engine, model, rest = m.groups()
    fields = {}
    for part in rest.split():
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                fields[k] = float(v)
            except ValueError:
                fields[k] = v
    return engine, model, fields


def run_engine(cmd, runs):
    samples = []
    for _ in range(runs):
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-800:]}", file=sys.stderr)
            sys.exit(1)
        parsed = None
        for line in proc.stdout.splitlines():
            parsed = parse_line(line)
            if parsed:
                break
        if not parsed:
            print(f"no benchmark line from {' '.join(cmd)}: {proc.stdout[:300]}", file=sys.stderr)
            sys.exit(1)
        samples.append(parsed[2])
    engine, model, _ = parsed
    row = {"engine": engine, "model": model, "runs": runs}
    for key in NUMERIC:
        vals = [s[key] for s in samples if key in s]
        if vals:
            row[key] = statistics.median(vals)
            row[key + "_min"] = min(vals)
            row[key + "_max"] = max(vals)
    return row


def time_cmd(cmd, runs):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True)
        times.append((time.perf_counter_ns() - t0) / 1e6)
        if proc.returncode != 0:
            return None
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--btok", default=None)
    ap.add_argument("--bench-bin", default=None)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--models", default="gpt2,bert")
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--gguf-label", default="dory2-gguf")
    ap.add_argument("--llama-tokenize", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    btok = find_btok(args.btok)
    bench_bin = args.bench_bin or os.path.join(HERE, "btok_bench.exe" if os.name == "nt" else "btok_bench")
    if not os.path.exists(bench_bin):
        blood = shutil.which("blood")
        if blood:
            print("building bench/btok_bench.exe ...", file=sys.stderr)
            subprocess.run([blood, "build", "btok.bench.main", "--release", "--lto", "full", "-o", bench_bin], cwd=ROOT, check=True)
        else:
            print(f"missing {bench_bin}; build it with: blood build btok.bench.main --release --lto full -o bench/btok_bench.exe", file=sys.stderr)
            sys.exit(1)
    if not os.path.exists(TEXT_PATH):
        print(f"missing {TEXT_PATH}; run: python bench/make_data.py", file=sys.stderr)
        sys.exit(1)

    rows = []
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    for name in names:
        if name not in MODELS:
            print(f"unknown model {name!r} (known: {', '.join(MODELS)})", file=sys.stderr)
            sys.exit(2)
        tok_path = model_path(name, args.offline)
        rows.append(run_engine([bench_bin, name, tok_path, TEXT_PATH, str(args.iters)], args.runs))
        if not args.skip_hf:
            rows.append(run_engine([sys.executable, os.path.join(HERE, "bench.py"), name, tok_path, TEXT_PATH, str(args.iters)], args.runs))

    gguf_row = None
    llama_row = None
    if args.gguf:
        gguf_row = run_engine([bench_bin, args.gguf_label, args.gguf, TEXT_PATH, str(args.iters)], args.runs)
        rows.append(gguf_row)
        if args.llama_tokenize:
            wall = []
            ids_match = None
            tokens = None
            for _ in range(args.runs):
                t0 = time.perf_counter_ns()
                proc = subprocess.run(
                    [args.llama_tokenize, "-m", args.gguf, "-f", TEXT_PATH, "--ids", "--no-escape"],
                    cwd=ROOT, capture_output=True, text=True,
                )
                wall.append((time.perf_counter_ns() - t0) / 1e6)
                if proc.returncode != 0:
                    print(f"llama-tokenize failed: {proc.stderr[-400:]}", file=sys.stderr)
                    sys.exit(1)
                ids = [int(x) for x in re.findall(r"\d+", proc.stdout)]
                tokens = len(ids)
                if ids_match is None:
                    with open(TEXT_PATH, "rb") as f:
                        text_bytes = f.read()
                    enc = subprocess.run([btok, "encode", args.gguf, "-"], cwd=ROOT, input=text_bytes, capture_output=True)
                    if enc.returncode != 0:
                        print(f"btok encode failed: {enc.stderr.decode('utf-8', 'replace')[-400:]}", file=sys.stderr)
                        sys.exit(1)
                    btok_ids = [int(x) for x in enc.stdout.decode().split()]
                    ids_match = btok_ids == ids
            llama_row = {
                "engine": "llama-tokenize",
                "model": args.gguf_label,
                "runs": args.runs,
                "wall_ms": statistics.median(wall),
                "wall_ms_min": min(wall),
                "wall_ms_max": max(wall),
                "tokens": tokens,
                "ids_match_btok": ids_match,
            }

    startup = {}
    gpt2_path = model_path("gpt2", args.offline) if "gpt2" in MODELS else None
    if gpt2_path:
        startup["btok_version_ms"] = time_cmd([btok, "--version"], args.runs)
        startup["btok_info_gpt2_ms"] = time_cmd([btok, "info", gpt2_path], args.runs)
        startup["python_import_tokenizers_ms"] = time_cmd([sys.executable, "-c", "import tokenizers"], args.runs)
        startup["python_load_gpt2_ms"] = time_cmd(
            [sys.executable, "-c", f"from tokenizers import Tokenizer; Tokenizer.from_file({gpt2_path!r})"], args.runs
        )

    blood_version = None
    blood = shutil.which("blood")
    if blood:
        proc = subprocess.run([blood, "--version"], capture_output=True, text=True)
        if proc.returncode == 0:
            blood_version = proc.stdout.strip()
    try:
        import tokenizers
        tok_version = tokenizers.__version__
    except Exception:  # noqa: BLE001
        tok_version = None

    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "tokenizers": tok_version,
        "blood": blood_version,
        "runs": args.runs,
        "iters": args.iters,
        "text": {"path": "bench/data/bench.txt", "bytes": os.path.getsize(TEXT_PATH)},
        "binary": {"path": os.path.basename(btok), "bytes": os.path.getsize(btok) if os.path.exists(btok) else None},
        "startup": startup,
        "results": rows,
        "gguf": gguf_row,
        "llama_tokenize": llama_row,
    }

    print(f"\nmedian of {args.runs} runs (bench/data/bench.txt, {os.path.getsize(TEXT_PATH)} bytes, iters={args.iters})")
    print(f"{'engine':<14} {'model':<12} {'encode ns':>12} {'decode ns':>12} {'enc MB/s':>9} {'dec MB/s':>9} {'enc tok/s':>12} {'dec tok/s':>12} {'load ms':>8}")
    for r in rows:
        print(
            f"{r['engine']:<14} {r['model']:<12} {r['encode_ns']:>12.0f} {r['decode_ns']:>12.0f} "
            f"{r['encode_mb_s']:>9.1f} {r['decode_mb_s']:>9.1f} {r['encode_tokens_s']:>12.0f} {r['decode_tokens_s']:>12.0f} "
            f"{r['load_ns'] / 1e6:>8.1f}"
        )
    if llama_row:
        print(f"llama-tokenize {llama_row['model']}: wall {llama_row['wall_ms']:.0f} ms (includes model load), tokens={llama_row['tokens']}, ids match btok: {llama_row['ids_match_btok']}")
    if startup:
        print("startup (median ms): " + ", ".join(f"{k}={v:.1f}" for k, v in startup.items() if v is not None))
    if results["binary"]["bytes"]:
        print(f"binary: {results['binary']['path']} {results['binary']['bytes']} bytes")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
            f.write("\n")
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
