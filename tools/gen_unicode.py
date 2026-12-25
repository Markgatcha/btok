#!/usr/bin/env python3
"""Generate unicode_data.blood from Python's unicodedata (Unicode 16.0).

The tables cover what btok's normalizers, pre-tokenizers and hand-written
Qwen2/GPT-2 scanners need:

  * general-category range tables: letters, numbers, marks, the two letter
    classes used by the Qwen2 pattern (A = Lu|Lt|Lm|Lo, B = Ll|Lm|Lo|M),
    punctuation, and the BERT whitespace/control sets
  * lowercase and accent-stripping mappings (NFD minus nonspacing marks)
  * the GPT-2 byte <-> unicode alphabet

Run from the repository root:

    python tools/gen_unicode.py > unicode_data.blood
"""
import sys
import unicodedata

MAX_CP = 0x110000
SURROGATES = range(0xD800, 0xE000)


def cps():
    for cp in range(MAX_CP):
        if cp in SURROGATES:
            continue
        yield cp


def ranges(cps_iter):
    out = []
    for cp in sorted(cps_iter):
        if out and cp == out[-1][1] + 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def fmt_u32_array(name, values, per_line=16):
    lines = []
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(str(v) for v in values[i:i + per_line]) + ",")
    return f"pub const {name}: [u32; {len(values)}] = [\n" + "\n".join(lines) + "\n]\n"


def fmt_u64_array(name, values, per_line=8):
    lines = []
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(str(v) for v in values[i:i + per_line]) + ",")
    return f"pub const {name}: [u64; {len(values)}] = [\n" + "\n".join(lines) + "\n]\n"


def fmt_u8_array(name, values, per_line=24):
    lines = []
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(str(v) for v in values[i:i + per_line]) + ",")
    return f"pub const {name}: [u8; {len(values)}] = [\n" + "\n".join(lines) + "\n]\n"


def fmt_ranges(name, rs):
    vals = []
    for lo, hi in rs:
        vals += [lo, hi]
    return fmt_u32_array(name, vals)


def cat(cp):
    return unicodedata.category(chr(cp))


# BERT's whitespace set (HF tokenizers' is_whitespace): Unicode White_Space
# minus U+000B, U+000C and U+0085.
WS = [0x09, 0x0A, 0x0D, 0x20, 0xA0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
      0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029,
      0x202F, 0x205F, 0x3000]
WS_SET = set(WS)

CHINESE = [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
           (0x20000, 0x2A6DF), (0x2A700, 0x2B81F), (0x2B920, 0x2CEAF),
           (0x2F800, 0x2FA1F)]


def main():
    letters = [cp for cp in cps() if cat(cp)[0] == "L"]
    numbers = [cp for cp in cps() if cat(cp)[0] == "N"]
    marks = [cp for cp in cps() if cat(cp)[0] == "M"]
    upper = [cp for cp in cps() if cat(cp) in ("Lu", "Lt", "Lm", "Lo")]
    lower = [cp for cp in cps() if cat(cp) in ("Ll", "Lm", "Lo", "Mn", "Mc", "Me")]
    punct = [cp for cp in cps() if cat(cp)[0] == "P"]
    # BERT's is_punctuation also treats ASCII punctuation ranges as punctuation
    # even where Unicode calls them symbols ($ + < = > ^ ` | ~).
    for lo, hi in ((33, 47), (58, 64), (91, 96), (123, 126)):
        punct.extend(range(lo, hi + 1))
    control = [cp for cp in cps()
               if (cat(cp) in ("Cc", "Cf", "Co") or cp == 0xFFFD) and cp not in WS_SET]

    # lowercase mappings (non-ASCII; ASCII is handled by the fast path)
    lower_keys, lower_vals = [], []
    for cp in cps():
        if cp < 128:
            continue
        ch = chr(cp)
        low = ch.lower()
        if low != ch:
            lower_keys.append(cp)
            lower_vals.append(low)

    # accent stripping: NFD then drop nonspacing marks (Mn). Hangul syllables
    # are decomposed algorithmically in Blood, so they are left out here.
    strip_keys, strip_vals = [], []
    for cp in cps():
        if 0xAC00 <= cp <= 0xD7A3:
            continue
        ch = chr(cp)
        stripped = "".join(c for c in unicodedata.normalize("NFD", ch)
                           if unicodedata.category(c) != "Mn")
        if stripped != ch:
            strip_keys.append(cp)
            strip_vals.append(stripped)

    # Unicode normalization tables (NFC/NFD/NFKC/NFKD). Hangul syllables are
    # decomposed/composed algorithmically in Blood, so they are left out.
    def norm_blob(form):
        keys, vals = [], []
        for cp in cps():
            if 0xAC00 <= cp <= 0xD7A3:
                continue
            ch = chr(cp)
            n = unicodedata.normalize(form, ch)
            if n != ch:
                keys.append(cp)
                vals.append(n)
        return keys, vals

    nfd_keys, nfd_vals = norm_blob("NFD")
    nfkd_keys, nfkd_vals = norm_blob("NFKD")

    compose_pairs = []
    for cp in cps():
        d = unicodedata.decomposition(chr(cp))
        if not d or d.startswith("<"):
            continue
        parts = d.split()
        if len(parts) != 2:
            continue
        a, b = int(parts[0], 16), int(parts[1], 16)
        if unicodedata.normalize("NFC", chr(a) + chr(b)) == chr(cp):
            compose_pairs.append(((a << 32) | b, cp))
    compose_pairs.sort()
    compose_keys = [p[0] for p in compose_pairs]
    compose_vals = [p[1] for p in compose_pairs]

    ccc_keys, ccc_vals = [], []
    for cp in cps():
        c = unicodedata.combining(chr(cp))
        if c:
            ccc_keys.append(cp)
            ccc_vals.append(c)

    # GPT-2 byte <-> unicode alphabet
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_cp = [0] * 256
    cp_to_byte = [0xFFFF] * 324
    for b, c in zip(bs, cs):
        byte_to_cp[b] = c
        cp_to_byte[c] = b

    out = []
    out.append("// Generated by tools/gen_unicode.py from Python's unicodedata")
    out.append(f"// (Unicode {unicodedata.unidata_version}). Do not edit by hand.")
    out.append("namespace btok")
    out.append("")
    out.append(fmt_ranges("LETTER_RANGES", ranges(letters)))
    out.append(fmt_ranges("NUMBER_RANGES", ranges(numbers)))
    out.append(fmt_ranges("MARK_RANGES", ranges(marks)))
    out.append(fmt_ranges("UPPER_RANGES", ranges(upper)))
    out.append(fmt_ranges("LOWER_RANGES", ranges(lower)))
    out.append(fmt_ranges("WS_RANGES", ranges(WS)))
    out.append(fmt_ranges("CONTROL_RANGES", ranges(control)))
    out.append(fmt_ranges("PUNCT_RANGES", ranges(punct)))
    out.append(fmt_ranges("CHINESE_RANGES", ranges([cp for lo, hi in CHINESE for cp in range(lo, hi + 1)])))

    def blob(name, keys, vals):
        data = []
        offs = [0]
        for v in vals:
            data.extend(v.encode("utf-8"))
            offs.append(len(data))
        return (fmt_u32_array(name + "_KEYS", keys) + "\n" +
                fmt_u32_array(name + "_OFF", offs) + "\n" +
                fmt_u8_array(name + "_DATA", data))

    out.append(blob("LOWER", lower_keys, lower_vals))
    out.append(blob("STRIP", strip_keys, strip_vals))
    out.append(blob("NFD", nfd_keys, nfd_vals))
    out.append(blob("NFKD", nfkd_keys, nfkd_vals))
    out.append(fmt_u64_array("COMPOSE_KEYS", compose_keys))
    out.append(fmt_u32_array("COMPOSE_VALS", compose_vals))
    out.append(fmt_u32_array("CCC_KEYS", ccc_keys))
    out.append(fmt_u32_array("CCC_VALS", ccc_vals))
    out.append(fmt_u32_array("BYTE_TO_CP", byte_to_cp, per_line=16))
    out.append(fmt_u32_array("CP_TO_BYTE", cp_to_byte, per_line=16))

    sys.stdout.write("\n".join(out))
    sys.stderr.write(
        f"letters={len(letters)} numbers={len(numbers)} marks={len(marks)} "
        f"punct={len(punct)} control={len(control)} lower={len(lower_keys)} "
        f"strip={len(strip_keys)} nfd={len(nfd_keys)} nfkd={len(nfkd_keys)} compose={len(compose_keys)} ccc={len(ccc_keys)} "
        f"bytes={sum(len(v.encode()) for v in strip_vals) + sum(len(v.encode()) for v in lower_vals) + sum(len(v.encode()) for v in nfd_vals) + sum(len(v.encode()) for v in nfkd_vals)}\n")


if __name__ == "__main__":
    main()
