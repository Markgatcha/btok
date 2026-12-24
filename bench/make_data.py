#!/usr/bin/env python3
"""Generate bench/data/bench.txt: a deterministic mixed-text benchmark corpus.

The corpus is ~256 KB of UTF-8 text mixing English prose, source code, JSON,
numbers, punctuation, contractions, URLs, and Unicode (accented Latin, Greek,
Cyrillic, CJK, Arabic, Hebrew, Devanagari, emoji). Run from the repo root:

    python bench/make_data.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TARGET_BYTES = 256 * 1024

PROSE = [
    "The quick brown fox jumps over the lazy dog, but the dog doesn't seem to mind.",
    "It's a truth universally acknowledged that a tokenizer's job is to split text consistently.",
    "We've seen 3.14, 1,000,000, 0x1F600, 1e-5, -42, +7, 100%, and $19.99 in the same paragraph.",
    "Don't worry: we're sure they've already handled it, and she'll say it's fine.",
    "Visit https://example.com/path/to/page?query=1&x=2#frag or email team@example.com for details.",
    "Café naïve résumé coöperate — Ångström, Øresund, Straße, İzmir, ĞÜŞİÖÇ.",
    "Γειά σου κόσμε! Привет, мир! مرحبا بالعالم! שלום עולם! नमस्ते दुनिया!",
    "日本語のテキストです。これはテストです。中文文本测试，包含标点符号。한국어 텍스트 테스트입니다.",
    "Emoji mix: 🎉🎊✨🚀 👍🏽 👩‍💻 🏳️‍🌈 ❤️ ☺️ — and flags 🇺🇸.",
    "Punctuation stress: !!! ??? ... ,,, /// -- '' \"\" (a + b) * c / d [1, 2, 3] {k: v} <tag attr=\"x\">.",
    "Whitespace: tabs\there, double  spaces, trailing   ",
    "line breaks\nand CRLF\r\nand lone CR\rhere.",
    "Special-looking text: <|endoftext|> [CLS] [SEP] <think>a</think> <tool_call>x</tool_call> <s>hi</s>.",
]

CODE = [
    "def tokenize(text: str) -> list[int]:\n    return [ord(c) for c in text if not c.isspace()]\n",
    "for (let i = 0; i < n; i++) {\n  total += items[i].price * items[i].qty;\n}\n",
    "SELECT id, name, email FROM users WHERE active = 1 ORDER BY created_at DESC LIMIT 50;",
    "{\"key\": \"value\", \"n\": 123, \"ok\": true, \"items\": [1, 2, 3], \"nested\": {\"a\": null}}",
    "std::vector<int> v = {1, 2, 3}; auto it = std::find(v.begin(), v.end(), 2);",
    "const re = /^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$/;",
    "if (a != b && c <= d || e >= f) { x = a == b ? 1 : 0; }",
    "C:\\Users\\test\\file.txt and /usr/local/bin/btok and ./relative/path",
    "2026-12-24T21:34:57Z 1,234,567.89 0123456789 9876543210",
    "snake_case_name kebab-case-name CamelCaseWord XMLHttpRequest U.S.A. e.g. i.e. etc.",
]

UNICODE_LINES = [
    "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿ",
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ αβγδεζηθικλμνξοπρστυφχψω",
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "العربية עברית हिन्दी ไทย Tiếng Việt Türkçe Polski Čeština",
    "a\u0301b e\u0301\u0302 a\u200db a\u2060b a\u00adb a\u2028b\u2029c a\u000bb\u000cc",
    "ﬁle ﬂower ﬀ ﬃ ﬄ ﬅ ﬆ İstanbul straße ǅ ǆ Ǆ",
    "日本語のテキストです。これはテストです。中文文本测试，包含标点符号。한국어 텍스트 테스트입니다.",
    "😀😀 🎉🎊✨🚀 👍🏽 👩‍💻 🏳️‍🌈 ❤️ ☺️ 🇺🇸",
]


def main():
    os.makedirs(DATA, exist_ok=True)
    parts = []
    size = 0
    i = 0
    while size < TARGET_BYTES:
        block = []
        block.append(PROSE[i % len(PROSE)])
        block.append(CODE[i % len(CODE)])
        if i % 2 == 0:
            block.append(UNICODE_LINES[i % len(UNICODE_LINES)])
        if i % 5 == 0:
            block.append("The rain in Spain falls mainly on the plain. " * 3)
        if i % 7 == 0:
            block.append("a" * 50 + " " + "ab" * 40 + " " + "1" * 30 + " " + "!" * 30)
        if i % 11 == 0:
            block.append("supercalifragilisticexpialidocious antidisestablishmentarianism")
        text = "\n".join(block) + "\n"
        parts.append(text)
        size += len(text.encode("utf-8"))
        i += 1
    out = "".join(parts)
    path = os.path.join(DATA, "bench.txt")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(out)
    print(f"wrote {path}: {len(out.encode('utf-8'))} bytes, {out.count(chr(10))} lines")


if __name__ == "__main__":
    main()
