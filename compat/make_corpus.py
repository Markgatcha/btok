#!/usr/bin/env python3
"""Regenerate compat/corpus.json: the committed compatibility corpus.

The corpus is a deterministic list of {"text", "tags"} cases covering
curated edge cases, random strings over a mixed alphabet, and random
Unicode codepoint strings. Run from the repo root:

    python compat/make_corpus.py
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))

CURATED = [
    "Hello, world!", "  hello\n\nworld", "a  b", "I'm here", "don't", "  ", "café", "naïve", "日本語", "😀", "a\tb",
    "a\r\nb", "a\rb", "a\xa0b", "a\u200bb", "e\u0301", "ﬁle", "İstanbul", "straße", "ÀÉÎÕÜ", "hello   world",
    "hello\nworld", "hello\n\nworld", "hello \nworld", "hello\t world", "foo/bar", "http://x.com/a/b", "a/b/c",
    "3.14", "1,000", "a-b", "a--b", "a' b", "a 'b", "a'b", "a''b", "a’b", "x+y=z", "foo_bar", "U.S.A.", "e-mail",
    "123abc", "a1b2", "HelloWorld", "HELLO WORLD", "a\u3000b", "a\u2028b", "a\u2029b", "a\u1680b", "a\u2000b",
    "a\u202fb", "a\u205fb", "a\u0085b", "a\x0bb", "a\x0cb", "a\x1cb", "a\x1fb", "a\x7fb", "a\ufeffb", "a\u180eb",
    "  leading", "trailing  ", "\n\n\n", "\t\t", "a\n b", "a \nb", "a\nb c", "a  \n  b", "!!!", "?!.", "a!!!b",
    "a...b", "a,,,b", "a///b", "a//b", "a/\nb", "a\r\n\r\nb", "a\r\rb", "a\n\rb", "a \r\n b", "a\u00a0\u00a0b",
    "x", "", " ", "\n", "a", "ab", "abc", "a1", "1a", "1 2", "1.2.3", "v1.2.3-beta", "CamelCaseWord", "XMLHttpRequest",
    "snake_case_name", "kebab-case-name", "don't've", "I'll", "we're", "they've", "it's", "he'd", "she'll", "I'M", "DON'T",
    "a'B", "a'1", "a''", "'s", "'S", "a's", "a'S", "a'Re", "a're", "a'VE", "a've", "a'LL", "a'll", "a'D", "a'd", "a'M", "a'm",
    "«bonjour»", "“quoted”", "café—naïve", "日本語テスト", "中文，标点。", "한국어", "Привет мир", "Γειά σου", "مرحبا بالعالم",
    "a\u0301b", "e\u0301\u0302", "a\u200db", "a\u2060b", "a\u00adb", "a\u2028b\u2029c", "a\u000bb\u000cc", "a\u0085b",
    "a\u001cb", "a\u001fb", "a\U0001F600b", "😀😀", "👨‍👩‍👧‍👦", "🇺🇸", "a\u0300\u0301b", "x\u0301", "\u0301x",
    "<|endoftext|>", "x<|endoftext|>y", "<|endoftext|>", "hello<|endoftext|>world",
    "[CLS] hi [SEP]", "[cls] hi", "[PAD][UNK][MASK]", "a[SEP]b",
    "<s>hi</s>", "hello<|im_start|>world", "hello <|im_start|> world", "<think>a</think>", "x<tool_call>y</tool_call>z",
    "<SPECIAL_995>", "a<SPECIAL_999>b", "<unk><s></s>",
    "The quick brown fox jumps over the lazy dog. " * 3,
    "def foo(x):\n    return x + 1  # comment\n",
    "SELECT * FROM users WHERE id = 42;",
    "https://example.com/path/to/page?query=1&x=2#frag",
    "email@example.com", r"C:\Users\test\file.txt", "/usr/local/bin/btok",
    "0x1F600", "1e-5", "3.141592653589793", "-42", "+7", "100%", "$19.99", "#hashtag", "@mention",
    "line1\r\nline2\rline3\nline4", "tab\there", "nbsp\u00a0here", "zwsp\u200bhere",
    "mixed 日本語 and English 123 and emoji 😀!",
    "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß", "àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿ",
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ", "αβγδεζηθικλμνξοπρστυφχψω",
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ", "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "العربية", "עברית", "हिन्दी", "ไทย", "Tiếng Việt", "Türkçe", "Polski", "Čeština",
    "a\u0308\u0304\u0301b", "\u0301\u0302\u0303", "x\u20d7", "e\u0301\u0327",
    "  \t\n  ", "\u00a0\u00a0", "\u3000\u3000", "a\u00a0\u00a0b",
    "a" * 50, "ab" * 40, "1" * 30, "!" * 30, " " * 30, "\n" * 10, "a " * 20,
    "supercalifragilisticexpialidocious", "antidisestablishmentarianism", "pneumonoultramicroscopicsilicovolcanoconiosis",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "abababababababababababababababababab",
    "The rain in Spain falls mainly on the plain.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness.",
    "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer",
    "0123456789", "9876543210", "1,234,567.89", "2026-12-24T21:34:57Z",
    "foo::bar::baz", "std::vector<int>", "a->b", "a=>b", "a!=b", "a==b", "a<=b", "a>=b", "a&&b", "a||b",
    "\n\t\r", "\\\"quoted\\\"", "`code`", "```python\nprint('hi')\n```",
    "<html><body><p>Hello</p></body></html>",
    "{\"key\": \"value\", \"n\": 123}", "[1, 2, 3]", "(a + b) * c / d",
    "e.g.", "i.e.", "etc.", "Mr. Smith", "Dr. Jones", "U.S.A.", "Ph.D.",
    "naïve café résumé coöperate", "Ångström", "Øresund", "Straße", "İzmir", "ĞÜŞİÖÇ",
    "日本語のテキストです。これはテストです。", "中文文本测试，包含标点符号。", "한국어 텍스트 테스트입니다.",
    "🎉🎊✨🚀", "👍🏽", "👩‍💻", "🏳️‍🌈", "❤️", "☺️",
    "a\u0301" * 10, "é" * 20, "日" * 20, "😀" * 10,
]

POOL = list("abcXYZ 0123.,!?/-_'\"\n\r\t") + [
    "é", "日", "😀", "\u00a0", "\u200b", "\u0301", "ß", "İ", "ﬁ", "\u3000", "\u2028", "\u000b", "\u0085", "\u001c",
    "\u200d", "\u2019", "«", "»", "—", "…", "한", "अ", "ا", "א", "ก", "€", "£", "¥", "©", "®", "™", "→", "✓", "★", "♥",
]

SPECIAL_MARKERS = ("<|", "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]", "<s>", "</s>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<SPECIAL_")


def tags_for(text, base):
    tags = [base]
    if text == "":
        tags.append("empty")
    if any(ord(c) > 127 for c in text):
        tags.append("unicode")
    if any(c in text for c in "\n\r\t") or "  " in text:
        tags.append("whitespace")
    if any(m in text for m in SPECIAL_MARKERS):
        tags.append("special")
    if any(c in text for c in ".,!?;:'\"-()[]{}<>/\\@#$%^&*+=|~`"):
        tags.append("punct")
    if any(c.isdigit() for c in text):
        tags.append("digits")
    if len(text) > 80:
        tags.append("long")
    return tags


def main():
    cases = []
    seen = set()

    def add(text, base):
        if text in seen:
            return
        seen.add(text)
        cases.append({"text": text, "tags": tags_for(text, base)})

    for s in CURATED:
        add(s, "curated")

    rng = random.Random(1234)
    for _ in range(400):
        n = rng.randint(0, 24)
        add("".join(rng.choice(POOL) for _ in range(n)), "random")

    for _ in range(150):
        n = rng.randint(1, 10)
        s = ""
        for _ in range(n):
            r = rng.random()
            if r < 0.5:
                cp = rng.randint(0x20, 0x7E)
            elif r < 0.7:
                cp = rng.randint(0xA0, 0x2FF)
            elif r < 0.85:
                cp = rng.randint(0x370, 0x5FF)
            elif r < 0.95:
                cp = rng.randint(0x3000, 0x30FF)
            else:
                cp = rng.randint(0x1F300, 0x1FAFF)
            if 0xD800 <= cp <= 0xDFFF:
                cp = 0x41
            s += chr(cp)
        add(s, "codepoints")

    out = {"version": 1, "cases": cases}
    path = os.path.join(HERE, "corpus.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print(f"wrote {path}: {len(cases)} cases")


if __name__ == "__main__":
    main()
