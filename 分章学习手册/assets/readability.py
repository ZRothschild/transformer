#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""章节可读性指标（只做量化排序，不替代人读）。

输出每章：行数、汉字数、H2/H3 数、平均每节汉字、长句占比、章首前导行数。
用途：决定重构顺序时先看"哪几章又长又碎、长句最多"，而不是凭感觉挑。

用法：
  python3 assets/readability.py
  python3 assets/readability.py 04 12
"""

from __future__ import annotations

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from doclint import HEAD_RE  # noqa: E402
from rebuild_combined import APPENDIX, CHAPTERS  # noqa: E402

BASE = pathlib.Path(__file__).resolve().parent.parent
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NUM_H2_RE = re.compile(r"^(\d+\.\d+|A\.\d+)\b")
SENT_SPLIT_RE = re.compile(r"[。！？；\n]")
LONG_SENTENCE = 80


def analyze(path: pathlib.Path) -> dict:
    lines = path.read_text(encoding="utf-8").split("\n")
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_math = False

    cjk = 0
    h2 = h3 = 0
    first_h2_line = len(lines)
    prose_sentences = 0
    long_sentences = 0

    for lineno, line in enumerate(lines, 1):
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence, fence_char, fence_len = True, marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue
        if line.count("$$") % 2 == 1:
            in_math = not in_math
            continue
        if in_math:
            continue

        cjk += len(CJK_RE.findall(line))

        hm = HEAD_RE.match(line)
        if hm:
            level = len(hm.group(1))
            if level == 2:
                h2 += 1
                if NUM_H2_RE.match(hm.group(2).strip()) and lineno < first_h2_line:
                    first_h2_line = lineno
            elif level == 3:
                h3 += 1
            continue
        if line.strip().startswith(("|", ">")):
            continue

        # 只统计正文段落里的句子
        plain = re.sub(r"`[^`]*`", "", line)
        plain = re.sub(r"\$[^$]*\$", "", plain)
        for sent in SENT_SPLIT_RE.split(plain):
            s = sent.strip()
            if len(s) < 10 or not CJK_RE.search(s):
                continue
            prose_sentences += 1
            if len(s) > LONG_SENTENCE:
                long_sentences += 1

    return {
        "file": path.name,
        "lines": len(lines),
        "cjk": cjk,
        "h2": h2,
        "h3": h3,
        "avg_section": round(cjk / max(h3 or h2, 1)),
        "long_ratio": long_sentences / max(prose_sentences, 1) * 100,
        "intro_lines": first_h2_line - 1,
    }


def main() -> None:
    selector = [a for a in sys.argv[1:] if not a.startswith("--")]
    targets = [(num, BASE / name) for num, name in CHAPTERS] + [(0, BASE / APPENDIX[1])]
    if selector:
        wanted = {s.zfill(2) for s in selector}
        targets = [t for t in targets if f"{t[0]:02d}" in wanted or (t[0] == 0 and "appa" in wanted)]

    rows = [analyze(path) for _, path in targets]
    rows.sort(key=lambda r: r["cjk"], reverse=True)

    print(f"{'章':<4}{'行数':>6}{'汉字':>8}{'H2':>5}{'H3':>5}{'节均汉字':>9}{'长句占比':>9}{'前导行':>7}  文件")
    for r in rows:
        label = r["file"][:2] if r["file"][0].isdigit() else "附录"
        print(
            f"{label:<4}{r['lines']:>6}{r['cjk']:>8}{r['h2']:>5}{r['h3']:>5}"
            f"{r['avg_section']:>9}{r['long_ratio']:>8.1f}%{r['intro_lines']:>7}  {r['file']}"
        )

    total_cjk = sum(r["cjk"] for r in rows)
    print(f"\n合计：{total_cjk} 汉字，{sum(r['lines'] for r in rows)} 行")
    print("说明：长句=单句超过 80 字；前导行=一级标题到首个 H2 的行数。")


if __name__ == "__main__":
    main()
