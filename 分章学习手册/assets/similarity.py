#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""章节重复片段检测（14 字 n-gram）。

做法：去掉 Markdown/LaTeX 噪声后，按行切 14 字滑动窗口统计出现次数；
出现 >= --min 次的窗口按"次数×长度"排序输出，并给出前几处位置。
用途：重构前先看"哪些话说了很多遍"，再决定合并、加回指还是保留。

用法：
  python3 assets/similarity.py
  python3 assets/similarity.py --min 3 --len 14 --top 30
  python3 assets/similarity.py 05 06            # 只查指定章
  python3 assets/similarity.py --all            # 连 00_* 元文件一起查
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from doclint import HEAD_RE  # noqa: E402
from rebuild_combined import APPENDIX, CHAPTERS  # noqa: E402

BASE = pathlib.Path(__file__).resolve().parent.parent
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
MATH_RE = re.compile(r"\$\$?[^$]*\$\$?")
LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
PUNCT_RE = re.compile(r"[\s，。、；：！？…—·（）()\[\]【】《》〈〉“”‘’\"'`*#>|/\-+=~^_，,.;:!?\\{}&]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def normalize(line: str) -> str:
    s = re.sub(r"`[^`]*`", "", line)
    s = LINK_RE.sub(r"\1", s)
    s = MATH_RE.sub("", s)
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = re.sub(r"\d+", "0", s)
    s = PUNCT_RE.sub("", s)
    return s


def files(selector: list[str], include_meta: bool) -> list[pathlib.Path]:
    chosen = [BASE / name for _, name in CHAPTERS] + [BASE / APPENDIX[1]]
    if include_meta:
        chosen = sorted(BASE.glob("00_*.md")) + chosen
    if selector:
        wanted = {s.zfill(2) for s in selector}
        chosen = [p for p in chosen if p.name.startswith(tuple(wanted)) or p.name.startswith("附录A")]
    return chosen


def main() -> None:
    argv = sys.argv[1:]
    n = 14
    min_count = 3
    top = 30
    include_meta = "--all" in argv
    show_template = "--show-template" in argv
    selector: list[str] = []

    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--min":
            min_count = int(argv[i + 1]); i += 2; continue
        if a == "--len":
            n = int(argv[i + 1]); i += 2; continue
        if a == "--top":
            top = int(argv[i + 1]); i += 2; continue
        if not a.startswith("--"):
            selector.append(a)
        i += 1

    index: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    total_windows = 0

    for path in files(selector, include_meta):
        in_fence = False
        fence_char = ""
        fence_len = 0
        in_math = False
        heading = ""
        for lineno, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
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
            # 多行 $$ 公式块整块跳过
            if line.count("$$") % 2 == 1:
                in_math = not in_math
                continue
            if in_math:
                continue
            hm = HEAD_RE.match(line)
            if hm:
                heading = hm.group(2).strip()
                continue
            if line.strip().startswith("|"):
                continue
            # 章首"本章你将获得/配图清单"等引用块是跨章模板，跳过
            if line.strip().startswith(">"):
                continue
            norm = normalize(line)
            if len(norm) < n:
                continue
            total_windows += len(norm) - n + 1
            for start in range(len(norm) - n + 1):
                w = norm[start:start + n]
                counts[w] += 1
                if len(index[w]) < 6:
                    index[w].append((path.name, lineno, heading))

    # 只统计含中文的窗口：英文算例、脚本路径不属于"啰嗦"问题
    repeated = {w: c for w, c in counts.items() if c >= min_count and CJK_RE.search(w)}
    ranked = sorted(repeated.items(), key=lambda kv: (kv[1] * len(kv[0]), kv[0]), reverse=True)

    shown: list[str] = []
    print(f"扫描 {len(files(selector, include_meta))} 个文件，{total_windows} 个窗口，"
          f"{len(repeated)} 个窗口重复 >= {min_count} 次\n")

    count = 0
    for w, hits in ranked:
        # 与已输出窗口高度重合则跳过（同一段落的多窗口）
        if any(w in s or s in w for s in shown):
            continue
        locs = index[w]
        shown.append(w)
        count += 1
        files_involved = {loc[0].split("_")[0] for loc in locs}
        # 分布在 6 个以上文件的窗口基本是全书模板（固定件标题、套话），默认隐藏
        if len(files_involved) >= 6 and not show_template:
            continue
        scope = "跨章" if len(files_involved) > 1 else "同章"
        print(f"[{hits}x {scope}] {w[:60]}")
        for name, lineno, heading in locs[:3]:
            print(f"    {name}:{lineno}  «{heading[:30]}»")
        print()
        if count >= top:
            break

    if count == 0:
        print("未发现达到阈值的重复片段。")


if __name__ == "__main__":
    main()
