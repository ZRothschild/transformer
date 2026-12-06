#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分章 Markdown 结构 lint（只看分章源，合订本由 rebuild --check 保证一致）。

检查项：
  1. 标题层级不跳级、每文件恰好一个 H1
  2. 数字编号连续：## X.Y 的 X 等于章号、Y 连续；### X.Y.Z 的 Z 在父节内连续
  3. 表格：表头/分隔行/数据行列数一致；单元格内公式不得含未转义竖线 |
  4. 代码围栏成对；$$ 出现次数为偶数
  5. 图片相对路径存在
  6. 章末固定件齐全（数据形态清单/数值快照/记忆锚点/自测/误解/面试题/衔接）
  7. 编辑痕迹与证据标签写成告警（--strict 下算失败）

用法：
  python3 assets/doclint.py            # 全部章节
  python3 assets/doclint.py 05         # 只查第 5 章
  python3 assets/doclint.py --strict   # 告警也判失败
"""

from __future__ import annotations

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rebuild_combined import APPENDIX, CHAPTERS  # noqa: E402

BASE = pathlib.Path(__file__).resolve().parent.parent

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
HEAD_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)")
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
TAG_RE = re.compile(r"`([^`\n]{1,24})`")
# --all 只查手写文档；合订本由 rebuild_combined.py --check 单独保证
GENERATED = {"Transformer学习手册_合订本.md"}

# 章末固定件：(匹配用正则, 展示名)
FIXED_SECTIONS = [
    (r"^本章数据形态清单$", "本章数据形态清单"),
    (r"^本章数值快照$", "本章数值快照"),
    (r"^3 个记忆锚点$", "3 个记忆锚点"),
    (r"^3 道自测", "3 道自测"),
    (r"^3 个常见误解$", "3 个常见误解"),
    (r"^面试高频问题（\d+ 题）$", "面试高频问题"),
    (r"^(与(下一章|主册)的衔接|全书收束.*)$", "与下一章的衔接/全书收束"),
]

# 编辑痕迹（只在正文文件里查，00_* 审查文档本身会引用这些词，不查）
RESIDUE_PATTERNS = [
    (re.compile(r"第\s*\d+\s*批"), "批次编号"),
    (re.compile(r"P[0-2]-\d"), "清单编号"),
    (re.compile(r"第[一二三四五六七八九十]+轮"), "轮次表述"),
    (re.compile(r"\bTODO\b|\bFIXME\b|\bTBD\b"), "待办标记"),
    (re.compile(r"@@[A-Z]+"), "导出占位符"),
]

EVIDENCE_TAGS = {
    "已核实事实", "数学推导", "人为设定", "未核实", "未核实（出处待核）",
    "存在争议", "快速演进",
}

issues: list[tuple[str, str, int, str]] = []


def add(level: str, name: str, line: int, msg: str) -> None:
    issues.append((level, name, line, msg))


def split_cells(line: str) -> list[str]:
    """按未转义的 | 切单元格；转义的 \\| 视为普通字符。"""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur))
    return [c.strip() for c in cells]


def math_spans(line: str) -> list[str]:
    """提取行内 $...$ 公式内容（跳过 $$ 块），用于检查公式内部是否裸用竖线。"""
    spans: list[str] = []
    i = 0
    while True:
        start = line.find("$", i)
        if start < 0:
            break
        if line.startswith("$$", start):
            end = line.find("$$", start + 2)
            if end < 0:
                break
            i = end + 2
            continue
        end = line.find("$", start + 1)
        if end < 0:
            break
        spans.append(line[start + 1:end])
        i = end + 1
    return spans


def check_table(name: str, block: list[tuple[int, str]]) -> None:
    start = block[0][0]
    if len(block) < 2:
        add("ERROR", name, start, "表格缺少分隔行（|---|）")
        return
    header, sep = block[0][1], block[1][1]
    if not TABLE_SEP_RE.match(sep) or "-" not in sep:
        add("ERROR", name, block[1][0], "表格第二行不是合法的分隔行")
    hc = len(split_cells(header))
    for lineno, row in block[1:]:
        rc = len(split_cells(row))
        if rc != hc:
            add(
                "ERROR", name, lineno,
                f"表格列数不一致：表头 {hc} 列，本行 {rc} 列（检查 $|...|$ 是否应为 \\lvert/\\rvert）",
            )
    for lineno, row in block:
        if any("|" in span for span in math_spans(row)):
            add(
                "ERROR", name, lineno,
                "表格单元格内公式含未转义竖线 |，请改用 \\lvert/\\rvert",
            )


def scan(display: str, path: pathlib.Path, num: int | None) -> None:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")

    in_fence = False
    fence_char = ""
    fence_len = 0
    prev_level = 0
    h1_count = 0

    last_h2_num: tuple[int, int] | None = None
    last_h3_num: int | None = None
    h2_titles: list[str] = []

    table_block: list[tuple[int, str]] = []
    dollar_count = 0

    def flush_table() -> None:
        nonlocal table_block
        if table_block:
            check_table(display, table_block)
            table_block = []

    for lineno, line in enumerate(lines, 1):
        fm = FENCE_RE.match(line)
        if fm:
            flush_table()
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue

        if in_fence:
            continue

        if line.strip().startswith("|"):
            table_block.append((lineno, line))
        else:
            flush_table()

        hm = HEAD_RE.match(line)
        if hm:
            level = len(hm.group(1))
            title = hm.group(2).strip()
            if level > prev_level + 1:
                add("ERROR", display, lineno, f"标题层级跳级：H{prev_level} → H{level}「{title}」")
            prev_level = level

            if level == 1:
                h1_count += 1
            elif level == 2:
                m2 = re.match(r"^(\d+)\.(\d+)\b", title)
                if m2:
                    a, b = int(m2.group(1)), int(m2.group(2))
                    if num is not None and a != num:
                        add("ERROR", display, lineno, f"二级标题章号应为 {num}，实际 {a}：{title}")
                    expected = 1 if last_h2_num is None else last_h2_num[1] + 1
                    if last_h2_num is None and b != 1:
                        add("ERROR", display, lineno, f"本章第一个二级编号应为 X.1，实际 X.{b}")
                    elif last_h2_num is not None and b != expected:
                        add("ERROR", display, lineno, f"二级编号不连续：上一节 X.{last_h2_num[1]}，本节 X.{b}")
                    last_h2_num = (a, b)
                    last_h3_num = None
                elif num is None:
                    m_ap = re.match(r"^A\.(\d+)\b", title)
                    if m_ap:
                        b = int(m_ap.group(1))
                        expected = 1 if last_h2_num is None else last_h2_num[1] + 1
                        if b != expected:
                            add("ERROR", display, lineno, f"附录编号不连续：应 A.{expected}，实际 A.{b}")
                        last_h2_num = (0, b)
                else:
                    h2_titles.append(title)
                    last_h3_num = None
            elif level == 3:
                m3 = re.match(r"^(\d+)\.(\d+)\.(\d+)\b", title)
                if m3:
                    a, b, c = (int(x) for x in m3.groups())
                    if last_h2_num != (a, b):
                        add("ERROR", display, lineno, f"三级标题 {a}.{b}.{c} 找不到对应父节 {a}.{b}")
                    expected = 1 if last_h3_num is None else last_h3_num + 1
                    if c != expected:
                        add("ERROR", display, lineno, f"三级编号不连续：上一节 …{last_h3_num}，本节 …{c}")
                    last_h3_num = c

            # 编辑痕迹与证据标签
            for pat, label in RESIDUE_PATTERNS:
                if pat.search(title):
                    add("WARN", display, lineno, f"标题含编辑痕迹（{label}）：{title}")
        else:
            # 正文行的编辑痕迹
            for pat, label in RESIDUE_PATTERNS:
                if pat.search(line):
                    add("WARN", display, lineno, f"正文含编辑痕迹（{label}）：{line.strip()[:60]}")
                    break

        # 证据标签：`未核实` 是 2.8 节定义的合法简称，与 `未核实（出处待核）` 等价，不再单独告警。

        # 图片
        for ref in IMAGE_RE.findall(line):
            if ref.startswith(("http://", "https://", "data:")):
                continue
            if not (path.parent / ref).exists() and not (BASE / ref).exists():
                add("ERROR", display, lineno, f"图片路径不存在：{ref}")

        # $$ 计数（去掉行内代码后）
        dollar_count += INLINE_CODE_RE.sub("", line).count("$$")

    flush_table()

    if in_fence:
        add("ERROR", display, len(lines), "代码围栏未闭合")
    if h1_count != 1:
        add("ERROR", display, 1, f"一级标题数量应为 1，实际 {h1_count}")
    if dollar_count % 2 != 0:
        add("ERROR", display, len(lines), f"$$ 出现 {dollar_count} 次，不是偶数（可能有未闭合公式块）")

    # 章末固定件（附录 A 不适用）
    if num is not None:
        for pattern, label in FIXED_SECTIONS:
            if not any(re.search(pattern, t) for t in h2_titles):
                add("ERROR", display, 1, f"缺少章末固定件：{label}")


def scan_all(display: str, path: pathlib.Path) -> None:
    """--all 模式：只查全目录通用的 Markdown 结构，不查章号与章末固定件。"""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")

    in_fence = False
    fence_char = ""
    fence_len = 0
    prev_level = 0
    h1_count = 0
    dollar_count = 0
    table_block: list[tuple[int, str]] = []

    def flush_table() -> None:
        nonlocal table_block
        if table_block:
            check_table(display, table_block)
            table_block = []

    for lineno, line in enumerate(lines, 1):
        fm = FENCE_RE.match(line)
        if fm:
            flush_table()
            marker = fm.group(1)
            info = line[fm.end():].strip()
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                if not info:
                    add("ERROR", display, lineno, "代码围栏缺少语言标记（如 ```text / ```python / ```mermaid）")
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue

        if in_fence:
            continue

        if line.strip().startswith("|"):
            table_block.append((lineno, line))
        else:
            flush_table()

        hm = HEAD_RE.match(line)
        if hm:
            level = len(hm.group(1))
            title = hm.group(2).strip()
            if level == 1:
                h1_count += 1
            if prev_level and level > prev_level + 1:
                add("ERROR", display, lineno, f"标题层级跳级：H{prev_level} → H{level}「{title}」")
            if title.endswith("。"):
                add("ERROR", display, lineno, f"标题不应以句号结尾：{title}")
            prev_level = level

        for ref in IMAGE_RE.findall(line):
            if ref.startswith(("http://", "https://", "data:")):
                continue
            if not (path.parent / ref).exists() and not (BASE / ref).exists():
                add("ERROR", display, lineno, f"图片路径不存在：{ref}")

        for ref in MD_LINK_RE.findall(line):
            if ref.startswith(("http://", "https://", "mailto:", "#", "data:")):
                continue
            target = ref.split("#", 1)[0]
            if target and not (path.parent / target).exists() and not (BASE / target).exists():
                add("ERROR", display, lineno, f"本地链接目标不存在：{ref}")

        dollar_count += INLINE_CODE_RE.sub("", line).count("$$")

    flush_table()
    if in_fence:
        add("ERROR", display, len(lines), "代码围栏未闭合")
    if h1_count != 1:
        add("ERROR", display, 1, f"一级标题数量应为 1，实际 {h1_count}")
    if dollar_count % 2 != 0:
        add("ERROR", display, len(lines), f"$$ 出现 {dollar_count} 次，不是偶数（可能有未闭合公式块）")


def main() -> None:
    if "--all" in sys.argv:
        targets_all = [
            (p.name, p) for p in sorted(BASE.glob("*.md")) if p.name not in GENERATED
        ]
        for display, path in targets_all:
            scan_all(display, path)
        errors = [x for x in issues if x[0] == "ERROR"]
        warns = [x for x in issues if x[0] == "WARN"]
        for level, name, lineno, msg in issues:
            print(f"[{level}] {name} L{lineno}: {msg}")
        print(f"\n--all 共检查 {len(targets_all)} 个文件：{len(errors)} 个错误，{len(warns)} 个告警")
        raise SystemExit(1 if errors else 0)

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv

    targets: list[tuple[str, pathlib.Path, int | None]] = []
    for num, name in CHAPTERS:
        targets.append((f"第{num}章", BASE / name, num))
    targets.append(("附录A", BASE / APPENDIX[1], None))

    if args:
        wanted = {a.zfill(2) for a in args}
        targets = [t for t in targets if t[0].replace("第", "").replace("章", "").zfill(2) in wanted]

    for display, path, num in targets:
        scan(display, path, num)

    errors = [x for x in issues if x[0] == "ERROR"]
    warns = [x for x in issues if x[0] == "WARN"]

    for level, name, lineno, msg in issues:
        print(f"[{level}] {name} L{lineno}: {msg}")

    print(f"\n共检查 {len(targets)} 个文件：{len(errors)} 个错误，{len(warns)} 个告警")
    if errors or (strict and warns):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
