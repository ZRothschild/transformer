#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""幂等重建《Transformer 学习手册（合订本）》。

规则（从既有合订本反推，diff 为零是验收标准）：
  1. 封面取自 assets/cover.md。
  2. 总目录由各章一级标题 + 二级标题自动生成，anchor 规则见下。
  3. 每章：`# 第 X 章` 前插 `<a id="chXX"></a>`；
          `## X.Y ...` 前插 `<a id="chXX-sYY"></a>`（按章内出现顺序编号）；
          其余 `## ...`（章末固定件）前插 `<a id="chXX-zYY"></a>`（按出现顺序）。
  4. 章与章之间用 `---` 分隔；三级及更深标题不注入 anchor、不进总目录。
  5. 附录 A 接在第 16 章之后，anchor 前缀 `appA`（同样 s/z 规则），一并进总目录。

用法：
  python3 assets/rebuild_combined.py            # 写回合订本
  python3 assets/rebuild_combined.py --check    # 只比对，不写
  python3 assets/rebuild_combined.py --stdout   # 打印到标准输出
"""

from __future__ import annotations

import pathlib
import re
import sys

BASE = pathlib.Path(__file__).resolve().parent.parent
COVER = BASE / "assets" / "cover.md"
TARGET = BASE / "Transformer学习手册_合订本.md"

CHAPTERS = [
    (1, "01_全景_一句话走完Transformer.md"),
    (2, "02_读前必读_符号矩阵与读公式方法.md"),
    (3, "03_词表与分词.md"),
    (4, "04_训练样本.md"),
    (5, "05_嵌入与位置编码.md"),
    (6, "06_单头注意力.md"),
    (7, "07_多头注意力与省KV.md"),
    (8, "08_残差与归一化.md"),
    (9, "09_前馈网络与MoE.md"),
    (10, "10_堆叠_编码器与解码器.md"),
    (11, "11_输出层与损失.md"),
    (12, "12_训练_反向传播与并行.md"),
    (13, "13_微调与对齐.md"),
    (14, "14_推理部署与全书复盘.md"),
    (15, "15_贯通篇_一条数值链走到底.md"),
    (16, "16_数据_能力上限的另一半.md"),
]

# 附录收在书末，anchor 前缀用 appA（不进 chNN 系列，避免与章编号混）
APPENDIX = ("appA", "附录A_代码实战.md")

TOC_NOTE = (
    "> **目录说明**：本清单为纯 Markdown 阅读导航（可用阅读器的侧边大纲或搜索定位）；"
    "在 `Transformer学习手册_合订本.html` / `.pdf` 中目录条目可点击跳转。"
)

NUM_HEADING = re.compile(r"^\d+\.\d+")


def parse_chapter(
    num: int, text: str, prefix: str | None = None
) -> tuple[str, list[tuple[int, str, str]]]:
    """给章标题与二级标题注入 anchor，返回 (正文, [(层级, 标题, anchor)])。"""
    pref = prefix or f"ch{num:02d}"
    out: list[str] = []
    entries: list[tuple[int, str, str]] = []
    s_cnt = 0
    z_cnt = 0
    title_done = False

    for line in text.split("\n"):
        if not title_done and line.startswith("# "):
            anchor = pref
            out.append(f'<a id="{anchor}"></a>')
            out.append(line)
            entries.append((1, line[2:].strip(), anchor))
            title_done = True
            continue

        m = re.match(r"^## (.+)$", line)
        if m:
            title = m.group(1).strip()
            if NUM_HEADING.match(title):
                s_cnt += 1
                anchor = f"{pref}-s{s_cnt:02d}"
            else:
                z_cnt += 1
                anchor = f"{pref}-z{z_cnt:02d}"
            out.append(f'<a id="{anchor}"></a>')
            out.append(line)
            entries.append((2, title, anchor))
            continue

        out.append(line)

    if not title_done:
        raise SystemExit(f"[错误] {pref} 找不到一级标题")

    return "\n".join(out).strip("\n"), entries


def build() -> str:
    cover = COVER.read_text(encoding="utf-8").strip("\n")

    bodies: list[str] = []
    all_entries: list[tuple[int, str, str]] = []

    for num, name in CHAPTERS:
        path = BASE / name
        if not path.exists():
            raise SystemExit(f"[错误] 缺少分章文件：{name}")
        body, entries = parse_chapter(num, path.read_text(encoding="utf-8"))
        bodies.append(body)
        all_entries.extend(entries)

    pref, name = APPENDIX
    path = BASE / name
    if not path.exists():
        raise SystemExit(f"[错误] 缺少附录文件：{name}")
    body, entries = parse_chapter(0, path.read_text(encoding="utf-8"), prefix=pref)
    bodies.append(body)
    all_entries.extend(entries)

    toc_lines = []
    for level, title, anchor in all_entries:
        indent = "" if level == 1 else "  "
        toc_lines.append(f"{indent}- [{title}](#{anchor})")

    parts = [
        cover,
        "",
        "## 总目录",
        "",
        TOC_NOTE,
        "",
        "\n".join(toc_lines),
        "",
        "---",
        "",
        "\n\n---\n\n".join(bodies),
    ]

    return "\n".join(parts).rstrip("\n") + "\n"


def main() -> None:
    result = build()

    if "--stdout" in sys.argv:
        sys.stdout.write(result)
        return

    if "--check" in sys.argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current == result:
            print("[OK] 合订本与分章文件逐字一致")
            return
        print("[DIFF] 合订本与重建结果不一致")
        import difflib

        diff = list(
            difflib.unified_diff(
                current.splitlines()[:0] + current.split("\n"),
                result.split("\n"),
                fromfile="existing",
                tofile="rebuilt",
                lineterm="",
                n=1,
            )
        )
        print("\n".join(diff[:80]))
        raise SystemExit(1)

    TARGET.write_text(result, encoding="utf-8")
    print(f"[写入] {TARGET.name}：{len(result.split(chr(10)))} 行，{len(result)} 字符")


if __name__ == "__main__":
    main()
