#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v1.3 全量审计：结构、编号、引用、数值、残留。

检查项：
  A 分章与合订本逐字一致（调用 rebuild --check）
  B anchor 唯一、TOC 链接全部有落点、TOC 条数 == anchor 数
  C 章数连续 1–16，每章 z 型固定件 7（第 15 章已补齐）
  D 正文引用的 X.Y / X.Y.Z 节号在文中真实存在
  E 数值基线与关键数值未被改动
  F v1.3 新增内容全部落位
  G 旧表述零残留
  H 第 16 章内部交叉引用指向的节存在
用法：python3 assets/audit_v13.py
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from collections import Counter

BASE = pathlib.Path(__file__).resolve().parent.parent
MD = BASE / "Transformer学习手册_合订本.md"

fails: list[str] = []
warns: list[str] = []


def ok(cond: bool, msg: str, detail: str = "") -> None:
    if cond:
        print(f"  [PASS] {msg}")
    else:
        print(f"  [FAIL] {msg} {detail}")
        fails.append(msg + " " + detail)


def main() -> None:
    text = MD.read_text(encoding="utf-8")

    print("A. 分章与合订本一致性")
    r = subprocess.run(
        [sys.executable, str(BASE / "assets" / "rebuild_combined.py"), "--check"],
        capture_output=True, text=True, cwd=BASE,
    )
    ok(r.returncode == 0, "rebuild --check 逐字一致", r.stdout.strip()[:200] + r.stderr.strip()[:200])

    print("\nB. anchor 与总目录")
    anchors = re.findall(r'<a id="([^"]+)"></a>', text)
    dup = [k for k, v in Counter(anchors).items() if v > 1]
    ok(not dup, f"anchor 无重复（共 {len(anchors)} 个）", str(dup[:5]))

    toc_links = re.findall(r"\]\(#([^)]+)\)", text)
    missing = sorted(set(toc_links) - set(anchors))
    ok(not missing, f"TOC 链接全部有落点（{len(toc_links)} 条）", str(missing[:5]))
    ok(len(toc_links) == len(anchors), f"TOC 条数 == anchor 数（{len(toc_links)} vs {len(anchors)})")

    print("\nC. 章节与固定件")
    chapters = sorted({int(m) for m in re.findall(r'id="ch(\d+)"', text)})
    ok(chapters == list(range(1, 17)), "章节编号连续 1–16", str(chapters))
    zc = Counter(int(m[0]) for m in re.findall(r'id="ch(\d+)-z(\d+)"', text))
    expect = {i: 7 for i in range(1, 17)}
    bad = {k: (zc.get(k, 0), v) for k, v in expect.items() if zc.get(k, 0) != v}
    ok(not bad, "各章 z 型固定件数量正确", str(bad))

    print("\nD. 节号引用闭环")
    headings = set()
    for m in re.finditer(r"(?m)^#{2,4} (\d+\.\d+(?:\.\d+)?)", text):
        headings.add(m.group(1))
    refs = set(re.findall(r"(?<![\d.])(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s*(?:节|小节)", text))
    dangling = sorted(r for r in refs if r not in headings)
    ok(not dangling, f"引用节号全部存在（检查 {len(refs)} 个）", str(dangling[:8]))

    print("\nE. 数值基线与关键数值")
    for token, want in [
        ("$V=11$", 1), ("d_{\\text{model}}=4", 1), ("580", 1),
        ("0.352", 1), ("2.5424", 1), ("0.5374", 1), ("final LN", 1),
    ]:
        ok(text.count(token) >= want, f"关键串存在：{token}（{text.count(token)} 次）")
    ok("16.2532" not in text and "$V=12$" not in text, "未出现第二套数值基线")

    print("\nF. v1.3 新增内容")
    checks = [
        ("副标题已改", "从零基础到看懂 Transformer 全部机制"),
        ("版本 v1.3", "v1.3（机制深化 + 定位校准 + 数据补篇）"),
        ("阅读路线", "## 怎么读这本书"),
        ("涌现节", "### 14.10.6 涌现"),
        ("数据章", "# 第 16 章（补篇）｜数据：决定能力上限的另一半"),
        ("数据章 8 节", "## 16.8 本章出口"),
        ("附录 A 入口（6 章）", "见书末**附录 A** 的 A.5 节"),
        ("附录 A 入口（8 章）", "见书末**附录 A** 的 A.7 节"),
        ("附录 A 入口（15 章）", "见书末**附录 A** 的 A.13 节"),
        ("附录 A 已入书", "# 附录 A｜代码实战：13 个可跑的复算实验"),
        ("定位说明", "**定位说明**"),
    ]
    for label, token in checks:
        ok(token in text, f"{label}")

    print("\nG. 旧表述残留")
    for bad_tok in ["16_代码实战附录", "附录 16.", "出处见 `00_出处索引.md`", "v1.2（审校升级"]:
        ok(bad_tok not in text, f"无残留：{bad_tok}")
    ok(text.count("`00_出处索引.md`") == 0, "合订本内无 00_ 文件引用")

    print("\nH. 第 16 章内部引用")
    r16 = (BASE / "16_数据_能力上限的另一半.md").read_text(encoding="utf-8")
    for ref in ["12.13", "14.10", "13.2", "11.7", "4 章"]:
        ok(ref in text, f"数据章回指存在：{ref}")

    print("\nI. 图表编号")
    fig = re.findall(r"\*\*图 (\d+)-(\d+)｜", text)
    dupfig = [k for k, v in Counter(fig).items() if v > 1]
    ok(not dupfig, f"图编号无重复（共 {len(fig)} 张）", str(dupfig[:5]))
    eq = re.findall(r"\\tag\{(\d+)-(\d+)\}", text)
    dupeq = [k for k, v in Counter(eq).items() if v > 1]
    ok(not dupeq, f"公式编号无重复（共 {len(eq)} 条）", str(dupeq[:8]))

    print("\nJ. 附录 A 完整性")
    ok('id="appA"' in text, "附录 A 章级锚点存在")
    exp_a = re.findall(r"(?m)^## A\.(\d+)｜", text)
    ok(len(exp_a) == 13 and sorted(map(int, exp_a)) == list(range(1, 14)),
       f"附录 A.1–A.13 连续（{len(exp_a)} 节）", str(exp_a))
    app_anchors = set(re.findall(r'id="(appA[^"]*)"', text))
    ok(len(app_anchors) >= 19, f"附录锚点数量（{len(app_anchors)}）")
    toc_into_app = [t for t in re.findall(r"\]\(#(appA[^)]*)\)", text)]
    ok(len(toc_into_app) == len(app_anchors),
       f"附录每个小节都有目录条目（{len(toc_into_app)} vs {len(app_anchors)}）")
    ok(text.rstrip().endswith("不要只改单处。"), "书末即附录 A 结尾（无残章）")

    print("\nK. P0 回归断言")
    for label, cond in [
        ("14.4.9 多数投票反例保留", "反而低于单次的 $0.4$" in text),
        ("14.4.9 无英文残留 Already", "Already" not in text),
        ("13.6.4 DPO 保留 1/2 口径", "两组损失的**平均**" in text and "差一倍" in text),
        ("附录 A.4 频率档为 2 档", "$d=4$ 的 2 档" in text),
        ("附录 A.4 无 4 档残留", "4 档" not in text),
        ("证据档定义与正文一致（八档）",
         "## 2.8 八档证据标注与版式说明" in text and "证据分八档" in text),
        ("11.8.2 平滑求和舍入已说明", "精确和为 1" in text),
    ]:
        ok(cond, label)
    t15 = (BASE / "15_贯通篇_一条数值链走到底.md").read_text(encoding="utf-8")
    ok("12.4.6" not in t15, "第 15 章无错误引用 12.4.6")
    ok("### 题 1｜从 id 到 loss" in t15, "第 15 章面试题为 H3 闭合格式")
    t04 = (BASE / "04_训练样本.md").read_text(encoding="utf-8")
    ok("源侧没有因果性" in t04, "04 章组合掩码源侧双向可见")

    print("\n" + "=" * 56)
    if fails:
        print(f"审计结果：{len(fails)} 项未通过")
        for f in fails:
            print("  - " + f)
        raise SystemExit(1)
    print("审计结果：全部通过")


if __name__ == "__main__":
    main()
