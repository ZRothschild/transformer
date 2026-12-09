#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""章节快照与回归比对（防止"改完丢失/误删"）。

快照内容：行数、字符数、全部标题、公式号（\\tag）、图号（**图 X-Y｜**）、
章末固定件正文。重构后 --check 会报告：
  - 小节标题被删除 / 改名（ERROR，除非 --allow-remove）
  - 公式号、图号消失（ERROR）
  - 章末固定件内容变化（ERROR，并给出前几行差异）
  - 行数增减（INFO）

用法：
  python3 assets/snapshot.py --update          # 写入/刷新 assets/baseline/
  python3 assets/snapshot.py --check           # 默认：与基线比对
  python3 assets/snapshot.py --check 05        # 只比第 5 章
  python3 assets/snapshot.py --check --allow-remove   # 允许删除（降为告警）
"""

from __future__ import annotations

import difflib
import hashlib
import json
import pathlib
import re
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from doclint import FIXED_SECTIONS, HEAD_RE  # noqa: E402
from rebuild_combined import APPENDIX, CHAPTERS  # noqa: E402

BASE = pathlib.Path(__file__).resolve().parent.parent
BASELINE = BASE / "assets" / "baseline"

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
FIG_RE = re.compile(r"^\*\*图\s*([0-9A-Z]+-\d+)")

errors: list[str] = []
warns: list[str] = []


def scan(path: pathlib.Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    headings: list[list[str]] = []
    formulas: list[str] = []
    figures: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    line_of_heading: list[int] = []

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

        hm = HEAD_RE.match(line)
        if hm:
            headings.append([f"h{len(hm.group(1))}", hm.group(2).strip()])
            line_of_heading.append(lineno)

        for tag in TAG_RE.findall(line):
            formulas.append(tag)
        fm2 = FIG_RE.match(line)
        if fm2:
            figures.append(fm2.group(1))

    # 章末固定件正文（从该 H2 到下一个 H2）
    fixed: list[dict] = []
    for pattern, label in FIXED_SECTIONS:
        start = next(
            (i for i in range(len(lines)) if HEAD_RE.match(lines[i]) and HEAD_RE.match(lines[i]).group(1) == "##"
             and re.search(pattern, HEAD_RE.match(lines[i]).group(2).strip())),
            None,
        )
        if start is None:
            continue
        end = next(
            (j for j in range(start + 1, len(lines))
             if HEAD_RE.match(lines[j]) and len(HEAD_RE.match(lines[j]).group(1)) <= 2),
            len(lines),
        )
        body = lines[start:end]
        fixed.append({
            "title": label,
            "sha256": hashlib.sha256("\n".join(body).encode("utf-8")).hexdigest(),
            "lines": body,
        })

    return {
        "file": path.name,
        "lines": len(lines),
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "headings": headings,
        "formulas": formulas,
        "figures": figures,
        "fixed": fixed,
    }


def targets(selector: list[str]) -> list[tuple[str, pathlib.Path]]:
    items: list[tuple[str, pathlib.Path]] = []
    for num, name in CHAPTERS:
        items.append((f"ch{num:02d}", BASE / name))
    items.append(("appA", BASE / APPENDIX[1]))
    if selector:
        wanted = {s.lower().replace("第", "").replace("章", "").zfill(2) for s in selector}
        items = [it for it in items if it[0].replace("ch", "") in wanted or
                 (it[0] == "appA" and "appa" in wanted)]
    return items


def compare(key: str, path: pathlib.Path, old: dict, allow_remove: bool) -> None:
    new = scan(path)
    name = path.name

    # 标题
    old_h = Counter(tuple(h) for h in old["headings"])
    new_h = Counter(tuple(h) for h in new["headings"])
    removed = list((old_h - new_h).elements())
    added = list((new_h - old_h).elements())
    if removed:
        level = "WARN" if allow_remove else "ERROR"
        msg = f"{name}: 标题被删除/改名 {len(removed)} 个，例如 " + "；".join(f"{h[1]}" for h in removed[:3])
        (warns if allow_remove else errors).append(msg)
    if added:
        warns.append(f"{name}: 新增标题 {len(added)} 个，例如 " + "；".join(f"{h[1]}" for h in added[:3]))

    # 公式号
    gone_f = sorted(set(old["formulas"]) - set(new["formulas"]))
    if gone_f:
        errors.append(f"{name}: 公式号消失 {len(gone_f)} 个：{', '.join(gone_f[:8])}")
    new_f = sorted(set(new["formulas"]) - set(old["formulas"]))
    if new_f:
        warns.append(f"{name}: 新增公式号 {len(new_f)} 个（需同步检查正文引用）")

    # 图号
    gone_g = sorted(set(old["figures"]) - set(new["figures"]))
    if gone_g:
        errors.append(f"{name}: 图号消失 {len(gone_g)} 个：{', '.join(gone_g)}")

    # 固定件正文
    old_fixed = {f["title"]: f for f in old["fixed"]}
    new_fixed = {f["title"]: f for f in new["fixed"]}
    for title, of in old_fixed.items():
        nf = new_fixed.get(title)
        if nf is None:
            errors.append(f"{name}: 章末固定件缺失「{title}」")
            continue
        if of["sha256"] != nf["sha256"]:
            diff = list(difflib.unified_diff(
                of["lines"], nf["lines"], fromfile=f"{title}(旧)", tofile=f"{title}(新)", lineterm="", n=0
            ))
            sample = " / ".join(x.strip() for x in diff[:6] if x.strip())
            errors.append(f"{name}: 固定件「{title}」内容变化；差异样例：{sample[:200]}")

    delta = new["lines"] - old["lines"]
    if delta:
        print(f"  [INFO] {name}: 行数 {old['lines']} → {new['lines']} ({delta:+d})")
    if new["sha256"] == old["sha256"]:
        print(f"  [SAME] {name}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    allow_remove = "--allow-remove" in sys.argv
    update = "--update" in sys.argv

    BASELINE.mkdir(parents=True, exist_ok=True)
    items = targets(args)

    if update:
        manifest = {}
        for key, path in items:
            data = scan(path)
            (BASELINE / f"{key}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            manifest[key] = {"file": data["file"], "sha256": data["sha256"], "lines": data["lines"]}
            print(f"[写入] {key}.json ← {path.name} ({data['lines']} 行)")
        (BASELINE / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"\n基线已更新：{len(items)} 个文件 → {BASELINE}")
        return

    for key, path in items:
        bpath = BASELINE / f"{key}.json"
        if not bpath.exists():
            errors.append(f"{path.name}: 缺少基线 {bpath.name}，请先运行 --update")
            continue
        old = json.loads(bpath.read_text(encoding="utf-8"))
        compare(key, path, old, allow_remove)

    for msg in warns:
        print(f"[WARN] {msg}")
    for msg in errors:
        print(f"[ERROR] {msg}")
    print(f"\n快照比对：{len(errors)} 个错误，{len(warns)} 个告警")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
