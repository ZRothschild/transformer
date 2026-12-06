#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨章口径检查：按 assets/consistency_rules.json 的正则规则扫描正文。

规则来源是历次审查中"反复出现、可以机械识别"的表述问题（P0/P1）。
规则会随修复逐步沉淀：修完一条就把该规则保留，防止回潮。

用法：
  python3 assets/consistency.py
  python3 assets/consistency.py 05 06      # 只查指定章
  python3 assets/consistency.py --list     # 只列出规则
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rebuild_combined import APPENDIX, CHAPTERS  # noqa: E402

BASE = pathlib.Path(__file__).resolve().parent.parent
RULES_PATH = BASE / "assets" / "consistency_rules.json"
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def main() -> None:
    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))["rules"]

    if "--list" in sys.argv:
        for r in rules:
            print(f"[{r['level'].upper()}] {r['id']}: {r['message']}")
            print(f"    {r['pattern']}")
        return

    selector = [a for a in sys.argv[1:] if not a.startswith("--")]
    targets = [(f"第{num}章", BASE / name) for num, name in CHAPTERS]
    targets.append(("附录A", BASE / APPENDIX[1]))
    if selector:
        wanted = {s.zfill(2) for s in selector}
        targets = [t for t in targets if t[0].replace("第", "").replace("章", "").zfill(2) in wanted]

    hits: list[tuple[str, str, int, str, str, str]] = []
    compiled = [(r, re.compile(r["pattern"])) for r in rules]

    for display, path in targets:
        in_fence = False
        fence_char = ""
        fence_len = 0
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
            for rule, regex in compiled:
                for m in regex.finditer(line):
                    if any(x in m.group(0) for x in rule.get("exclude", [])):
                        continue
                    hits.append((rule["level"], display, lineno, rule["id"], m.group(0), rule["message"]))

    for level, display, lineno, rule_id, matched, message in hits:
        print(f"[{level.upper()}] {display} L{lineno} ({rule_id})：{message}")
        print(f"    命中：{matched}")

    errors = sum(1 for h in hits if h[0] == "error")
    warns = sum(1 for h in hits if h[0] == "warn")
    print(f"\n规则 {len(rules)} 条，命中 {errors} 个错误、{warns} 个告警")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
