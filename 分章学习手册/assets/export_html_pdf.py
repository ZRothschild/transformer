#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把合订本 Markdown 导出为单页 HTML（KaTeX + Mermaid，CDN 版）。

设计要点：
  1. 先保护 LaTeX（$$...$$ 与 $...$），避免 markdown 把 _ ^ * 吃掉，转换后原样还原。
  2. ```mermaid 代码块保留为 <pre><code class="language-mermaid">，由页面脚本替换为 <div class="mermaid">。
  3. 手写 <a id="chNN"></a> 原样保留（python-markdown 允许 raw HTML），目录链接可直接跳。
  4. 输出后自检：统计 $$ 块数、$ 行内数、mermaid 块数，与源文件比对。

用法：
  python3 assets/export_html_pdf.py            # 生成 HTML
  python3 assets/export_html_pdf.py --check    # 只做统计自检
"""

from __future__ import annotations

import html
import pathlib
import re
import sys

import markdown

BASE = pathlib.Path(__file__).resolve().parent.parent
SRC = BASE / "Transformer学习手册_合订本.md"
OUT = BASE / "Transformer学习手册_合订本.html"

MATH_BLOCK = re.compile(r"\$\$(.+?)\$\$", re.S)
MATH_INLINE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.S)

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Transformer 学习手册（合订本）v1.3</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css">
<style>
:root {{ --ink:#1a1a1a; --muted:#5f5e5a; --line:#d9d7d0; --bg:#ffffff; --soft:#f7f6f2; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font-family:-apple-system,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
  font-size:15px; line-height:1.85; }}
.content {{ max-width:860px; margin:0 auto; padding:56px 40px 120px; }}
h1 {{ font-size:26px; font-weight:600; margin:48px 0 18px; padding-bottom:10px; border-bottom:2px solid var(--ink); }}
h1:first-child {{ margin-top:0; }}
h2 {{ font-size:21px; font-weight:600; margin:38px 0 14px; padding-left:10px; border-left:4px solid #3b6d11; }}
h3 {{ font-size:17px; font-weight:600; margin:28px 0 10px; color:#2c2c2a; }}
h4 {{ font-size:15px; font-weight:600; margin:20px 0 8px; }}
p {{ margin:12px 0; }}
strong {{ font-weight:600; }}
blockquote {{ margin:16px 0; padding:10px 18px; background:var(--soft); border-left:3px solid #b4b2a9; color:#3c3c3a; }}
blockquote p {{ margin:6px 0; }}
table {{ border-collapse:collapse; width:100%; margin:18px 0; font-size:13.5px; }}
th,td {{ border:1px solid var(--line); padding:7px 10px; text-align:left; vertical-align:top; }}
th {{ background:var(--soft); font-weight:600; }}
tr:nth-child(even) td {{ background:#fbfaf7; }}
code {{ font-family:"SF Mono",Menlo,Consolas,monospace; font-size:13px; background:#f2f1ec; padding:1px 5px; border-radius:4px; }}
pre {{ background:#f7f6f2; border:1px solid var(--line); border-radius:8px; padding:14px; overflow-x:auto; font-size:13px; line-height:1.6; }}
pre code {{ background:none; padding:0; }}
hr {{ border:none; border-top:1px solid var(--line); margin:32px 0; }}
a {{ color:#185fa5; text-decoration:none; }}
a:hover {{ text-decoration:underline; }}
ul,ol {{ padding-left:26px; }}
li {{ margin:6px 0; }}
.mermaid {{ text-align:center; margin:22px 0; overflow-x:auto; }}
.katex-display {{ margin:16px 0; overflow-x:auto; overflow-y:hidden; }}
@media print {{
  body {{ font-size:10.5pt; line-height:1.7; }}
  .content {{ max-width:none; padding:0; }}
  h1 {{ page-break-before:always; }}
  h1:first-child {{ page-break-before:avoid; }}
  h2,h3,h4 {{ page-break-after:avoid; }}
  table,pre,blockquote,.mermaid {{ page-break-inside:avoid; }}
  a {{ color:inherit; }}
}}
</style>
</head>
<body>
<div class="content">
{body}
</div>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/contrib/auto-render.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>
window.__READY__ = false;
(async function () {{
  document.querySelectorAll('pre code.language-mermaid').forEach(function (el) {{
    var d = document.createElement('div');
    d.className = 'mermaid';
    d.textContent = el.textContent;
    el.parentNode.replaceWith(d);
  }});
  mermaid.initialize({{ startOnLoad: false, theme: 'neutral', securityLevel: 'loose' }});
  try {{
    await mermaid.run();
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '$', right: '$', display: false}}
      ],
      throwOnError: false
    }});
  }} catch (e) {{
    console.error('render error', e);
  }}
  window.__READY__ = true;
  document.title = 'READY · ' + document.title;
}})();
</script>
</body>
</html>
"""


def protect_math(text: str) -> tuple[str, list[str]]:
    store: list[str] = []

    def keep(m: re.Match) -> str:
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"

    text = MATH_BLOCK.sub(keep, text)
    text = MATH_INLINE.sub(keep, text)
    return text, store


def restore_math(text: str, store: list[str]) -> str:
    for i, raw in enumerate(store):
        text = text.replace(f"@@MATH{i}@@", raw)
    return text


def main() -> None:
    raw = SRC.read_text(encoding="utf-8")

    n_block = len(MATH_BLOCK.findall(raw))
    n_inline = len(MATH_INLINE.findall(raw))
    n_mermaid = len(re.findall(r"```mermaid", raw))
    print(f"[统计] $$ 块 {n_block} / $ 行内 {n_inline} / mermaid {n_mermaid}")

    if "--check" in sys.argv:
        return

    protected, store = protect_math(raw)

    body = markdown.markdown(
        protected,
        extensions=["tables", "fenced_code", "sane_lists", "md_in_html"],
        output_format="html5",
    )
    body = restore_math(body, store)

    if "@@MATH" in body:
        raise SystemExit("[错误] 仍有未还原的公式占位符")

    page = TEMPLATE.format(body=body)
    OUT.write_text(page, encoding="utf-8")

    got_block = page.count("$$") // 2
    print(f"[写入] {OUT.name}：{len(page)} 字符 / $$ 约 {got_block} 块")
    print(f"[自检] mermaid 代码块保留 {page.count('language-mermaid')} 处（应等于 {n_mermaid}）")


if __name__ == "__main__":
    main()
