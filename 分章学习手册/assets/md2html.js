// 合订本 Markdown → 自包含 HTML（复用旧模板的 KaTeX 字体/CSS/Mermaid JS）
// 用法: node assets/md2html.js <input.md> <template.html> <output.html>
// 幂等：输出只依赖输入 md 与模板；模板仅提供 head/tail 资产，不提供正文。
// 依赖（本地临时安装）: markdown-it katex markdown-it-anchor
'use strict';
const fs = require('fs');
const path = require('path');
const MarkdownIt = require('markdown-it');
const katex = require('katex');

const [,, inputMd, templateHtml, outputHtml] = process.argv;
if (!inputMd || !templateHtml || !outputHtml) {
  console.error('用法: node md2html.js <input.md> <template.html> <output.html>');
  process.exit(2);
}

const mdText = fs.readFileSync(inputMd, 'utf8');
const tpl = fs.readFileSync(templateHtml, 'utf8');

// ---------- 1. 从模板提取可复用资产 ----------
// head 起 → <body> 前（含两段 style：KaTeX 字体 + 页面样式）
const bodyPos = tpl.indexOf('<body>');
if (bodyPos < 0) throw new Error('模板无 <body>');
const head = tpl.slice(0, bodyPos); // 含 <html><head>...</head>
// 侧栏骨架：从 <body> 到 <nav id="toc"> 结束（保留菜单按钮/关闭按钮/标题）
const asideStart = bodyPos;
const navPos = tpl.indexOf('<nav id="toc">', bodyPos);
const navEnd = tpl.indexOf('</nav>', navPos) + '</nav>'.length;
const asidePrefix = tpl.slice(asideStart, navPos); // body + aside 头部
// 尾部：</main> 之后到文件末尾（回到顶部按钮 + Mermaid/交互 script + </body></html>）
const mainEnd = tpl.indexOf('</main>', navEnd);
const tail = tpl.slice(mainEnd + '</main>'.length);
if (navPos < 0 || mainEnd < 0) throw new Error('模板结构异常（nav/main 缺失）');

// ---------- 2. Markdown 渲染器（KaTeX 预渲染 + 锚点）----------
function escapeHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
// 把 <a id="xxx"></a> 转为可定位的锚点（保留，供目录跳转）
function inlineAnchors(text) {
  return text.replace(/<a id="([^"]+)"><\/a>/g, '<span class="anchor" id="$1"></span>');
}

const md = new MarkdownIt({
  html: true,          // 允许内嵌 <a id> 锚点、原始 HTML
  linkify: true,
  typographer: false,
  breaks: false,
});

// 块级公式 $$...$$ → KaTeX 预渲染（在 md.render 前先替换，避免被当段落）
function renderBlockMath(text) {
  return text.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => {
    try {
      return '<div class="math-block">' + katex.renderToString(expr.trim(), { displayMode: true, throwOnError: false }) + '</div>';
    } catch (e) {
      return '<pre class="math-error">' + escapeHtml(expr) + '</pre>';
    }
  });
}
// 行内公式 $...$（单个 $，非 $$）→ KaTeX 预渲染
function renderInlineMath(text) {
  // 避免吃掉已渲染的 $$ 区块：按行处理，$...$ 不跨行
  return text.replace(/(?<!\$)\$([^\n$]+?)\$(?!\$)/g, (_, expr) => {
    try {
      return katex.renderToString(expr, { displayMode: false, throwOnError: false });
    } catch (e) {
      return '<span class="math-error">' + escapeHtml(expr) + '</span>';
    }
  });
}

// ---------- 3. 从 md 生成目录（章 + 节，锚点沿用 <a id> 或 slug）----------
function slug(s) {
  return String(s).toLowerCase().replace(/[^\w\u4e00-\u9fa5]+/g, '-').replace(/^-|-$/g, '');
}
function buildToc(lines) {
  const items = [];
  let chCounter = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    // 章标题：# 第 N 章 ...（合订本里是一级标题）
    let m = line.match(/^# (第 \d+ 章[^\n]*)$/);
    if (m) {
      chCounter++;
      const id = 'ch' + String(chCounter).padStart(2, '0');
      items.push({ level: 1, id, text: m[1].trim() });
      continue;
    }
    // 节标题：## x.y ... 或 ## 本章...
    m = line.match(/^## (.+)$/);
    if (m && chCounter > 0) {
      // 优先用紧邻上一行的 <a id="...">
      let anchor = null;
      if (i > 0) {
        const pm = lines[i - 1].match(/^<a id="([^"]+)"><\/a>\s*$/);
        if (pm) anchor = pm[1];
      }
      const id = anchor || (`ch${String(chCounter).padStart(2, '0')}-auto${slug(m[1]).slice(0, 24)}`);
      items.push({ level: 2, id, text: m[1].trim() });
    }
  }
  let html = '<ul>';
  let inCh = false;
  for (const it of items) {
    if (it.level === 1) {
      if (inCh) html += '</ul></li>';
      html += `<li class="ch"><a href="#${it.id}">${escapeHtml(it.text)}</a><ul>`;
      inCh = true;
    } else {
      html += `<li class="sec"><a href="#${it.id}">${escapeHtml(it.text)}</a></li>`;
    }
  }
  if (inCh) html += '</ul></li>';
  html += '</ul>';
  return html;
}

// ---------- 4. 渲染正文 ----------
let bodyText = mdText;
bodyText = renderBlockMath(bodyText);
bodyText = renderInlineMath(bodyText);
bodyText = inlineAnchors(bodyText);
// 让 Mermaid 代码块带 class="mermaid"（前端脚本据此渲染）
bodyText = bodyText.replace(/<pre><code class="language-mermaid">/g, '<pre class="mermaid"><code>');
let rendered = md.render(bodyText);
// 渲染后把 mermaid 代码块转成 <div class="mermaid">纯文本</div>（与旧模板一致）
rendered = rendered.replace(
  /<pre><code class="language-mermaid">([\s\S]*?)<\/code><\/pre>/g,
  (_, code) => '<div class="mermaid">' + code.replace(/&quot;/g, '"') + '</div>'
);
const tocHtml = buildToc(mdText.split('\n'));

// ---------- 5. 组装 ----------
const out = head
  + asidePrefix + '<nav id="toc">' + tocHtml + '</nav>'
  + '\n<main class="content"><div class="page">\n' + rendered + '\n</div></main>'
  + tail;
fs.writeFileSync(outputHtml, out, 'utf8');
console.log(`HTML 生成: ${outputHtml} (${out.length} 字符, 目录 ${(tocHtml.match(/<li/g) || []).length} 项)`);
