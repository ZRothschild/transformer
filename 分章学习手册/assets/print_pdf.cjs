const path = require('path');
const fs = require('fs');

const PW = '/Users/zr/.npm/_npx/9833c18b2d85bc59/node_modules/playwright';
const { chromium } = require(PW);

const EXEC = '/Users/zr/Library/Caches/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-mac-arm64/chrome-headless-shell';

const BASE = '/Users/zr/work/agentwork/transformer/分章学习手册';
const HTML = path.join(BASE, 'Transformer学习手册_合订本.html');
const PDF = path.join(BASE, 'Transformer学习手册_合订本.pdf');

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: EXEC });
  const page = await browser.newPage({ viewport: { width: 1100, height: 1400 } });

  const errors = [];
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push('console: ' + m.text());
  });

  await page.goto('file://' + HTML, { waitUntil: 'networkidle', timeout: 180000 });

  try {
    await page.waitForFunction('window.__READY__ === true', { timeout: 180000 });
  } catch (e) {
    console.log('[警告] 渲染未在超时内完成，继续尝试打印');
  }
  await page.waitForTimeout(2500);

  const stats = await page.evaluate(() => ({
    title: document.title,
    katex: document.querySelectorAll('.katex').length,
    katexError: document.querySelectorAll('.katex-error').length,
    mermaidSvg: document.querySelectorAll('.mermaid svg').length,
    mermaidRaw: document.querySelectorAll('.mermaid').length,
    leftoverFence: document.querySelectorAll('pre code.language-mermaid').length,
    h1: document.querySelectorAll('h1').length,
    tables: document.querySelectorAll('table').length,
    height: document.body.scrollHeight,
  }));

  console.log('[渲染统计]', JSON.stringify(stats, null, 2));
  if (errors.length) console.log('[错误]', errors.slice(0, 10));

  await page.pdf({
    path: PDF,
    format: 'A4',
    printBackground: true,
    margin: { top: '16mm', bottom: '16mm', left: '14mm', right: '14mm' },
    displayHeaderFooter: true,
    headerTemplate: '<div style="font-size:8px;color:#888;width:100%;text-align:center;">Transformer 学习手册 · v1.3</div>',
    footerTemplate: '<div style="font-size:8px;color:#888;width:100%;text-align:center;"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
  });

  await browser.close();

  const size = fs.statSync(PDF).size;
  console.log('[写入] ' + PDF + '  ' + (size / 1024 / 1024).toFixed(1) + ' MB');
})();
