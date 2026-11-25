# 排版样板：LaTeX 公式 + Mermaid 图

> **本文件只演示样式，不是正文内容。** 第 1、2 章已按这套样式重排；后续章节沿用同一套规则。
>
> 编码 UTF-8；公式用 LaTeX（`$...$` 行内、`$$...$$` 独立成行）；图一律 Mermaid，不要字符画、不要内联 SVG。

---

## 0. 一句话结论

| 阅读器 | LaTeX 公式 | Mermaid 图 | 结论 |
|---|---|---|---|
| **Typora** | 原生支持（行内需勾选） | 原生支持 | **最推荐**，写作与导出都顺 |
| **Obsidian** | 原生支持 | 原生支持 | **最推荐**，适合长期通读与检索 |
| **VS Code** | 需插件 | 需插件 | 适合改文件，不适合阅读 |
| **浏览器** | 不能直接开 `.md` | 不能直接开 `.md` | 需先转 HTML |
| GitHub | 仅 ` ```math ` 块 | 原生支持 | 可托管，不适合精读 |

---

## 1. 独立成行的公式

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V
\tag{2-1}
$$

读法三行，字号比正文略小：

- $QK^{\top}$：每个查询和每个键做点积，得到"匹配分"矩阵。
- 除以 $\sqrt{d_k}$：把分数波动压回正常范围，防止 softmax 饱和。
- 加 $M$ 再过 softmax：$M$ 是掩码，禁止看的位置填 $-\infty$，概率变成 0。

代入数字时另起一条独立公式，不挤在正文中间：

$$
\operatorname{softmax}\big([2,1,0]\big)=
\left[
\frac{e^{2}}{e^{2}+e^{1}+e^{0}},\;
\frac{e^{1}}{e^{2}+e^{1}+e^{0}},\;
\frac{e^{0}}{e^{2}+e^{1}+e^{0}}
\right]
\approx[0.6652,\;0.2447,\;0.0900]
\tag{2-2}
$$

矩阵用 `bmatrix`，行列自动对齐：

$$
E_{4:6}=
\begin{bmatrix}
0.1 & 0.0 & 0.2 & 0.3\\
0.2 & 0.1 & 0.3 & 0.0\\
0.3 & 0.2 & 0.0 & 0.1
\end{bmatrix}_{3\times 4}
\tag{2-3}
$$

---

## 2. 矩阵乘法示意图（Mermaid）

矩阵对位图用"带边框的节点 + 中间对齐标注"近似，不追求像素级网格：

```mermaid
flowchart LR
  A["A　2×3<br/>[1 2 3]<br/>[4 5 6]"] -- "×　中间 3 = 3 ✓" --> B["B　3×2<br/>[1 0]<br/>[0 1]<br/>[1 1]"] -- "=" --> C["C　2×2<br/>[4 5]<br/>[10 11]"]

  classDef a fill:#e8f1fd,stroke:#2f6fd0,color:#1f2328
  classDef b fill:#fdf0e2,stroke:#c26a1b,color:#1f2328
  classDef c fill:#e6f6ee,stroke:#1f8a5b,color:#1f2328
  class A a
  class B b
  class C c
```

**图 S-1｜矩阵乘法：左列必须等于右行**

**读图要点**：蓝块的行乘绿块的列，得到橙块的一格；边上的 `3 = 3` 就是接口对齐，对不上一个数都算不出来。

---

## 3. 流水线结构图（Mermaid）

```mermaid
flowchart TB
  S["客户纸条<br/>我爱学习AI"] --> A["① 分词 + 编号<br/>我 / 爱 / 学习 / AI"]
  A --> B["② 位置编码<br/>贴座位号"]
  B --> C["③ 编码器（读懂中文）<br/>每个词看所有词"]
  B --> D["④ 解码器（写出英文）<br/>只能看已写部分"]
  C -- "K / V 送过去" --> D
  C --> E["⑤ 输出层 + Softmax<br/>11 个候选词各一个概率"]
  D --> E
  E --> F["⑥ 损失与反向传播<br/>和标准答案比，再传回改"]

  classDef input fill:#e8f1fd,stroke:#2f6fd0,color:#1f2328
  classDef enc fill:#e8f1fd,stroke:#2f6fd0,color:#1f2328
  classDef dec fill:#fdf0e2,stroke:#c26a1b,color:#1f2328
  classDef out fill:#e6f6ee,stroke:#1f8a5b,color:#1f2328
  classDef neutral fill:#f6f8fa,stroke:#8c959f,color:#1f2328
  class S,A,B neutral
  class C enc
  class D dec
  class E,F out
```

**图 S-2｜从「我爱学习AI」到「I」：数据怎么流**

**读图要点**：左侧只做"文字 → 数字"；蓝色区只读中文、双向；橙色区只写英文、自注意力带下三角掩码；蓝色到橙色只有一条 `K/V` 通道，就是交叉注意力。

---

## 4. 固定规则

### 4.1 公式

- 行内 `$...$`，独立成行 `$$...$$`，左右各留一个空行。
- 编号用 `\tag{章-序}`，正文引用写"式 (2-1)"。
- 一条公式只表达一件事；代入数字另起一条。
- 公式下紧跟三行以内的读法，不写"显然""易得"。

### 4.2 图

- 一律 Mermaid（`flowchart` / `sequenceDiagram`），不用字符画、不用内联 SVG。
- 配色固定：输入与编码器蓝 `#e8f1fd / #2f6fd0`，解码器与中间量橙 `#fdf0e2 / #c26a1b`，结果绿 `#e6f6ee / #1f8a5b`，中性灰 `#f6f8fa / #8c959f`。
- 节点文字控制在 12 字内，必要说明放第二行（`<br/>`）；一张图只讲一件事。
- 图注固定：`**图 X-Y｜一句话结论**` + `**读图要点**：……`。
- 矩阵对位图用"节点网格 + 中间标注"近似，不追求像素级对齐。

### 4.3 表格

数值表用 Markdown 表格；只有"关系"才画图。表头加粗，数字右对齐，单位写表头。

---

## 5. 各阅读器设置

### Typora
- 打开本文件即可；`$$` 默认渲染。
- 行内 `$...$` 需在 **偏好设置 → Markdown → 勾选"内联公式"**。
- Mermaid 代码块直接显示为图；导出 PDF / HTML 都保留。

### Obsidian
- 把 `分章学习手册` 作为库打开；公式与 Mermaid 均原生支持。
- 阅读视图（`Ctrl+E`）最稳；实时预览偶有源码残留，属正常。

### VS Code
- 内置预览不渲染 LaTeX 与 Mermaid。
- 装 **Markdown Preview Mermaid Support**（图）+ **Markdown+Math**（公式），或直接用 **Markdown Preview Enhanced**。

### 浏览器
- `.md` 不能直接打开。
- 两条路：Typora「导出 → HTML」；或 `pandoc 文件.md -s --mathjax -o 文件.html` 后再用浏览器打开，Mermaid 需在 HTML 里额外引入 `mermaid.min.js`。
- 最省事：Typora 导出 HTML 时选"包含图表"。

### GitHub / 语雀 / 飞书
- GitHub 原生支持 Mermaid 与 ` ```math ` 块，但行内 `$` 不渲染。
- 语雀、飞书粘贴 Mermaid 常丢样式，适合发导出图。

---

## 6. 已定规范（无需再选）

1. 公式：LaTeX，`\tag` 编号。
2. 图：Mermaid，三色 classDef，节点简短。
3. 矩阵：节点网格近似。

后续每章按此排版，不再另议。
