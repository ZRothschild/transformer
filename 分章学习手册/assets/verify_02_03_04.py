# -*- coding: utf-8 -*-
"""第 2–4 章机器复算脚本（第 5 批工程实战）。

对应正文与手算表：
- 02_读前必读_符号矩阵与读公式方法.md：2.4 矩阵乘 2×3 × 3×2 与转置、
  2.6 softmax([2,1,0]) 与 [1000,999,998] 减最大值、2.7.1 词表、
  2.7.2 核心常量、2.7.3 嵌入矩阵 E（11×4，正文已列完整 44 格）。
- 03_词表与分词.md：3.2.4 Unigram 两种切法的概率、对数与择优、
  3.3.1–3.3.8 BPE 五轮（按正文语料与裁决规则现算）、
  3.4.1 十一行词表、3.4.3 三条 id 序列。
- 04_训练样本.md：4.5.1 源侧 4×4 全 1、4.5.2 目标侧 5×5 下三角、
  4.5.3 交叉 5×4 全 1、4.5.5 掩码 softmax 四位小数、
  4.6.3 右补键掩码与源侧组合掩码（第一批修正版：前 4 行双向全可见
  [1,1,1,1,0,0]，PAD 行只看自己，不是因果下三角）。

运行命令：
    cd 分章学习手册 && python3 assets/verify_02_03_04.py

输入约定：V / d_model / h / d_k / d_v / d_ff 与三条 id 序列全部 import 自
verify_common；其余数字逐格取自上述正文。纯 Python 标准库，无第三方依赖。
"""

from __future__ import annotations

import math
from collections import Counter

from verify_common import (
    D_FF,
    D_K,
    D_MODEL,
    D_V,
    H,
    V,
    DEC_IN_IDS,
    ID2TOKEN,
    LABEL_IDS,
    SRC_IDS,
    assert_close as _assert_close,
    assert_row_sums,
    describe_baseline,
)

# ---- 断言计数：每个 assert_close / assert_equal 调用计一次 ----
_COUNT = 0


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    global _COUNT
    _COUNT += 1
    _assert_close(actual, expected, label, path)


def assert_equal(actual, expected, label: str = "") -> None:
    """用于字符串 / 布尔量（assert_close 只接受数值）。"""
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


# ---- 02 章 2.4：矩阵乘与转置（正文原数）----
A_2X3 = [[1, 2, 3],
         [4, 5, 6]]
B_3X2 = [[1, 0],
         [0, 1],
         [1, 1]]
C_EXPECTED = [[4, 5],
              [10, 11]]
A_T_EXPECTED = [[1, 4],
                [2, 5],
                [3, 6]]

# ---- 02 章 2.7.3：嵌入矩阵 E 的 11 行，正文完整列出，可直接全表复算 ----
E_ROWS = [
    [-0.2, -0.1,  0.0,  0.1],   # 0 <PAD>
    [ 0.0,  0.2,  0.4, -0.3],   # 1 <UNK>
    [ 0.1,  0.2,  0.3,  0.4],   # 2 <BOS>
    [ 0.4,  0.3,  0.2,  0.1],   # 3 <EOS>
    [ 0.1,  0.0,  0.2,  0.3],   # 4 我
    [ 0.2,  0.1,  0.3,  0.0],   # 5 爱
    [ 0.3,  0.2,  0.0,  0.1],   # 6 学习
    [ 0.0,  0.3,  0.1,  0.2],   # 7 AI
    [ 0.1,  0.2,  0.0,  0.3],   # 8 I
    [ 0.2,  0.0,  0.3,  0.1],   # 9 love
    [ 0.3,  0.1,  0.2,  0.0],   # 10 learning
]

# ---- 02 章 2.7.1 / 03 章 3.4.1：11 行词表与三条词元序列 ----
TOKENS_11 = ["<PAD>", "<UNK>", "<BOS>", "<EOS>",
             "我", "爱", "学习", "AI", "I", "love", "learning"]
SRC_TOKENS = ["我", "爱", "学习", "AI"]
DEC_TOKENS = ["<BOS>", "I", "love", "learning", "AI"]
LABEL_TOKENS = ["I", "love", "learning", "AI", "<EOS>"]

# ---- 03 章 3.3.8 五轮汇总表（选中符号、词表条目数由语料现算后与此对账）----
BPE_EXPECTED = [
    # (选中对, 新符号, 最高频次, 并列最高对数, 不同对数, 第一行符号数, 第二行符号数, 词表条目数)
    (("A", "I"),       "AI",       2, 2, 20, 5, 17, 17),
    (("_", "l"),       "_l",       2, 1, 19, 5, 15, 18),
    (("我", "爱"),     "我爱",     1, 18, 18, 4, 15, 19),
    (("我爱", "学"),   "我爱学",   1, 17, 17, 3, 15, 20),
    (("我爱学", "习"), "我爱学习", 1, 16, 16, 2, 15, 21),
]

# ---- 04 章 4.5.1–4.5.3：三张掩码表 ----
SRC_MASK_4X4 = [[1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 1, 1, 1]]
TGT_MASK_5X5 = [[1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1]]
CROSS_MASK_5X4 = [[1, 1, 1, 1],
                  [1, 1, 1, 1],
                  [1, 1, 1, 1],
                  [1, 1, 1, 1],
                  [1, 1, 1, 1]]

# ---- 04 章 4.6.3：右补后的键掩码与源侧组合掩码（修正版）----
KEY_PADDING_MASK = [1, 1, 1, 1, 0, 0]
COMBINED_MASK_6X6 = [[1, 1, 1, 1, 0, 0],
                     [1, 1, 1, 1, 0, 0],
                     [1, 1, 1, 1, 0, 0],
                     [1, 1, 1, 1, 0, 0],
                     [0, 0, 0, 0, 1, 0],
                     [0, 0, 0, 0, 0, 1]]


def matmul(a, b):
    """标准矩阵乘，仅用于复算 02 章 2.4 的例子。"""
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)]
            for row in a]


def verify_ch02_matrix_multiply() -> None:
    """02 章 2.4：2×3 乘 3×2 得 2×2，接口对齐 + 逐格；附转置。"""
    assert_close(len(A_2X3), 2, "A 行数")
    assert_close(len(A_2X3[0]), 3, "A 列数")
    assert_close(len(B_3X2), 3, "B 行数")
    assert_close(len(B_3X2[0]), 2, "B 列数")
    assert_close(len(A_2X3[0]), len(B_3X2), "接口对齐：A 列 = B 行")

    c = matmul(A_2X3, B_3X2)
    assert_close(len(c), 2, "C 行数")
    assert_close(len(c[0]), 2, "C 列数")
    assert_close(c, C_EXPECTED, "2.4 C = A·B 逐格")

    at = [list(col) for col in zip(*A_2X3)]
    assert_close(len(at), 3, "Aᵀ 行数")
    assert_close(len(at[0]), 2, "Aᵀ 列数")
    assert_close(at, A_T_EXPECTED, "2.4 A 的转置逐格")


def verify_ch02_softmax_and_stability() -> None:
    """02 章 2.6：z=[2,1,0] 与溢出例 [1000,999,998] 减最大值。"""
    exp_raw = [round(math.exp(x), 4) for x in (2, 1, 0)]
    assert_close(exp_raw, [7.3891, 2.7183, 1.0000], "2.6 e^z 逐格")
    denom = round(sum(exp_raw), 4)
    assert_close(denom, 11.1074, "2.6 softmax 分母")
    probs = [round(x / denom, 4) for x in exp_raw]
    assert_close(probs, [0.6652, 0.2447, 0.0900], "2.6 softmax([2,1,0]) 逐格")
    assert_row_sums([probs], "2.6 softmax([2,1,0]) 行和")
    global _COUNT
    _COUNT += 1  # assert_row_sums 内部按行计一次

    shifted = [1000 - 1000, 999 - 1000, 998 - 1000]
    assert_close(shifted, [0, -1, -2], "2.6 减最大值后的 z' 逐格")
    exp_shift = [round(math.exp(x), 4) for x in shifted]
    assert_close(exp_shift, [1.0000, 0.3679, 0.1353], "2.6 e^z' 逐格")
    denom_shift = round(sum(exp_shift), 4)
    assert_close(denom_shift, 1.5032, "2.6 减最大值后分母")
    probs_shift = [round(x / denom_shift, 4) for x in exp_shift]
    assert_close(probs_shift, [0.6652, 0.2447, 0.0900], "2.6 减最大值后概率逐格")
    assert_close(probs_shift, probs, "2.6 平移不变性：两种算法同概率")


def verify_ch02_embedding_matrix() -> None:
    """02 章 2.7.1–2.7.3：11 行词表 + E 全表 44 格（正文完整列出）。"""
    assert_close(len(E_ROWS), V, "2.7.3 E 行数 = V")
    assert_close(all(len(row) == D_MODEL for row in E_ROWS), True, "2.7.3 每行 4 列")
    assert_close(V * D_MODEL, 44, "2.7.3 嵌入参数个数")
    assert_close(H * D_K, D_MODEL, "2.7.2 h × d_k = d_model")
    assert_close(D_K, D_V, "2.7.2 d_k = d_v")
    assert_close(D_FF, 4 * D_MODEL, "2.7.2 d_ff = 4 × d_model")

    assert_equal([ID2TOKEN[i] for i in range(V)], TOKENS_11, "2.7.1 词表逐行")
    assert_close(E_ROWS[6], [0.3, 0.2, 0.0, 0.1], "2.7.3 E[6] 学习")
    assert_close(E_ROWS[4], [0.1, 0.0, 0.2, 0.3], "2.7.3 E[4] 我")
    src_emb = [E_ROWS[i] for i in SRC_IDS]
    assert_close(src_emb, [[0.1, 0.0, 0.2, 0.3], [0.2, 0.1, 0.3, 0.0],
                           [0.3, 0.2, 0.0, 0.1], [0.0, 0.3, 0.1, 0.2]],
                 "2.7.3 按 SRC_IDS 查 embedding 逐格")


def verify_ch03_unigram_segmentation_scores() -> None:
    """03 章 3.2.4：两种 Unigram 切法按未舍入对数求和，第二种更优。"""
    probs_a = (0.5, 0.4, 0.6, 0.5)  # 我 / 爱 / 学习 / AI
    probs_b = (0.3, 0.6, 0.5)       # 我爱 / 学习 / AI
    logs_a = [math.log(p) for p in probs_a]
    logs_b = [math.log(p) for p in probs_b]
    score_a = math.fsum(logs_a)
    score_b = math.fsum(logs_b)

    assert_close(round(math.prod(probs_a), 4), 0.0600,
                 "3.2.4 Unigram 第一种切法序列概率")
    assert_close([round(x, 4) for x in logs_a],
                 [-0.6931, -0.9163, -0.5108, -0.6931],
                 "3.2.4 Unigram 第一种切法逐项对数")
    assert_close(round(score_a, 4), -2.8134,
                 "3.2.4 Unigram 第一种切法总分（未舍入求和）")
    assert_close(round(math.prod(probs_b), 4), 0.0900,
                 "3.2.4 Unigram 第二种切法序列概率")
    assert_close([round(x, 4) for x in logs_b],
                 [-1.2040, -0.5108, -0.6931],
                 "3.2.4 Unigram 第二种切法逐项对数")
    assert_close(round(score_b, 4), -2.4079,
                 "3.2.4 Unigram 第二种切法总分（未舍入求和）")
    assert_close(round(score_b - score_a, 4), 0.4055,
                 "3.2.4 Unigram 两种切法分差")
    assert_equal(score_b > score_a, True,
                 "3.2.4 Unigram 动态规划选择第二种切法")


def bpe_five_rounds():
    """按 03 章 3.3 的语料与裁决规则现算五轮 BPE。"""
    lines = [list("我爱学习AI"), list("I_love_learning_AI")]
    vocab = len(set(sum(lines, [])))
    records = []
    for _ in range(5):
        counts = Counter()
        first = {}
        for li, seq in enumerate(lines):
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                counts[pair] += 1
                first.setdefault(pair, (li, i))
        best = max(counts.values())
        winners = [p for p, c in counts.items() if c == best]
        chosen = min(winners, key=lambda p: first[p])  # 平频取最早出现
        new = "".join(chosen)
        merged = []
        for seq in lines:
            out, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and (seq[i], seq[i + 1]) == chosen:
                    out.append(new)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            merged.append(out)
        lines = merged
        vocab += 1
        records.append({
            "chosen": chosen, "new": new, "best": best,
            "ties": len(winners), "distinct": len(counts),
            "lens": [len(s) for s in lines], "vocab": vocab,
        })
    return lines, vocab, records


def verify_ch03_bpe_five_rounds() -> None:
    """03 章 3.3.1–3.3.8：初始 16 字符、五轮选中对、词表 16→21、符号 24→17。"""
    lines, vocab, records = bpe_five_rounds()
    assert_equal(sum(len(s) for s in lines), 17, "3.3.8 最终符号总数")
    assert_close(vocab, 21, "3.3.8 最终词表条目 16+5")
    assert_equal(len(records), 5, "3.3 推演轮数")
    for idx, (rec, exp) in enumerate(zip(records, BPE_EXPECTED), 1):
        chosen, new, best, ties, distinct, n1, n2, size = exp
        assert_equal(rec["chosen"], chosen, f"3.3 第 {idx} 轮选中对")
        assert_equal(rec["new"], new, f"3.3 第 {idx} 轮新符号")
        assert_close(rec["best"], best, f"3.3 第 {idx} 轮最高频次")
        assert_close(rec["ties"], ties, f"3.3 第 {idx} 轮并列最高对数")
        assert_close(rec["distinct"], distinct, f"3.3 第 {idx} 轮不同对数")
        assert_close(rec["lens"][0], n1, f"3.3 第 {idx} 轮第一行符号数")
        assert_close(rec["lens"][1], n2, f"3.3 第 {idx} 轮第二行符号数")
        assert_close(rec["vocab"], size, f"3.3 第 {idx} 轮词表条目数")


def verify_ch03_vocab_and_id_sequences() -> None:
    """03 章 3.4.1–3.4.3：11 行词表逐行 + 三条 id 序列查表结果。"""
    assert_equal(TOKENS_11, [ID2TOKEN[i] for i in range(V)], "3.4.1 十一行词表")
    assert_equal([TOKENS_11.index(t) for t in SRC_TOKENS], SRC_IDS, "3.4.3 源句 id")
    assert_equal([TOKENS_11.index(t) for t in DEC_TOKENS], DEC_IN_IDS, "3.4.3 解码器输入 id")
    assert_equal([TOKENS_11.index(t) for t in LABEL_TOKENS], LABEL_IDS, "3.4.3 标签 id")
    assert_close(len(SRC_IDS), 4, "3.4.2 源句位置数")
    assert_close(len(DEC_IN_IDS), 5, "3.4.2 解码器输入位置数")
    assert_close(len(LABEL_IDS), 5, "3.4.2 标签位置数")
    assert_close(4 + 7, V, "3.4.2 V = 特殊 4 + 普通 7")
    assert_close(V * D_MODEL, 44, "3.6 嵌入矩阵参数 11×4")


def verify_ch04_three_masks() -> None:
    """04 章 4.5.1–4.5.4：三张掩码逐格、1/0 计数、关键 0。"""
    src = [[1 for _ in range(len(SRC_IDS))] for _ in SRC_IDS]
    tgt = [[1 if c <= r else 0 for c in range(len(DEC_IN_IDS))]
           for r in range(len(DEC_IN_IDS))]
    cross = [[1 for _ in range(len(SRC_IDS))] for _ in DEC_IN_IDS]
    assert_close(src, SRC_MASK_4X4, "4.5.1 源侧 4×4 全 1 逐格")
    assert_close(tgt, TGT_MASK_5X5, "4.5.2 目标侧 5×5 下三角逐格")
    assert_close(cross, CROSS_MASK_5X4, "4.5.3 交叉 5×4 全 1 逐格")
    zeros_src = sum(1 for row in src for x in row if x == 0)
    zeros_tgt = sum(1 for row in tgt for x in row if x == 0)
    zeros_cross = sum(1 for row in cross for x in row if x == 0)
    assert_close(sum(map(sum, src)), 16, "4.5.4 源侧 16 个 1")
    assert_close(zeros_tgt, 10, "4.5.4 目标侧 10 个 0")
    assert_close(sum(map(sum, cross)), 20, "4.5.4 交叉 20 个 1")
    assert_close(tgt[3][4], 0, "4.5.2 第 4 行第 5 列是关键 0（挡住 AI）")
    assert_close(zeros_src + zeros_tgt + zeros_cross, 10, "4.5.4 三表 0 合计")


def verify_ch04_padding_and_combined_mask() -> None:
    """04 章 4.6.2–4.6.3：右补键掩码 + 源侧组合掩码（第一批修正版）。"""
    assert_close(KEY_PADDING_MASK, [1, 1, 1, 1, 0, 0], "4.6.3 源侧键掩码逐格")
    assert_close(len(COMBINED_MASK_6X6), 6, "4.6.3 组合掩码 6 行")
    assert_close(all(len(row) == 6 for row in COMBINED_MASK_6X6), True,
                 "4.6.3 组合掩码 6 列")

    # 由规则现算：真实行双向看前 4 列，PAD 行只看自己。
    rebuilt = []
    for r in range(6):
        row = []
        for c in range(6):
            if r < 4:
                row.append(1 if c < 4 else 0)
            else:
                row.append(1 if c == r else 0)
        rebuilt.append(row)
    assert_close(rebuilt, COMBINED_MASK_6X6, "4.6.3 组合掩码逐格（修正版）")
    assert_close(COMBINED_MASK_6X6[0], [1, 1, 1, 1, 0, 0],
                 "4.6.3 前 4 行双向全可见，不是因果下三角")
    assert_close(COMBINED_MASK_6X6[0][1], 1, "4.6.3 第 1 行可看第 2 列")
    assert_close(COMBINED_MASK_6X6[4], [0, 0, 0, 0, 1, 0],
                 "4.6.3 PAD 第 5 行只看自己")
    assert_close(COMBINED_MASK_6X6[5], [0, 0, 0, 0, 0, 1],
                 "4.6.3 PAD 第 6 行只看自己")
    assert_close(COMBINED_MASK_6X6[4][5], 0, "4.6.3 PAD 行不看另一个 PAD")

    cross_pad = [[1 if c < 4 else 0 for c in range(6)] for _ in DEC_IN_IDS]
    assert_close(len(cross_pad), 5, "4.6.3 补齐后交叉掩码 5 行")
    assert_close(len(cross_pad[0]), 6, "4.6.3 补齐后交叉掩码 6 列")
    assert_close(sum(1 for row in cross_pad for x in row if x == 0), 10,
                 "4.6.3 补齐后交叉掩码 10 个 0")
    assert_close(sum(map(sum, cross_pad)), 20, "4.6.3 补齐后交叉掩码 20 个 1")


def verify_ch04_masked_softmax() -> None:
    """04 章 4.5.5：加 -∞ 后 softmax 的四位小数逐格。"""
    scores = [1.2, 0.8, 0.5, -0.3]
    exp_vals = [round(math.exp(x), 4) for x in scores]
    assert_close(exp_vals, [3.3201, 2.2255, 1.6487, 0.7408], "4.5.5 指数逐格")
    denom = round(sum(exp_vals), 4)
    assert_close(denom, 7.9351, "4.5.5 四个正数之和")
    probs = [round(x / denom, 4) for x in exp_vals] + [0.0000]
    assert_close(probs, [0.4184, 0.2805, 0.2078, 0.0934, 0.0000],
                 "4.5.5 掩码后 softmax 逐格（含被禁位置 0）")
    assert_close(probs[4], 0.0, "4.5.5 e^(-∞)=0，第 5 个概率为 0")
    assert_row_sums([probs], "4.5.5 行和（容差 1e-3）")
    global _COUNT
    _COUNT += 1


def main() -> None:
    verify_ch02_matrix_multiply()
    verify_ch02_softmax_and_stability()
    verify_ch02_embedding_matrix()
    verify_ch03_unigram_segmentation_scores()
    verify_ch03_bpe_five_rounds()
    verify_ch03_vocab_and_id_sequences()
    verify_ch04_three_masks()
    verify_ch04_padding_and_combined_mask()
    verify_ch04_masked_softmax()
    print(describe_baseline())
    print(f"02–04 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
