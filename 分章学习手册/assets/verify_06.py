# -*- coding: utf-8 -*-
"""第 6 章《单头注意力》机器复算脚本（第 5 批工程实战）。

对应正文与手算表（数值来源均为 06_单头注意力.md）：
- 6.2.4–6.2.7：Q / K / V 各 4×2 完整表，单头参数量 3×8+8=32。
- 6.3.3–6.3.5：S=QKᵀ 完整 4×4；6.3.6 /“常见误解 1”：S 不对称，
  S_12=0.1750 与 S_21=0.0872（“谁看谁表”）。
- 6.4.5：除以 sqrt(d_k)=1.4142 后的完整 4×4 缩放表。
- 6.5.3–6.5.5：掩码加在 softmax 之前；有限负数只对“部分被掩行”与
  -∞ 等价，整行被掩时 -∞ 得 NaN、-1e9 得均匀权重（静默错误）。
  6.5.4 的 4×4 掩码权重表、6.5.7 的 5×5 分数表与首/次/末行结果。
- 6.6.2–6.6.3：softmax 先减最大值后的完整 4×4 权重表 A，行和容差 1e-3。
- 6.7.3–6.7.7：AV 完整 4×2、W^O 为 2×4、H 完整 4×4；6.7.7 明文
  指出的 0.08671 与 0.08668 末位差异（按五位小数严格断言 0.08668）。
- 6.11：四个稳定技巧为文字说明，无独立数值表；“谁看谁表”的 S 不对称
  在 verify_score_matrix_and_asymmetry() 中按 6.3.6 断言。

运行命令：
    cd 分章学习手册 && python3 assets/verify_06.py

输入约定：V / d_model / h / d_k / d_v / d_ff 与三条 id 序列全部 import 自
verify_common；X_src 与四块权重、各中间表均取自上述正文表格（正文未完整
列出的只断言已给出的格）。softmax 一律用“先减本行最大值”实现。
纯 Python 标准库，无第三方依赖。
"""

from __future__ import annotations

import math

from verify_common import (
    D_FF,
    D_K,
    D_MODEL,
    D_V,
    H,
    V,
    DEC_IN_IDS,
    LABEL_IDS,
    SRC_IDS,
    assert_close as _assert_close,
    assert_row_sums,
    describe_baseline,
)

_COUNT = 0


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    global _COUNT
    _COUNT += 1
    _assert_close(actual, expected, label, path)


def assert_equal(actual, expected, label: str = "") -> None:
    """严格相等断言，用于 0.08668、NaN 判定等 atol=1e-4 无法区分的场合。"""
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


def check_row_sums(matrix, label: str = "") -> None:
    global _COUNT
    _COUNT += 1
    assert_row_sums(matrix, label)


def matmul(a, b):
    """按正文表内值做矩阵乘法，每格四舍五入到四位小数。"""
    cols = list(zip(*b))
    return [[round(sum(x * y for x, y in zip(row, col)), 4) for col in cols] for row in a]


def softmax_shifted(row):
    """正文口径：先减本行最大值，再取指数、求和、相除。"""
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    denom = sum(exps)
    return [e / denom for e in exps]


# ---- 6.2：输入与三块投影权重（6.2.4–6.2.6 正文展示值）----
X_SRC_EXPECTED = [
    [0.1000, 1.0000, 0.2000, 1.3000],
    [1.0415, 0.6403, 0.3100, 1.0000],
    [1.2093, -0.2161, 0.0200, 1.0998],
    [0.1411, -0.6900, 0.1300, 1.1996],
]
W_Q = [[0.1, 0.0], [0.2, 0.1], [0.0, 0.2], [0.1, 0.1]]
W_K = [[0.2, 0.1], [0.1, 0.0], [0.1, 0.2], [0.0, 0.1]]
W_V = [[0.1, 0.2], [0.2, 0.0], [0.1, 0.1], [0.0, 0.2]]
Q_EXPECTED = [
    [0.3400, 0.2700], [0.3322, 0.2260],
    [0.1877, 0.0924], [-0.0039, 0.0770],
]
K_EXPECTED = [
    [0.1400, 0.1800], [0.3033, 0.2662],
    [0.2223, 0.2349], [-0.0278, 0.1601],
]
V_EXPECTED = [
    [0.2300, 0.3000], [0.2632, 0.4393],
    [0.0797, 0.4638], [-0.1109, 0.2811],
]

# ---- 6.3 / 6.4 / 6.6 / 6.7 的完整手算表 ----
S_EXPECTED = [
    [0.0962, 0.1750, 0.1390, 0.0338],
    [0.0872, 0.1609, 0.1269, 0.0269],
    [0.0429, 0.0815, 0.0634, 0.0096],
    [0.0133, 0.0193, 0.0172, 0.0124],
]
S_SCALED_EXPECTED = [
    [0.0680, 0.1237, 0.0983, 0.0239],
    [0.0617, 0.1138, 0.0897, 0.0190],
    [0.0303, 0.0576, 0.0448, 0.0068],
    [0.0094, 0.0136, 0.0122, 0.0088],
]
A_EXPECTED = [
    [0.2472, 0.2614, 0.2548, 0.2366],
    [0.2475, 0.2608, 0.2546, 0.2372],
    [0.2488, 0.2557, 0.2524, 0.2430],
    [0.2496, 0.2507, 0.2503, 0.2494],
]
MASK_A_EXPECTED = [
    [1.0000, 0.0000, 0.0000, 0.0000],
    [0.4870, 0.5130, 0.0000, 0.0000],
    [0.3287, 0.3378, 0.3335, 0.0000],
    [0.2496, 0.2507, 0.2503, 0.2494],
]
AV_EXPECTED = [
    [0.1197, 0.3737], [0.1196, 0.3736],
    [0.1177, 0.3723], [0.1157, 0.3712],
]
W_O = [[0.1, 0.1, 0.0, 0.2], [0.2, 0.0, 0.1, 0.1]]
H_EXPECTED = [
    [0.0867, 0.0120, 0.0374, 0.0613],
    [0.0867, 0.0120, 0.0374, 0.0613],
    [0.0862, 0.0118, 0.0372, 0.0608],
    [0.0858, 0.0116, 0.0371, 0.0603],
]

# 6.5.7 解码器 5×5 缩放前分数表（正文完整列出）
DEC_SCORES_EXPECTED = [
    [0.1335, 0.1751, 0.1739, 0.0695, -0.0442],
    [0.1065, 0.1446, 0.1377, 0.0474, -0.0494],
    [0.0512, 0.0662, 0.0669, 0.0282, -0.0142],
    [0.0062, 0.0039, 0.0090, 0.0101, 0.0100],
    [0.0191, 0.0185, 0.0264, 0.0208, 0.0127],
]


def verify_qkv_projection() -> None:
    """6.2.4–6.2.7：X_src 4×4 → Q/K/V 各 4×2，参数量 32。"""
    assert_close(V, 11, "基线 V=11")
    assert_close(D_MODEL, 4, "基线 d_model=4")
    assert_close(H, 2, "基线 h=2")
    assert_close(D_K, 2, "基线 d_k=2")
    assert_close(D_V, 2, "基线 d_v=2")
    assert_close(D_FF, 16, "基线 d_ff=16")
    assert_close(SRC_IDS, [4, 5, 6, 7], "源句 id")
    assert_close(len(X_SRC_EXPECTED), len(SRC_IDS), "输入行数 = 源句长度")
    assert_close(matmul(X_SRC_EXPECTED, W_Q), Q_EXPECTED, "6.2.4 Q 表逐格现算")
    assert_close(matmul(X_SRC_EXPECTED, W_K), K_EXPECTED, "6.2.5 K 表逐格现算")
    assert_close(matmul(X_SRC_EXPECTED, W_V), V_EXPECTED, "6.2.6 V 表逐格现算")
    assert_close(Q_EXPECTED[0], [0.3400, 0.2700], "6.2.4 Q 第 1 行")
    assert_close(K_EXPECTED[0], [0.1400, 0.1800], "6.2.5 K 第 1 行")
    assert_close(V_EXPECTED[0], [0.2300, 0.3000], "6.2.6 V 第 1 行")
    assert_close(3 * (D_MODEL * D_K) + (D_K * D_MODEL), 32, "6.2.3 单头参数量 32")


def verify_score_matrix_and_asymmetry() -> None:
    """6.3.3–6.3.6：S 完整 4×4，且 S 不对称（谁看谁表）。"""
    assert_close(H * D_K, D_MODEL, "6.3.7 h·d_k = d_model")
    assert_close(matmul(Q_EXPECTED, list(zip(*K_EXPECTED))), S_EXPECTED,
                 "6.3.5 S=QKᵀ 逐格现算")
    assert_close(S_EXPECTED[0], [0.0962, 0.1750, 0.1390, 0.0338],
                 "6.3.3 S 第 1 行")
    assert_close(S_EXPECTED[2][2], 0.0634, "6.3.4 S_33 对角线")
    assert_close(S_EXPECTED[3][3], 0.0124, "6.3.4 S_44 对角线")
    assert_close(S_EXPECTED[0][1], 0.1750, "6.3.6 S_12（我看你）")
    assert_close(S_EXPECTED[1][0], 0.0872, "6.3.6 S_21（你看我）")
    assert_equal(S_EXPECTED[0][1] != S_EXPECTED[1][0], True,
                 "6.3.6 S 不对称：谁看谁表")


def verify_scaled_scores() -> None:
    """6.4.5：S' = S / sqrt(d_k)，sqrt(2)=1.4142，整张 4×4 缩放表。"""
    sqrt_dk = math.sqrt(D_K)
    assert_close(round(sqrt_dk, 4), 1.4142, "6.4.5 sqrt(d_k)=1.4142")
    scaled = [[round(x / sqrt_dk, 4) for x in row] for row in S_EXPECTED]
    assert_close(scaled, S_SCALED_EXPECTED, "6.4.5 缩放表逐格现算")
    assert_close(S_SCALED_EXPECTED[0], [0.0680, 0.1237, 0.0983, 0.0239],
                 "6.4.5 缩放后第 1 行")
    assert_close(S_SCALED_EXPECTED[0][0], 0.0680, "6.4.5 S'_11 验算")
    assert_close(S_SCALED_EXPECTED[0][1], 0.1237, "6.4.5 S'_12 验算")
    assert_close(S_SCALED_EXPECTED[3][3], 0.0088, "6.4.5 S'_44 验算")


def verify_mask_infinity_vs_finite() -> None:
    """6.5.3–6.5.5、6.5.7：-∞ 与 -1e9 仅对部分被掩行等价；整行被掩分叉。"""
    # 6.5.4：4×4 因果掩码权重表（空位补 0）
    mask_a = []
    for i, row in enumerate(S_SCALED_EXPECTED):
        masked = [x if j <= i else float("-inf") for j, x in enumerate(row)]
        mask_a.append([round(x, 4) for x in softmax_shifted(masked)])
    assert_close(mask_a, MASK_A_EXPECTED, "6.5.4 掩码后权重表逐格")
    check_row_sums(mask_a, "6.5.4 掩码后行和")
    assert_close(mask_a[0], [1.0000, 0.0000, 0.0000, 0.0000], "6.5.4 第 1 行")
    assert_close(mask_a[1], [0.4870, 0.5130, 0.0000, 0.0000], "6.5.4 第 2 行")
    assert_close(mask_a[2], [0.3287, 0.3378, 0.3335, 0.0000], "6.5.4 第 3 行")

    # 6.5.3 正确版本：有限负数只对“部分被掩行”等价
    row_inf = [S_SCALED_EXPECTED[1][j] if j <= 1 else float("-inf") for j in range(4)]
    row_finite = [S_SCALED_EXPECTED[1][j] if j <= 1 else -1e9 for j in range(4)]
    assert_close([round(x, 4) for x in softmax_shifted(row_inf)],
                 [0.4870, 0.5130, 0.0000, 0.0000], "6.5.3 部分被掩行用 -∞")
    assert_close([round(x, 4) for x in softmax_shifted(row_finite)],
                 [0.4870, 0.5130, 0.0000, 0.0000], "6.5.3 部分被掩行用 -1e9")
    assert_close([round(x, 4) for x in softmax_shifted(row_inf)],
                 [round(x, 4) for x in softmax_shifted(row_finite)],
                 "6.5.3 有限负数仅对部分被掩行等价")
    assert_equal(math.exp(-1e4) == 0.0 and math.exp(-1e9) == 0.0, True,
                 "6.5.3 有限大负数在 fp32 指数下下溢为 0")
    # 6.5.5：整行被掩时 -∞ → NaN，而 -1e9 → 均匀权重（静默错误）
    all_inf = softmax_shifted([float("-inf")] * 4)
    all_finite = softmax_shifted([-1e9] * 4)
    assert_equal(all(math.isnan(x) for x in all_inf), True,
                 "6.5.5 整行 -∞ 先减最大值得到 NaN")
    assert_close([round(x, 4) for x in all_finite], [0.2500] * 4,
                 "6.5.5 整行 -1e9 减最大值后得到均匀权重（静默错误）")

    # 6.5.7 解码器：5×5 缩放前分数表（正文完整列出，逐格断言）
    assert_close(DEC_SCORES_EXPECTED[0],
                 [0.1335, 0.1751, 0.1739, 0.0695, -0.0442], "6.5.7 解码器分数第 1 行")
    assert_close(DEC_SCORES_EXPECTED[3],
                 [0.0062, 0.0039, 0.0090, 0.0101, 0.0100], "6.5.7 解码器分数第 4 行")
    assert_close(len(DEC_SCORES_EXPECTED), len(DEC_IN_IDS), "6.5.7 解码器 5 个位置")
    assert_close(len(DEC_SCORES_EXPECTED[0]), len(DEC_IN_IDS), "6.5.7 分数 5×5")
    dec_scaled = [[round(x / math.sqrt(D_K), 4) for x in row]
                  for row in DEC_SCORES_EXPECTED]
    p1 = softmax_shifted([dec_scaled[0][0]] + [float("-inf")] * 4)
    p2 = softmax_shifted(dec_scaled[1][:2] + [float("-inf")] * 3)
    p5 = softmax_shifted(dec_scaled[4])
    assert_close([round(x, 4) for x in p1], [1.0000, 0, 0, 0, 0],
                 "6.5.7 掩码后第 1 行")
    assert_close([round(x, 4) for x in p2[:2]], [0.4933, 0.5067],
                 "6.5.7 掩码后第 2 行有效两格（先缩放再归一化）")
    assert_close([round(x, 4) for x in p5],
                 [0.1999, 0.1999, 0.2010, 0.2002, 0.1990],
                 "6.5.7 掩码后第 5 行")


def verify_softmax_weights() -> None:
    """6.6.2–6.6.3：A 完整 4×4（先减最大值）、指数值、分母与行和。"""
    a = [[round(x, 4) for x in softmax_shifted(row)] for row in S_SCALED_EXPECTED]
    assert_close(a, A_EXPECTED, "6.6.3 权重表 A 逐格现算")
    check_row_sums(A_EXPECTED, "6.6.3 行和")
    exps_row1 = [round(math.exp(x - max(S_SCALED_EXPECTED[0])), 4)
                 for x in S_SCALED_EXPECTED[0]]
    assert_close(exps_row1, [0.9458, 1.0000, 0.9749, 0.9050],
                 "6.6.2 第 1 行指数值")
    # 正文按“展示值（4 位）先舍入再相加”记分母，故这里用 exps_row1 而非全精度 exp
    assert_close(round(sum(exps_row1), 4), 3.8257, "6.6.2 第 1 行分母")
    assert_close(A_EXPECTED[0], [0.2472, 0.2614, 0.2548, 0.2366],
                 "6.6.3 A 第 1 行")
    assert_close(A_EXPECTED[3], [0.2496, 0.2507, 0.2503, 0.2494],
                 "6.6.3 A 第 4 行")


def verify_av_and_output() -> None:
    """6.7.3–6.7.7：AV 4×2、W^O 2×4、H 4×4 与 0.08668 末位差异。"""
    assert_close(len(AV_EXPECTED[0]), D_V, "6.7.2 加权结果每头 2 列")
    assert_close(matmul(A_EXPECTED, V_EXPECTED), AV_EXPECTED, "6.7.3 AV 逐格现算")
    assert_close(AV_EXPECTED[0], [0.1197, 0.3737], "6.7.3 AV 第 1 行")
    assert_close(matmul(AV_EXPECTED, W_O), H_EXPECTED, "6.7.7 H 逐格现算")
    assert_close(H_EXPECTED[0], [0.0867, 0.0120, 0.0374, 0.0613],
                 "6.7.6 输出第 1 行")
    assert_close(len(H_EXPECTED), len(X_SRC_EXPECTED), "6.7.7 输出行数 = 源句长度")
    assert_close(len(H_EXPECTED[0]), D_MODEL, "6.7.7 输出列数 = d_model")
    # 6.7.7 正文：按展示的 AV 值代入，两行末位为 0.08671 与 0.08668
    h11_full = round(AV_EXPECTED[0][0] * W_O[0][0] + AV_EXPECTED[0][1] * W_O[1][0], 5)
    h21_full = round(AV_EXPECTED[1][0] * W_O[0][0] + AV_EXPECTED[1][1] * W_O[1][0], 5)
    assert_equal(h11_full, 0.08671, "6.7.7 输出第 1 行第 1 格五位值 0.08671")
    assert_equal(h21_full, 0.08668, "6.7.7 输出第 2 行第 1 格五位值 0.08668")
    assert_close(H_EXPECTED[0][0], H_EXPECTED[1][0],
                 "6.7.7 四位小数下第 1、2 行相同")


def main() -> None:
    verify_qkv_projection()
    verify_score_matrix_and_asymmetry()
    verify_scaled_scores()
    verify_mask_infinity_vs_finite()
    verify_softmax_weights()
    verify_av_and_output()
    print(describe_baseline())
    print(f"06 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
