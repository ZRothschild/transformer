# -*- coding: utf-8 -*-
"""第 7 章《多头注意力与省 KV》机器复算脚本（第 5 批工程实战）。

对应正文与手算表（数值来源均为 07_多头注意力与省KV.md）：
- 7.1.3–7.1.5：W^Q/W^K/W^V/W^O 各 4×4，按列切成头 1（前 2 列）与
  头 2（后 2 列），h·d_k=d_model=4。
- 7.2.1–7.2.5：头 1 的 Q₁/K₁/V₁、分数、缩放、softmax、A₁V₁（与第 6 章对账）。
- 7.3.1–7.3.5：头 2 的 Q₂/K₂/V₂、分数、缩放、softmax、A₂V₂。第三批
  复核确认 7.3.3 的 0.2594 / 0.2405 按四舍五入口径是正确的，脚本保留
  这两个数，不作“修正”。
- 7.4.1–7.4.2：拼接 4×4 与乘 W^O 后的 4×4 输出。
- 7.4.4：教学放大实验——W^Q/W^K 同乘 5 得缩放分数
  [1.7000, 3.0925, 2.4575, 0.5975]，softmax 最大概率 0.2614→0.5374。
- 7.5.1–7.5.3：参数 3×16+16=64；乘加 384（含全宽单头对照 384）。
- 7.6.2–7.6.4：KV Cache 5×2×2×2=40 个数，fp32 160 字节 / fp16 80
  字节；MQA 5×1×2×2=20 个数，fp32 80 字节、省 50%。MQA 的 fp16
  40 字节正文未单列，按同一口径现算（docstring 注明，非杜撰正文表格）。

运行命令：
    cd 分章学习手册 && python3 assets/verify_07.py

输入约定：V / d_model / h / d_k / d_v / d_ff 与三条 id 序列全部 import 自
verify_common；权重与中间表均取自上述正文表格（正文未完整列出的只断言
已给出的格）。softmax 一律用“先减本行最大值”实现。
纯 Python 标准库，无第三方依赖。
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP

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
    """严格相等断言，用于 0.5374、字节数等需要精确匹配的场合。"""
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


def check_row_sums(matrix, label: str = "") -> None:
    global _COUNT
    _COUNT += 1
    assert_row_sums(matrix, label)


def round4(x):
    """正文展示口径的四舍五入（ROUND_HALF_UP，避免浮点 round 的 ties-to-even）。"""
    return float(Decimal(str(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def matmul(a, b):
    """按正文表内值做矩阵乘法，每格按展示口径四舍五入到四位小数。

    7.4.2 第 4 行第 2 列精确值是 0.03735，正文按四舍五入记 0.0374，
    故这里用 Decimal 的 ROUND_HALF_UP，而不是 Python round 的 ties-to-even。
    """
    cols = list(zip(*b))
    return [[round4(sum(Decimal(str(x)) * Decimal(str(y))
                        for x, y in zip(row, col))) for col in cols] for row in a]


def softmax_shifted(row):
    """正文口径：先减本行最大值，再取指数、求和、相除。"""
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    denom = sum(exps)
    return [e / denom for e in exps]


# ---- 7.1.5：输入与四块 4×4 权重（正文完整列出）----
X_SRC_EXPECTED = [
    [0.1000, 1.0000, 0.2000, 1.3000],
    [1.0415, 0.6403, 0.3100, 1.0000],
    [1.2093, -0.2161, 0.0200, 1.0998],
    [0.1411, -0.6900, 0.1300, 1.1996],
]
W_Q = [[0.1, 0.0, 0.0, 0.2],
       [0.2, 0.1, 0.1, 0.1],
       [0.0, 0.2, 0.2, 0.0],
       [0.1, 0.1, 0.1, 0.0]]
W_K = [[0.2, 0.1, 0.1, 0.1],
       [0.1, 0.0, 0.0, 0.2],
       [0.1, 0.2, 0.2, 0.1],
       [0.0, 0.1, 0.1, 0.0]]
W_V = [[0.1, 0.2, 0.2, 0.1],
       [0.2, 0.0, 0.1, 0.2],
       [0.1, 0.1, 0.0, 0.1],
       [0.0, 0.2, 0.1, 0.0]]
W_O = [[0.1, 0.1, 0.0, 0.2],
       [0.2, 0.0, 0.1, 0.1],
       [0.0, 0.1, 0.2, 0.0],
       [0.1, 0.0, 0.1, 0.2]]

# ---- 7.2：头 1 全链（与第 6 章同一组数）----
Q1_EXPECTED = [
    [0.3400, 0.2700], [0.3322, 0.2260],
    [0.1877, 0.0924], [-0.0039, 0.0770],
]
K1_EXPECTED = [
    [0.1400, 0.1800], [0.3033, 0.2662],
    [0.2223, 0.2349], [-0.0278, 0.1601],
]
V1_EXPECTED = [
    [0.2300, 0.3000], [0.2632, 0.4393],
    [0.0797, 0.4638], [-0.1109, 0.2811],
]
S1_EXPECTED = [
    [0.0962, 0.1750, 0.1390, 0.0338],
    [0.0872, 0.1609, 0.1269, 0.0269],
    [0.0429, 0.0815, 0.0634, 0.0096],
    [0.0133, 0.0193, 0.0172, 0.0124],
]
S1_SCALED_EXPECTED = [
    [0.0680, 0.1237, 0.0983, 0.0239],
    [0.0617, 0.1138, 0.0897, 0.0190],
    [0.0303, 0.0576, 0.0448, 0.0068],
    [0.0094, 0.0136, 0.0122, 0.0088],
]
A1_EXPECTED = [
    [0.2472, 0.2614, 0.2548, 0.2366],
    [0.2475, 0.2608, 0.2546, 0.2372],
    [0.2488, 0.2557, 0.2524, 0.2430],
    [0.2496, 0.2507, 0.2503, 0.2494],
]
O1_EXPECTED = [
    [0.1197, 0.3737], [0.1196, 0.3736],
    [0.1177, 0.3723], [0.1157, 0.3712],
]

# ---- 7.3：头 2 全链 ----
Q2_EXPECTED = [
    [0.2700, 0.1200], [0.2260, 0.2723],
    [0.0924, 0.2203], [0.0770, -0.0408],
]
K2_EXPECTED = [
    [0.1800, 0.2300], [0.2662, 0.2632],
    [0.2349, 0.0797], [0.1601, -0.1109],
]
V2_EXPECTED = [
    [0.2500, 0.2300], [0.3723, 0.2632],
    [0.3302, 0.0797], [0.0792, -0.1109],
]
S2_EXPECTED = [
    [0.0762, 0.1035, 0.0730, 0.0299],
    [0.1033, 0.1318, 0.0748, 0.0060],
    [0.0673, 0.0826, 0.0393, -0.0096],
    [0.0045, 0.0097, 0.0148, 0.0168],
]
S2_SCALED_EXPECTED = [
    [0.0539, 0.0732, 0.0516, 0.0211],
    [0.0730, 0.0932, 0.0529, 0.0042],
    [0.0476, 0.0584, 0.0278, -0.0068],
    [0.0032, 0.0069, 0.0105, 0.0119],
]
A2_EXPECTED = [
    [0.2510, 0.2558, 0.2504, 0.2428],
    [0.2542, 0.2594, 0.2491, 0.2373],
    [0.2539, 0.2567, 0.2489, 0.2405],
    [0.2488, 0.2497, 0.2506, 0.2509],
]
O2_EXPECTED = [
    [0.2599, 0.1181], [0.2612, 0.1203],
    [0.2603, 0.1191], [0.2578, 0.1151],
]

# ---- 7.4：拼接与输出 ----
CONCAT_EXPECTED = [
    [0.1197, 0.3737, 0.2599, 0.1181],
    [0.1196, 0.3736, 0.2612, 0.1203],
    [0.1177, 0.3723, 0.2603, 0.1191],
    [0.1157, 0.3712, 0.2578, 0.1151],
]
Y_EXPECTED = [
    [0.0985, 0.0380, 0.1012, 0.0849],
    [0.0987, 0.0381, 0.1016, 0.0853],
    [0.0981, 0.0378, 0.1012, 0.0846],
    [0.0973, 0.0374, 0.1002, 0.0833],
]


def verify_weights_and_split() -> None:
    """7.1.3–7.1.5：一次投影成 4×4，再按列切成 2+2 两个头。"""
    assert_close(V, 11, "基线 V=11")
    assert_close(D_MODEL, 4, "基线 d_model=4")
    assert_close(H, 2, "基线 h=2")
    assert_close(D_K, 2, "基线 d_k=2")
    assert_close(D_V, 2, "基线 d_v=2")
    assert_close(D_FF, 16, "基线 d_ff=16")
    assert_close(SRC_IDS, [4, 5, 6, 7], "源句 id")
    assert_close(DEC_IN_IDS, [2, 8, 9, 10, 7], "解码器输入 id（KV Cache 用 5 位置）")
    assert_close(LABEL_IDS, [8, 9, 10, 7, 3], "标签 id")
    assert_close(H * D_K, D_MODEL, "7.1.4 h·d_k=d_model")
    for name, w, exp1, exp2 in (
        ("W^Q", W_Q, Q1_EXPECTED, Q2_EXPECTED),
        ("W^K", W_K, K1_EXPECTED, K2_EXPECTED),
        ("W^V", W_V, V1_EXPECTED, V2_EXPECTED),
    ):
        proj = matmul(X_SRC_EXPECTED, w)
        assert_close([row[:2] for row in proj], exp1,
                     f"7.1.3 {name} 前两列 → 头 1 逐格")
        assert_close([row[2:] for row in proj], exp2,
                     f"7.1.3 {name} 后两列 → 头 2 逐格")
    assert_close(W_Q[0], [0.1, 0.0, 0.0, 0.2], "7.1.5 W^Q 第 1 行")
    assert_close(W_O[2], [0.0, 0.1, 0.2, 0.0], "7.1.5 W^O 第 3 行")


def verify_head1() -> None:
    """7.2.1–7.2.5：头 1 从投影到 A₁V₁，与第 6 章对账。"""
    assert_close(Q1_EXPECTED[0], [0.3400, 0.2700], "7.2.1 Q₁ 第 1 行")
    assert_close(K1_EXPECTED[0], [0.1400, 0.1800], "7.2.1 K₁ 第 1 行")
    assert_close(V1_EXPECTED[0], [0.2300, 0.3000], "7.2.1 V₁ 第 1 行")
    assert_close(matmul(Q1_EXPECTED, list(zip(*K1_EXPECTED))), S1_EXPECTED,
                 "7.2.2 头 1 分数表逐格")
    scaled = [[round(x / math.sqrt(D_K), 4) for x in row] for row in S1_EXPECTED]
    assert_close(scaled, S1_SCALED_EXPECTED, "7.2.3 头 1 缩放表逐格")
    a1 = [[round(x, 4) for x in softmax_shifted(row)] for row in S1_SCALED_EXPECTED]
    assert_close(a1, A1_EXPECTED, "7.2.3 头 1 softmax 表逐格")
    check_row_sums(A1_EXPECTED, "7.2.3 头 1 行和")
    assert_close(A1_EXPECTED[0], [0.2472, 0.2614, 0.2548, 0.2366],
                 "7.2.3 头 1 权重第 1 行")
    assert_close(matmul(A1_EXPECTED, V1_EXPECTED), O1_EXPECTED,
                 "7.2.4 头 1 A₁V₁ 逐格")
    assert_close(O1_EXPECTED[0], [0.1197, 0.3737], "7.2.4 头 1 输出第 1 行")


def verify_head2() -> None:
    """7.3.1–7.3.5：头 2 全链；0.2594/0.2405 按正文四舍五入口径保留。"""
    assert_close(Q2_EXPECTED[0], [0.2700, 0.1200], "7.3.1 Q₂ 第 1 行")
    assert_close(K2_EXPECTED[0], [0.1800, 0.2300], "7.3.1 K₂ 第 1 行")
    assert_close(V2_EXPECTED[0], [0.2500, 0.2300], "7.3.1 V₂ 第 1 行")
    assert_close(matmul(Q2_EXPECTED, list(zip(*K2_EXPECTED))), S2_EXPECTED,
                 "7.3.2 头 2 分数表逐格")
    assert_close(S2_EXPECTED[0][1], 0.1035, "7.3.2 s₁₂⁽²⁾ = 0.1035")
    scaled = [[round(x / math.sqrt(D_K), 4) for x in row] for row in S2_EXPECTED]
    assert_close(scaled, S2_SCALED_EXPECTED, "7.3.2 头 2 缩放表逐格")
    a2 = [[round(x, 4) for x in softmax_shifted(row)] for row in S2_SCALED_EXPECTED]
    assert_close(a2, A2_EXPECTED, "7.3.3 头 2 softmax 表逐格")
    check_row_sums(A2_EXPECTED, "7.3.3 头 2 行和")
    assert_close(A2_EXPECTED[0], [0.2510, 0.2558, 0.2504, 0.2428],
                 "7.3.3 头 2 权重第 1 行")
    assert_close(A2_EXPECTED[1][1], 0.2594, "7.3.3 头 2 末位 0.2594（正文口径）")
    assert_close(A2_EXPECTED[2][3], 0.2405, "7.3.3 头 2 末位 0.2405（正文口径）")
    assert_close(matmul(A2_EXPECTED, V2_EXPECTED), O2_EXPECTED,
                 "7.3.4 头 2 A₂V₂ 逐格")
    assert_close(O2_EXPECTED[0], [0.2599, 0.1181], "7.3.4 头 2 输出第 1 行")


def verify_concat_and_output() -> None:
    """7.4.1–7.4.2：4×2 + 4×2 拼成 4×4，再乘 W^O 混头。"""
    concat = [o1 + o2 for o1, o2 in zip(O1_EXPECTED, O2_EXPECTED)]
    assert_close(concat, CONCAT_EXPECTED, "7.4.1 拼接表逐格")
    assert_close(len(concat[0]), D_MODEL, "7.4.1 拼接列数 2+2=4")
    assert_close(matmul(CONCAT_EXPECTED, W_O), Y_EXPECTED, "7.4.2 输出表逐格")
    assert_close(Y_EXPECTED[0], [0.0985, 0.0380, 0.1012, 0.0849],
                 "7.4.2 输出第 1 行")
    assert_close(len(Y_EXPECTED), len(SRC_IDS), "7.4.2 输出行数 = 源句长度")


def verify_param_and_compute_budget() -> None:
    """7.5.1–7.5.3：参数 64，乘加 384（与全宽单头相同）。"""
    assert_close(len(W_Q) * len(W_Q[0]), 16, "7.5.1 W^Q 16 个参数")
    assert_close(3 * D_MODEL * (H * D_K) + D_MODEL * D_MODEL, 64,
                 "7.5.1 多头参数 3×16+16=64")
    per_step = [64, 64, 64, 32, 32, 32, 32, 64]  # Q/K/V、两头分数与加权、W^O
    assert_close(sum(per_step), 384, "7.5.3 多头乘加合计 384")
    assert_close(3 * 64 + 64 + 64 + 64, 384, "7.5.3 全宽单头对照 384")
    assert_equal(sum(per_step), 3 * 64 + 64 + 64 + 64,
                 "7.5.3 多头与全宽单头乘加相同")


def verify_kv_cache_budget() -> None:
    """7.6.2–7.6.4：40 个数 / 160 字节(fp32) / 80 字节(fp16)；MQA 40→20。"""
    n_pos = len(DEC_IN_IDS)  # 5，正文 7.6.2 明确与源句 4 区分
    assert_close(n_pos, 5, "7.6.2 解码器位置数 N=5")
    mha_nums = n_pos * H * D_K * 2  # K 与 V 两份
    assert_close(mha_nums, 40, "7.6.2 MHA KV Cache 元素数 40")
    assert_close(n_pos * (H * D_K * 2), 40, "7.6.2 每位置 8 个数 × 5 位置")
    assert_close(mha_nums * 4, 160, "7.6.2 fp32 KV Cache 160 字节")
    assert_close(mha_nums * 2, 80, "7.6.2 fp16 同一组数 80 字节")
    assert_close(2 * n_pos * 1 * H * D_K * 4, 160, "7.6.2 公式 (7-6) = 160 字节")
    growth = [n * (H * D_K * 2) for n in range(1, n_pos + 1)]
    assert_close(growth, [8, 16, 24, 32, 40], "7.6.4 每多一位置 +8 个数")
    mqa_nums = n_pos * 1 * D_K * 2
    assert_close(mqa_nums, 20, "7.6.4 MQA KV Cache 元素数 20")
    assert_close(mqa_nums * 4, 80, "7.6.4 MQA fp32 80 字节")
    assert_close(mqa_nums * 2, 40, "7.6.4 MQA fp16 40 字节（按同一口径现算）")
    assert_close((mha_nums - mqa_nums) / mha_nums, 0.5, "7.6.4 MQA 省 50%")
    assert_equal(mqa_nums < mha_nums, True, "7.6.4 MQA 40→20 变小")


def verify_amplification_experiment() -> None:
    """7.4.4：教学放大 W^Q/W^K×5 → 最大概率 0.2614→0.5374。"""
    scaled_row = [round(x * 25, 4) for x in S1_SCALED_EXPECTED[0]]
    assert_close(scaled_row, [1.7000, 3.0925, 2.4575, 0.5975],
                 "7.4.4 放大后缩放分数逐格")
    amp = [round(x, 4) for x in softmax_shifted(scaled_row)]
    assert_close(amp, [0.1335, 0.5374, 0.2848, 0.0443],
                 "7.4.4 放大后 softmax 四格")
    assert_equal(round(sum(amp), 4), 1.0000, "7.4.4 展示值行和 1.0000")
    assert_equal(max(amp), 0.5374, "7.4.4 最大概率 0.5374")
    assert_equal(max(amp) > 0.4, True, "7.4.4 最大概率超过 0.4")
    assert_close(max(A1_EXPECTED[0]), 0.2614, "7.4.4 基线最大概率 0.2614")


def main() -> None:
    verify_weights_and_split()
    verify_head1()
    verify_head2()
    verify_concat_and_output()
    verify_param_and_compute_budget()
    verify_kv_cache_budget()
    verify_amplification_experiment()
    print(describe_baseline())
    print(f"07 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
