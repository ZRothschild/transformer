# -*- coding: utf-8 -*-
"""第 5 章机器复算脚本（第 5 批工程实战）。

对应正文与手算表：
- 05_嵌入与位置编码.md 5.5.1–5.5.2：PE 公式、两档分母 1 / 100、波长
  6.2832 / 628.3185、d=512 相邻波长比 1.0366、最慢档分母 9646.6
  （展示口径修正：9646.6，不是 9646.7）。
- 5.5.3：pos 0–4 的 5×4 正弦位置编码表，逐维手算。
- 5.6.2–5.6.3：E[pos] + PE(pos) 得到 X_src（4×4）与 X_tgt（5×4）。
- 5.7.3 / 深水区：RoPE 旋转与两组点积 -0.1411；PI、NTK-aware、YaRN
  外推分母（s=8 来自 4096→32768；b'=40000、θ1'=1/200 来自深水区算例）。

运行命令：
    cd 分章学习手册 && python3 assets/verify_05.py

输入约定：V / d_model / h / d_k / d_v / d_ff 及 id 序列全部 import 自
verify_common；E 的行、PE 展示值、外推数值均取自上述正文（正文未列出
YaRN 在 s=2 的温度数值，相关值注明为“按正文公式现算”，非杜撰正文表格）。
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
    SRC_IDS,
    assert_close as _assert_close,
    describe_baseline,
)

_COUNT = 0


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    global _COUNT
    _COUNT += 1
    _assert_close(actual, expected, label, path)


def assert_equal(actual, expected, label: str = "") -> None:
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


# ---- 5.5.3 正弦位置编码表（正文逐格展示值）----
PE_EXPECTED = [
    [0.0000,  1.0000,  0.0000,  1.0000],   # pos 0，表格位置 1
    [0.8415,  0.5403,  0.0100,  1.0000],   # pos 1，表格位置 2
    [0.9093, -0.4161,  0.0200,  0.9998],   # pos 2，表格位置 3
    [0.1411, -0.9900,  0.0300,  0.9996],   # pos 3，表格位置 4
    [-0.7568, -0.6536, 0.0400,  0.9992],   # pos 4，表格位置 5
]

# ---- 5.6.2 / 5.6.3 正文给出的词向量（按 id 取行）----
EMB_FROM_TEXT = {
    4: [0.1, 0.0, 0.2, 0.3],    # 我
    5: [0.2, 0.1, 0.3, 0.0],    # 爱
    6: [0.3, 0.2, 0.0, 0.1],    # 学习
    7: [0.0, 0.3, 0.1, 0.2],    # AI
    2: [0.1, 0.2, 0.3, 0.4],    # <BOS>
    8: [0.1, 0.2, 0.0, 0.3],    # I
    9: [0.2, 0.0, 0.3, 0.1],    # love
    10: [0.3, 0.1, 0.2, 0.0],   # learning
}

X_SRC_EXPECTED = [
    [0.1000,  1.0000,  0.2000,  1.3000],
    [1.0415,  0.6403,  0.3100,  1.0000],
    [1.2093, -0.2161,  0.0200,  1.0998],
    [0.1411, -0.6900,  0.1300,  1.1996],
]
X_TGT_EXPECTED = [
    [0.1000,  1.2000,  0.3000,  1.4000],
    [0.9415,  0.7403,  0.0100,  1.3000],
    [1.1093, -0.4161,  0.3200,  1.0998],
    [0.4411, -0.8900,  0.2300,  0.9996],
    [-0.7568, -0.3536, 0.1400,  1.1992],
]


def pe_row(pos: int) -> list[float]:
    """按 5.5 式 (5-5)(5-6) 现算一个位置的行，展示口径四舍五入到四位。"""
    row = []
    for i in range(D_MODEL // 2):
        denom = 10000 ** (2 * i / D_MODEL)
        row.append(round(math.sin(pos / denom), 4))
        row.append(round(math.cos(pos / denom), 4))
    return row


def verify_sine_frequencies_and_wavelengths() -> None:
    """5.5.1–5.5.2：两档分母、波长、几何级数比与最慢档分母 9646.6。"""
    assert_close(D_MODEL // 2, 2, "5.5.1 档数 = d_model/2")
    denoms = [10000 ** (2 * i / D_MODEL) for i in range(D_MODEL // 2)]
    assert_close(denoms, [1.0, 100.0], "5.5.1 两档分母逐格")
    assert_close(round(math.sqrt(10000), 4), 100.0, "5.5.1 10000^0.5 = 100")
    assert_close(round(2 * math.pi, 4), 6.2832, "5.5.2 第 1 档波长")
    assert_close(round(2 * math.pi * 100, 4), 628.3185, "5.5.2 第 2 档波长")
    assert_close(denoms[1] / denoms[0], 100.0, "5.5.2 相邻档波长比 = 100")
    assert_close(round(10000 ** (2 / 512), 4), 1.0366,
                 "5.5.2 d=512 相邻档波长比 1.0366")
    # 正文修正口径：9646.6，不是 9646.7
    assert_close(round(10000 ** (510 / 512), 1), 9646.6,
                 "5.5.2 d=512 最慢档分母（修正口径 9646.6）")
    assert_close(round(10000 / 1.03663, 1), 9646.6,
                 "5.5.2 复核 10000/1.03663 = 9646.6")
    assert_close(round(2 * math.pi * 9646.6, -2), 6.06e4,
                 "5.5.2 最慢档波长约 6.06e4")


def verify_sine_table_pos0_to4() -> None:
    """5.5.3：pos 0–4 五行四列，按公式现算与正文展示值逐格对齐。"""
    assert_close(len(PE_EXPECTED), 5, "5.5.3 位置数 pos 0–4")
    assert_close(all(len(row) == D_MODEL for row in PE_EXPECTED), True,
                 "5.5.3 每行 4 维")
    for pos, expected in enumerate(PE_EXPECTED):
        assert_close(pe_row(pos), expected, f"5.5.3 pos={pos} 四个分量逐格")
    computed = [pe_row(p) for p in range(5)]
    assert_close(len(set(map(tuple, computed))), 5, "5.5.4 性质一：5 行互不相同")
    assert_close(all(-1.0 <= x <= 1.0 for row in computed for x in row), True,
                 "5.5.4 性质二：有界 [-1,1]")
    assert_close(pe_row(1)[0], 0.8415, "5.5.3 pos=1 第 1 维 sin(1)")
    assert_close(pe_row(1)[3], 1.0000, "5.5.3 pos=1 第 4 维 cos(0.01) 展示值")
    assert_close(pe_row(3)[0], 0.1411, "5.5.3 pos=3 第 1 维 sin(3)")
    assert_close(pe_row(3)[1], -0.9900, "5.5.3 pos=3 第 2 维 cos(3)")


def verify_embedding_plus_position() -> None:
    """5.6.2–5.6.3：词向量 + 位置编码，X_src 4×4 与 X_tgt 5×4 逐格。"""
    assert_close(V, 11, "5.6 V = 11")
    assert_close(D_FF, 16, "5.6 d_ff = 16")
    assert_close(H * D_K, D_MODEL, "5.6 h × d_k = d_model")
    assert_close(D_K, D_V, "5.6 d_k = d_v")

    x_src = [[round(a + b, 4) for a, b in zip(EMB_FROM_TEXT[i], pe_row(p))]
             for p, i in enumerate(SRC_IDS)]
    x_tgt = [[round(a + b, 4) for a, b in zip(EMB_FROM_TEXT[i], pe_row(p))]
             for p, i in enumerate(DEC_IN_IDS)]
    assert_close(len(x_src), 4, "5.6.2 X_src 4 行")
    assert_close(len(x_src[0]), D_MODEL, "5.6.2 X_src 4 列")
    assert_close(len(x_tgt), 5, "5.6.3 X_tgt 5 行")
    assert_close(len(x_tgt[0]), D_MODEL, "5.6.3 X_tgt 4 列")
    assert_close(x_src, X_SRC_EXPECTED, "5.6.2 编码器输入逐格")
    assert_close(x_tgt, X_TGT_EXPECTED, "5.6.3 解码器输入逐格")
    assert_close(x_src[0], [0.1000, 1.0000, 0.2000, 1.3000],
                 "5.6.2 “我”在位置 1")
    assert_close(x_src[2], [1.2093, -0.2161, 0.0200, 1.0998],
                 "5.6.2 “学习”在位置 3")
    assert_equal(x_src[3] != x_tgt[4], True,
                 "5.6.3 同一个 AI（id=7）在不同位置结果不同")


def rotate(vec, theta: float):
    """RoPE 的二维旋转块 R(θ) 作用于向量。"""
    c, s = math.cos(theta), math.sin(theta)
    return [c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]]


def verify_rope_relative_distance() -> None:
    """5.7.3 / 深水区：θ0=1、θ1=1/100、两组点积同为 -0.1411。"""
    theta = [10000 ** (-2 * j / D_MODEL) for j in range(D_MODEL // 2)]
    assert_close(theta, [1.0, 0.01], "深水区 θ0=1、θ1=1/100 逐格")

    q, k = [1.0, 0.0], [0.0, 1.0]
    q1 = rotate(q, 1.0)
    k4 = rotate(k, 4.0)
    q2 = rotate(q, 2.0)
    k5 = rotate(k, 5.0)
    assert_close([round(x, 4) for x in q1], [0.5403, 0.8415], "深水区 q̃₁ 逐格")
    assert_close([round(x, 4) for x in k4], [0.7568, -0.6536], "深水区 k̃₄ 逐格")
    assert_close([round(x, 4) for x in q2], [-0.4161, 0.9093], "深水区 q̃₂ 逐格")
    assert_close([round(x, 4) for x in k5], [0.9589, 0.2837], "深水区 k̃₅ 逐格")
    dot14 = round(q1[0] * k4[0] + q1[1] * k4[1], 4)
    dot25 = round(q2[0] * k5[0] + q2[1] * k5[1], 4)
    assert_close(dot14, -0.1411, "深水区 m=1,n=4 点积")
    assert_close(dot25, -0.1411, "深水区 m=2,n=5 点积（同距离 3）")
    assert_close(dot14, dot25, "深水区 相对距离相同 → 点积相同")
    assert_close(round(-math.sin(3), 4), -0.1411, "深水区式 (5-10) 一次算完")
    assert_close(round(math.sqrt(sum(x * x for x in rotate(q, 3.0))), 4), 1.0,
                 "深水区 旋转不改向量长度 |R_m q| = |q|")


def verify_extrapolation_denominators() -> None:
    """深水区：PI 的 s=8、NTK-aware b'=40000、YaRN 温度分母 t。"""
    # PI：正文 5.7.3 训练 4096、推理 32768 → s=8，pos'=pos/s
    s_pi = 32768 / 4096
    assert_close(s_pi, 8.0, "深水区 PI 压缩倍数 s=32768/4096")
    assert_close([p / s_pi for p in range(5)], [0.0, 0.125, 0.25, 0.375, 0.5],
                 "深水区 PI pos'=pos/s（正文未列具体值，按公式现算）")

    # NTK-aware：正文代入 d=4、s=2 → b'=40000，θ0'=1，θ1'=1/200
    s_ntk, b = 2, 10000 * 2 ** (D_MODEL / (D_MODEL - 2))
    assert_close(b, 40000.0, "深水区 NTK-aware b'=10000×2^(4/2)")
    assert_close(b ** (-2 * 0 / D_MODEL), 1.0, "深水区 θ0'=1")
    assert_close(round(b ** (-2 * 1 / D_MODEL), 4), 0.0050,
                 "深水区 θ1'=40000^(-2/4)=1/200")
    assert_close(round(b ** (-2 * 1 / D_MODEL), 4), round(1 / 200, 4),
                 "深水区 θ1'=1/200 分子分母核对")
    assert_close(round(2 * math.pi * (1 / (b ** (-2 / D_MODEL))), 4),
                 round(2 * 628.3185, 4), "深水区 最慢档波长翻倍")

    # YaRN：正文给公式 √1/t = 0.1 ln s + 1 与“Q/K 各乘 √1/t → logits 乘 1/t”。
    # 正文未单列 s=2 的数值，这里显式标注为按正文公式现算的展示值。
    mult = 0.1 * math.log(s_ntk) + 1
    t = 1 / (mult * mult)
    assert_close(round(mult, 4), 1.0693,
                 "深水区 YaRN √(1/t)=0.1·ln2+1（按公式现算）")
    assert_close(round(t, 4), 0.8746,
                 "深水区 YaRN 温度分母 t（按公式现算）")
    assert_close(round(1 / t, 4), 1.1434,
                 "深水区 YaRN logits 整体倍数 1/t（按公式现算）")
    q1, k4 = rotate([1.0, 0.0], 1.0), rotate([0.0, 1.0], 4.0)
    raw = q1[0] * k4[0] + q1[1] * k4[1]  # 正文算例点积 -0.1411
    scaled = sum(a * b for a, b in zip([x * mult for x in q1],
                                       [x * mult for x in k4])) / math.sqrt(D_MODEL)
    via_t = raw / (t * math.sqrt(D_MODEL))
    assert_close(round(scaled, 4), round(via_t, 4),
                 "深水区 YaRN 两种写法等价：Q/K 缩放 = 分母 t√d")


def main() -> None:
    verify_sine_frequencies_and_wavelengths()
    verify_sine_table_pos0_to4()
    verify_embedding_plus_position()
    verify_rope_relative_distance()
    verify_extrapolation_denominators()
    print(describe_baseline())
    print(f"05 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
