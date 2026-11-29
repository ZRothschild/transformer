# -*- coding: utf-8 -*-
"""贯通篇（第 15 章）逐站复算脚本（配套文件，非正文）。

对应正文：15_贯通篇_一条数值链走到底.md 15.1–15.9（全链地图 → 反向输出层梯度）。
第 10 站显式计算 LN_final，第 12 站继续穿过 LN_final 的雅可比回传到 H_dec。
目标词概率、单行 loss、整句 loss、PPL、隐状态梯度与嵌入表梯度均从同一前向链复算。

正文给数范围的说明：
- 第 10 站列出 LN_final 后的完整 H_out，但只列出第 1 行 11 个 logits；
  脚本由 H_out 与 E 复算完整 logits，并只对正文给出的首行做逐格断言；
- 第 12 站列出 ∂L/∂H_dec（5×4）与 ∂L/∂E 的 3 行（id=3/7/8），
  并明确"嵌入查表那一半梯度未走完"，故只断言已给出的部分；
- 其余各站矩阵均由正文表格逐格录入，并尽量用前一站结果复算校验。

运行：cd 分章学习手册 && python3 assets/verify_chain.py [--show-all]
"""

from __future__ import annotations

import argparse
import math

from verify_09 import W1_UNITS
from verify_common import (
    ATOL,
    D_K,
    D_MODEL,
    DEC_IN_IDS,
    ID2TOKEN,
    LABEL_IDS,
    SRC_IDS,
    V,
    assert_close as _assert_close,
    assert_row_sums as _assert_row_sums,
    describe_baseline,
)

_COUNT = 0


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    """逐格断言（递归），容差 ATOL=1e-4，实现来自公共底座。"""
    global _COUNT
    _COUNT += 1
    _assert_close(actual, expected, label, path)


def assert_tail_close(actual, expected, label: str = "", path: str = "") -> None:
    """残差相加专用：四位展示值相加会带一个末位尾差。

    正文的 X1/Y/H1/H2/H_dec 由全精度相加后舍入得到；用已舍入的加数回算
    可能差恰好 1e-4（浮点表示还会多出 ~1e-16）。容差仍取公共底座 ATOL，
    只给浮点表示留 1e-9 的 epsilon，不另造新的容差口径。
    """
    global _COUNT
    _COUNT += 1

    def walk(a, e, p):
        if isinstance(a, (list, tuple)) and isinstance(e, (list, tuple)):
            if len(a) != len(e):
                raise AssertionError(f"{label} 长度不一致: {p}")
            for i, (x, y) in enumerate(zip(a, e)):
                walk(x, y, f"{p}[{i}]")
            return
        if not math.isclose(float(a), float(e), rel_tol=0.0, abs_tol=ATOL + 1e-9):
            raise AssertionError(
                f"{label} 不一致: {p} actual={a} expected={e} diff={float(a)-float(e):+.6f}"
            )

    walk(actual, expected, path or "/")


def assert_equal(actual, expected, label: str = "") -> None:
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


def row_sums(matrix, label: str = "") -> None:
    global _COUNT
    _COUNT += 1
    _assert_row_sums(matrix, label)


def round4(x: float) -> float:
    return round(x, 4)


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


def layer_norm_row(row):
    """最终 LN：gamma=1、beta=0、eps=1e-5，中间值不先舍入。"""
    mu = sum(row) / len(row)
    std = math.sqrt(sum((v - mu) ** 2 for v in row) / len(row) + 1e-5)
    return [(v - mu) / std for v in row]


def softmax(row):
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    total = sum(exps)
    return [v / total for v in exps]


# 15.8 逐行 softmax 后，按标签顺序取到的目标词概率（四位展示值）
TARGET_PROBS = [0.0727, 0.1067, 0.0852, 0.0743, 0.0615]

# 展示值口径的期望结果（正文 15.8 口径说明）
LOSS_4DP = 2.5421        # 展示值代入
LOSS_FULL = 2.5424       # 从四位 H_dec 出发，后续中间值不舍入
SINGLE_LOSS_4DP = 2.6214  # -ln(0.0727)，展示值
SINGLE_LOSS_FULL = 2.6218  # 未舍入概率
PPL_2DP = 12.71           # e^LOSS_FULL

# ---- 第 1–2 站：15.2 位置编码与嵌入结果 ----
PE = [
    [0.0000, 1.0000, 0.0000, 1.0000],
    [0.8415, 0.5403, 0.0100, 1.0000],
    [0.9093, -0.4161, 0.0200, 0.9998],
    [0.1411, -0.9900, 0.0300, 0.9996],
    [-0.7568, -0.6536, 0.0400, 0.9992],
]
X_SRC = [
    [0.1000, 1.0000, 0.2000, 1.3000],
    [1.0415, 0.6403, 0.3100, 1.0000],
    [1.2093, -0.2161, 0.0200, 1.0998],
    [0.1411, -0.6900, 0.1300, 1.1996],
]
X_TGT = [
    [0.1000, 1.2000, 0.3000, 1.4000],
    [0.9415, 0.7403, 0.0100, 1.3000],
    [1.1093, -0.4161, 0.3200, 1.0998],
    [0.4411, -0.8900, 0.2300, 0.9996],
    [-0.7568, -0.3536, 0.1400, 1.1992],
]

# ---- 第 3–5 站：15.3 编码器 LN1 / 注意力 / 残差 ----
U_LN1 = [
    [-1.0735, 0.6831, -0.8783, 1.2686],
    [0.9880, -0.3623, -1.4740, 0.8482],
    [1.0758, -1.1759, -0.8028, 0.9029],
    [-0.0806, -1.3197, -0.0972, 1.4975],
]
Q_HEAD1_ROW1 = [0.1561, 0.0195]           # 第三批 P0-2 订正：q 不是 LN 输出
ENC_SCALED_ROW1 = [-0.0280, 0.0000, 0.0024, -0.0157]
ENC_ATTN_ROW1 = [0.2456, 0.2526, 0.2532, 0.2486]
A_ENC = [
    [0.0047, -0.0064, 0.0231, -0.0480],
    [0.0047, -0.0061, 0.0233, -0.0473],
    [0.0045, -0.0062, 0.0231, -0.0475],
    [0.0043, -0.0063, 0.0229, -0.0481],
]
X1 = [
    [0.1047, 0.9936, 0.2231, 1.2520],
    [1.0462, 0.6342, 0.3333, 0.9527],
    [1.2138, -0.2223, 0.0431, 1.0523],
    [0.1454, -0.6963, 0.1529, 1.1514],
]

# ---- 第 6 站：15.4 编码器 FFN ----
V1_LN2 = [
    [-1.0996, 0.7150, -0.8579, 1.2424],
    [1.0843, -0.3824, -1.4535, 0.7516],
    [1.1142, -1.1979, -0.7706, 0.8542],
    [-0.0656, -1.3517, -0.0542, 1.4715],
]
Z1_FIRST = 0.3575
F1 = [
    [1.0967, -0.8570, 0.6816, -0.3514],
    [0.5000, -1.0000, 0.3758, 0.6718],
    [0.5000, -1.0000, 0.4271, 1.6353],
    [0.5164, -1.0000, 0.7386, 2.2021],
]
Y_ENC = [
    [1.2014, 0.1367, 0.9048, 0.9006],
    [1.5462, -0.3658, 0.7091, 1.6245],
    [1.7138, -1.2223, 0.4702, 2.6876],
    [0.6618, -1.6963, 0.8915, 3.3536],
]

# ---- 第 7 站：15.5 解码器掩码自注意力 ----
MASK_W_ROW2 = [0.4959, 0.5041, 0.0000, 0.0000, 0.0000]
M1 = [
    [-0.0233, -0.0072, -0.0188, -0.0224],
    [-0.0073, 0.0003, 0.0125, -0.0269],
    [0.0008, -0.0035, 0.0194, -0.0387],
    [0.0023, -0.0087, 0.0170, -0.0489],
    [-0.0025, -0.0138, 0.0064, -0.0547],
]
H1 = [
    [0.0767, 1.1928, 0.2812, 1.3776],
    [0.9341, 0.7406, 0.0225, 1.2730],
    [1.1101, -0.4196, 0.3394, 1.0611],
    [0.4434, -0.8987, 0.2470, 0.9506],
    [-0.7593, -0.3675, 0.1464, 1.1445],
]

# ---- 第 8 站：15.6 交叉注意力 ----
CROSS_SCALED_ROW1 = [0.0496, 0.0512, 0.0445, 0.0209]
CROSS_W_ROW1 = [0.2520, 0.2524, 0.2507, 0.2449]
A2 = [
    [0.1604, 0.0438, 0.1582, 0.0935],
    [0.1609, 0.0440, 0.1588, 0.0950],
    [0.1609, 0.0436, 0.1589, 0.0942],
    [0.1607, 0.0435, 0.1587, 0.0934],
    [0.1603, 0.0434, 0.1581, 0.0924],
]
H2 = [
    [0.2372, 1.2367, 0.4394, 1.4712],
    [1.0950, 0.7847, 0.1813, 1.3680],
    [1.2710, -0.3760, 0.4983, 1.1553],
    [0.6042, -0.8552, 0.4057, 1.0440],
    [-0.5990, -0.3241, 0.3045, 1.2370],
]

# ---- 第 9 站：15.7 解码器 FFN ----
F2 = [
    [1.1612, -0.8198, 0.6990, -0.4470],
    [0.5000, -1.0000, 0.5785, 0.5395],
    [0.5000, -1.0000, 0.3955, 1.9907],
    [0.5000, -1.0000, 0.6777, 2.2529],
    [0.7670, -1.0000, 1.2997, 1.4796],
]
H_DEC = [
    [1.3984, 0.4169, 1.1384, 1.0242],
    [1.5950, -0.2153, 0.7597, 1.9075],
    [1.7710, -1.3760, 0.8939, 3.1460],
    [1.1042, -1.8552, 1.0833, 3.2969],
    [0.1680, -1.3241, 1.6043, 2.7166],
]

# ---- 第 10 站：15.8 LN_final 与第 1 行 logits ----
H_OUT = [
    [1.1220, -1.6044, 0.3998, 0.0826],
    [0.7084, -1.4902, -0.3061, 1.0879],
    [0.4029, -1.5115, -0.1307, 1.2393],
    [0.1075, -1.5087, 0.0961, 1.3050],
    [-0.4102, -1.3924, 0.5352, 1.2674],
]
LOGITS_ROW1 = [-0.0557, -0.1857, -0.0557, 0.0557, 0.2169,
               0.1839, 0.0240, -0.4248, -0.1839, 0.3526, 0.2561]

# ---- 第 11 站：15.8 完整 5×11 概率表 ----
PROB_TABLE = [
    [0.0826, 0.0725, 0.0826, 0.0924, 0.1085, 0.1050, 0.0895, 0.0571, 0.0727, 0.1243, 0.1128],
    [0.1022, 0.0431, 0.1022, 0.0810, 0.1273, 0.0824, 0.0931, 0.0702, 0.1005, 0.1067, 0.0912],
    [0.1095, 0.0436, 0.1095, 0.0742, 0.1326, 0.0808, 0.0851, 0.0724, 0.1006, 0.1064, 0.0852],
    [0.1155, 0.0463, 0.1155, 0.0687, 0.1358, 0.0806, 0.0775, 0.0743, 0.0985, 0.1067, 0.0807],
    [0.1233, 0.0558, 0.1233, 0.0615, 0.1360, 0.0819, 0.0661, 0.0779, 0.0925, 0.1069, 0.0745],
]

# ---- 第 12 站：15.9 反向（嵌入侧未走完）----
GRAD_LOGITS_ROW1 = [0.0165, 0.0145, 0.0165, 0.0185, 0.0217, 0.0210,
                    0.0179, 0.0114, -0.1855, 0.0249, 0.0226]
GRAD_H_OUT_ROW1 = [0.0107, -0.0156, 0.0382, -0.0368]
GRAD_H_DEC = [
    [-0.0063, 0.0140, 0.0949, -0.1026],
    [-0.0081, 0.0187, -0.0323, 0.0218],
    [-0.0210, 0.0075, -0.0022, 0.0157],
    [0.0138, -0.0094, 0.0083, -0.0126],
    [-0.0171, 0.0097, 0.0040, 0.0034],
]
GRAD_E_ROWS = {
    3: [0.1167, 0.1644, -0.0987, -0.1824],
    7: [0.0023, 0.1965, -0.0111, -0.1877],
    8: [-0.1912, 0.1817, -0.0711, 0.0807],
}
# E 的 11 行回查 5.1.4（15.2 注：复算完整权重表需回查该处）
E_ROWS = [
    [-0.2, -0.1, 0.0, 0.1], [0.0, 0.2, 0.4, -0.3],
    [0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1],
    [0.1, 0.0, 0.2, 0.3], [0.2, 0.1, 0.3, 0.0],
    [0.3, 0.2, 0.0, 0.1], [0.0, 0.3, 0.1, 0.2],
    [0.1, 0.2, 0.0, 0.3], [0.2, 0.0, 0.3, 0.1],
    [0.3, 0.1, 0.2, 0.0],
]


def output_forward():
    """第 10–11 站：H_dec → LN_final → logits → softmax。"""
    h_out = [layer_norm_row(row) for row in H_DEC]
    logits = [[sum(h_out[t][k] * E_ROWS[j][k] for k in range(D_MODEL))
               for j in range(V)] for t in range(5)]
    probs = [softmax(row) for row in logits]
    return h_out, logits, probs


# ==================== 已有的基础断言 ====================
def verify_target_probs() -> None:
    """对应 15.8 目标词概率表：断言第 3/4/5 位的目标概率。"""
    assert_close(TARGET_PROBS[2], 0.0852, "第 3 位 learning(id=10)")
    assert_close(TARGET_PROBS[3], 0.0743, "第 4 位 AI(id=7)")
    assert_close(TARGET_PROBS[4], 0.0615, "第 5 位 <EOS>(id=3)")
    assert len(TARGET_PROBS) == len(LABEL_IDS) == 5, "目标概率与标签长度必须一致"


def verify_loss() -> None:
    """对应 15.8：展示值 loss=2.5421，后续中间值不舍入时 loss=2.5424。"""
    loss = -sum(math.log(p) for p in TARGET_PROBS) / len(TARGET_PROBS)
    assert_close(loss, LOSS_4DP, "loss（展示值口径）")
    single = -math.log(TARGET_PROBS[0])
    assert_close(single, SINGLE_LOSS_4DP, "第 1 个位置单行 loss（展示值口径）")
    _, _, probs = output_forward()
    full_targets = [probs[t][LABEL_IDS[t]] for t in range(5)]
    full_loss = -sum(math.log(p) for p in full_targets) / 5
    assert_close(full_loss, LOSS_FULL, "loss（后续中间值不舍入）")
    assert_close(-math.log(full_targets[0]), SINGLE_LOSS_FULL, "第 1 个位置单行 loss（未舍入）")
    assert round(math.exp(full_loss), 2) == PPL_2DP, "PPL 应沿用未舍入 loss=2.5424"


# ==================== 第 5 批补全：逐站断言 ====================
def verify_station_1_ids() -> None:
    """15.2 第 1 站：分词与 id 序列（来自公共底座，正文逐条对齐）。"""
    assert_equal(SRC_IDS, [4, 5, 6, 7], "15.2 源句 id")
    assert_equal(DEC_IN_IDS, [2, 8, 9, 10, 7], "15.2 解码器输入 id")
    assert_equal(LABEL_IDS, [8, 9, 10, 7, 3], "15.2 目标标签 id")
    assert_equal([ID2TOKEN[i] for i in LABEL_IDS],
                 ["I", "love", "learning", "AI", "<EOS>"], "15.2 标签词元")


def verify_station_2_embedding() -> None:
    """15.2 第 2 站：位置编码表与 X=Emb+PE 的两张矩阵逐格。"""
    assert_equal(len(PE), 5, "位置编码 5 个 pos")
    assert_equal(PE[1], [0.8415, 0.5403, 0.0100, 1.0000], "15.2 pos=1 位置编码")
    assert_equal(PE[4], [-0.7568, -0.6536, 0.0400, 0.9992], "15.2 pos=4 位置编码")
    assert_equal(len(X_SRC), 4, "15.2 X_src 4 行")
    assert_equal(len(X_TGT), 5, "15.2 X_tgt 5 行")
    assert_close(X_SRC[0], [0.1000, 1.0000, 0.2000, 1.3000], "15.2 X_src 首行")
    assert_close(X_TGT[4], [-0.7568, -0.3536, 0.1400, 1.1992], "15.2 X_tgt 末行")
    src = [[round4(E_ROWS[SRC_IDS[r]][c] + PE[r][c]) for c in range(D_MODEL)]
           for r in range(len(SRC_IDS))]
    tgt = [[round4(E_ROWS[DEC_IN_IDS[r]][c] + PE[r][c]) for c in range(D_MODEL)]
           for r in range(len(DEC_IN_IDS))]
    assert_close(src, X_SRC, "15.2 X_src 全表逐格（Emb+PE）")
    assert_close(tgt, X_TGT, "15.2 X_tgt 全表逐格（Emb+PE）")


def verify_station_3_ln1() -> None:
    """15.3 第 3 站：编码器 LN₁ 后 U 的 4×4 逐格。"""
    assert_equal(len(U_LN1), 4, "U 4 行")
    assert_close(U_LN1[0], [-1.0735, 0.6831, -0.8783, 1.2686], "15.3 U 首行")
    assert_close(U_LN1, [[-1.0735, 0.6831, -0.8783, 1.2686],
                         [0.9880, -0.3623, -1.4740, 0.8482],
                         [1.0758, -1.1759, -0.8028, 0.9029],
                         [-0.0806, -1.3197, -0.0972, 1.4975]], "15.3 U 全表")
    means = [sum(row) / D_MODEL for row in U_LN1]
    assert_equal(max(abs(m) for m in means) < 1e-3, True,
                 "15.3 LN 后每行均值≈0（四位展示有尾差）")


def verify_station_4_encoder_attention() -> None:
    """15.3 第 4 站：q=[0.1561,0.0195]（P0-2 订正）+ 缩放分数 + 注意力权重。"""
    assert_close(Q_HEAD1_ROW1, [0.1561, 0.0195],
                 "15.3 头 1 第一行 q（第三批 P0-2 订正，不是 LN 输出）")
    assert_close(U_LN1[0][:2], [-1.0735, 0.6831],
                 "15.3 与之区分：LN 输出首两维")
    assert_close(ENC_SCALED_ROW1, [-0.0280, 0.0000, 0.0024, -0.0157],
                 "15.3 缩放后分数")
    assert_close(ENC_ATTN_ROW1, [0.2456, 0.2526, 0.2532, 0.2486],
                 "15.3 softmax 权重")
    assert_close(sum(ENC_ATTN_ROW1), 1.0000, "15.3 注意力行和")
    assert_close(A_ENC[0], [0.0047, -0.0064, 0.0231, -0.0480], "15.3 MHA 输出首行")


def verify_station_5_residual() -> None:
    """15.3 第 5 站：X1=X_src+A，逐格相加。"""
    x1 = [[round4(X_SRC[r][c] + A_ENC[r][c]) for c in range(D_MODEL)]
          for r in range(len(X_SRC))]
    assert_tail_close(x1, X1, "15.3 X1=X_src+A 全表（末位尾差）")
    assert_close(X1[0], [0.1047, 0.9936, 0.2231, 1.2520], "15.3 X1 首行")
    delta = [X1[r][c] - X_SRC[r][c] for r in range(4) for c in range(D_MODEL)]
    assert_equal(max(abs(v) for v in delta) < 0.05, True,
                 "15.10 残差增量都在 ±0.05 以内")


def verify_station_6_encoder_ffn() -> None:
    """15.4 第 6 站：由当前 V1 复算 ReLU 负数，再核对 F1 与 Y。"""
    z_rows = [[sum(x * w for x, w in zip(row, unit[:4])) + unit[4]
               for unit in W1_UNITS] for row in V1_LN2]
    negative_units = [[j + 1 for j, value in enumerate(z_row) if value < 0]
                      for z_row in z_rows]
    assert_close(z_rows[0][0], Z1_FIRST, "15.4 由 V1 复算‘我’行第 1 个中间单元 z1")
    assert_equal(negative_units[0], [4, 5, 8, 11, 12, 14, 15],
                 "15.4 ‘我’行被 ReLU 关掉的 7 个单元")
    assert_equal([len(row) for row in negative_units], [7, 7, 10, 6],
                 "15.4 四行 ReLU 负数个数 7/7/10/6")
    assert_close(V1_LN2[0], [-1.0996, 0.7150, -0.8579, 1.2424], "15.4 V1 首行")
    y = [[round4(X1[r][c] + F1[r][c]) for c in range(D_MODEL)] for r in range(4)]
    assert_tail_close(y, Y_ENC, "15.4 Y=X1+F1 全表（末位尾差）")
    assert_close(Y_ENC[0], [1.2014, 0.1367, 0.9048, 0.9006], "15.4 编码器输出首行")
    assert_equal(len(Y_ENC[0]), D_MODEL, "编码器输出 Y 仍为 4 维")


def verify_station_7_masked_attention() -> None:
    """15.5 第 7 站：掩码后两格有效、M1 与 H1。"""
    assert_close(MASK_W_ROW2, [0.4959, 0.5041, 0.0000, 0.0000, 0.0000],
                 "15.5 头 1 第 2 行掩码后权重")
    assert_close(sum(MASK_W_ROW2), 1.0000, "15.5 掩码后仅两格、和为 1")
    h1 = [[round4(X_TGT[r][c] + M1[r][c]) for c in range(D_MODEL)]
          for r in range(len(X_TGT))]
    assert_tail_close(h1, H1, "15.5 H1=X_tgt+M1 全表（末位尾差）")
    assert_close(H1[1], [0.9341, 0.7406, 0.0225, 1.2730], "15.5 H1 第 2 行")


def verify_station_8_cross_attention() -> None:
    """15.6 第 8 站：Q 来自解码器、K/V 来自编码器；无因果掩码。"""
    assert_close(CROSS_SCALED_ROW1, [0.0496, 0.0512, 0.0445, 0.0209],
                 "15.6 头 1 第 1 行缩放后分数")
    assert_close(CROSS_W_ROW1, [0.2520, 0.2524, 0.2507, 0.2449],
                 "15.6 头 1 第 1 行 softmax 权重")
    assert_close(sum(CROSS_W_ROW1), 1.0000, "15.6 交叉注意力行和")
    h2 = [[round4(H1[r][c] + A2[r][c]) for c in range(D_MODEL)] for r in range(5)]
    assert_tail_close(h2, H2, "15.6 H2=H1+A2 全表（末位尾差）")
    assert_equal(len(A2[0]), D_MODEL, "交叉注意力输出仍为 5×4")
    assert_equal(len(A2), 5, "交叉注意力行数由 Q 决定为 5")


def verify_station_9_decoder_ffn() -> None:
    """15.7 第 9 站：H_dec=H2+F2，交出 5×4。"""
    h_dec = [[round4(H2[r][c] + F2[r][c]) for c in range(D_MODEL)] for r in range(5)]
    assert_tail_close(h_dec, H_DEC, "15.7 H_dec=H2+F2 全表（末位尾差）")
    assert_close(H_DEC[0], [1.3984, 0.4169, 1.1384, 1.0242], "15.7 H_dec 首行")
    assert_equal((len(H_DEC), len(H_DEC[0])), (5, D_MODEL), "15.7 H_dec 形状 5×4")


def verify_station_10_logits() -> None:
    """15.8 第 10 站：从 H_dec 复算 LN_final、H_out 与首行 logits。"""
    h_out, logits, _ = output_forward()
    assert_close([[round4(v) for v in row] for row in h_out], H_OUT,
                 "15.8 LN_final 后 H_out 全表")
    assert_equal(len(LOGITS_ROW1), V, "15.8 第 1 行 11 个 logits")
    assert_close([round4(v) for v in logits[0]], LOGITS_ROW1,
                 "15.8 第 1 行 logits 逐格")
    assert_equal(max(range(V), key=lambda j: logits[0][j]), 9,
                 "15.8 行内最大是 id=9 love")
    assert_close(round4(logits[0][8]), -0.1839, "15.8 正确词 id=8 I 的打分")
    assert_close(round4(logits[0][9]), 0.3526, "15.8 love 的打分")


def verify_probability_table() -> None:
    """对应 15.8 逐行 softmax 表：由 logits 复算，行和容差 1e-3。"""
    _, _, probs = output_forward()
    computed = [[round4(v) for v in row] for row in probs]
    assert_close(computed, PROB_TABLE, "15.8 由 logits 复算完整概率表")
    assert_equal(len(PROB_TABLE), 5, "15.8 概率表 5 行")
    assert_equal(len(PROB_TABLE[0]), V, "15.8 概率表 11 列")
    row_sums(PROB_TABLE, "15.8 行和")
    assert_close(PROB_TABLE[0][8], TARGET_PROBS[0], "15.8 第 1 位目标概率")
    assert_close(PROB_TABLE[1][9], TARGET_PROBS[1], "15.8 第 2 位目标概率")
    assert_close(PROB_TABLE[2][10], TARGET_PROBS[2], "15.8 第 3 位目标概率")
    assert_close(PROB_TABLE[3][7], TARGET_PROBS[3], "15.8 第 4 位目标概率")
    assert_close(PROB_TABLE[4][3], TARGET_PROBS[4], "15.8 第 5 位目标概率")


def verify_station_11_softmax_and_loss() -> None:
    """15.8 第 11 站：概率与 loss 的双口径（展示 2.5421 / 未舍入 2.5424）。"""
    verify_target_probs()
    verify_probability_table()
    verify_loss()
    picked = [PROB_TABLE[t][LABEL_IDS[t]] for t in range(5)]
    assert_close(picked, TARGET_PROBS, "15.8 按标签逐列取目标概率")
    assert_close(-sum(math.log(p) for p in TARGET_PROBS) / 5, LOSS_4DP,
                 "15.8 展示值口径 loss=2.5421")
    _, _, probs = output_forward()
    full_targets = [probs[t][LABEL_IDS[t]] for t in range(5)]
    full_loss = -sum(math.log(p) for p in full_targets) / 5
    assert_close(full_loss, LOSS_FULL, "15.8 未舍入口径 loss=2.5424")
    assert_close(-math.log(full_targets[0]), SINGLE_LOSS_FULL, "15.8 第 1 个位置未舍入单行 loss")
    assert_close(round(math.exp(full_loss), 2), PPL_2DP, "15.8 PPL=12.71")
    assert_close(round(math.exp(full_loss), 2) - V, 1.71, "15.8 PPL 比均匀基线 11 高 1.71")


def verify_station_12_backprop() -> None:
    """15.9 第 12 站：logits → H_out → 穿过 LN_final → H_dec，并求 E 梯度。"""
    h_out, _, probs = output_forward()
    grad = [[(probs[t][j] - (1 if j == LABEL_IDS[t] else 0)) / 5
             for j in range(V)] for t in range(5)]
    assert_close([round4(v) for v in grad[0]], GRAD_LOGITS_ROW1,
                 "15.9 第 1 行 ∂L/∂logits 逐格")
    assert_close(GRAD_LOGITS_ROW1[8], -0.1855, "15.9 正确词那格为负")
    assert_close(round4(sum(GRAD_LOGITS_ROW1)), 0.0000, "15.9 第 1 行梯度和为 0")

    grad_h_out = matmul(grad, E_ROWS)
    assert_close([round4(v) for v in grad_h_out[0]], GRAD_H_OUT_ROW1,
                 "15.9 第 1 行 ∂L/∂H_out")
    grad_h_dec = []
    for t in range(5):
        x = H_DEC[t]
        xhat = h_out[t]
        g = grad_h_out[t]
        mu = sum(x) / D_MODEL
        std = math.sqrt(sum((v - mu) ** 2 for v in x) / D_MODEL + 1e-5)
        gbar = sum(g) / D_MODEL
        gxbar = sum(g[k] * xhat[k] for k in range(D_MODEL)) / D_MODEL
        dx = [(g[k] - gbar - xhat[k] * gxbar) / std for k in range(D_MODEL)]
        grad_h_dec.append(dx)
        assert_close(sum(dx), 0.0, f"15.9 第 {t + 1} 行 LN 反向梯度和为 0")
        assert_close(sum(dx[k] * xhat[k] for k in range(D_MODEL)), 0.0,
                     f"15.9 第 {t + 1} 行 LN 反向梯度与 H_out 正交")
    assert_close([[round4(v) for v in row] for row in grad_h_dec], GRAD_H_DEC,
                 "15.9 穿过 LN_final 后 ∂L/∂H_dec 全表")

    gt = [[grad[t][j] for t in range(5)] for j in range(V)]
    de = matmul(gt, h_out)
    for key in (3, 7, 8):
        assert_tail_close([round4(v) for v in de[key]], GRAD_E_ROWS[key],
                          f"15.9 ∂L/∂E 第 {key} 行（只列了 3 行）")
    assert_equal(len(GRAD_E_ROWS), 3, "15.9 正文只给出 id=3/7/8 三行")


def fmt_matrix(matrix) -> str:
    return "[" + "; ".join("[" + ", ".join(f"{v:.4f}" for v in row) + "]" for row in matrix) + "]"


def show_all() -> None:
    print("=== 贯通篇逐站打印（第 1–12 站，含 LN_final）===")
    print(describe_baseline())
    print("\n[1] 分词与 id（15.2）")
    print("  源句:", SRC_IDS, [ID2TOKEN[i] for i in SRC_IDS])
    print("  解码器输入:", DEC_IN_IDS, [ID2TOKEN[i] for i in DEC_IN_IDS])
    print("  标签:", LABEL_IDS, [ID2TOKEN[i] for i in LABEL_IDS])
    print("[2] 嵌入+位置编码（15.2）")
    print("  X_src=", fmt_matrix(X_SRC))
    print("  X_tgt=", fmt_matrix(X_TGT))
    print("[3] 编码器 LN₁（15.3）U=", fmt_matrix(U_LN1))
    print("[4] 编码器自注意力（15.3）")
    print("  q(头1,行1)=", Q_HEAD1_ROW1, "（P0-2 订正，非 LN 输出）")
    print("  缩放分数=", ENC_SCALED_ROW1, " 权重=", ENC_ATTN_ROW1)
    print("  A=", fmt_matrix(A_ENC))
    print("[5] 残差（15.3）X1=", fmt_matrix(X1))
    print("[6] 编码器 FFN（15.4）V1=", fmt_matrix(V1_LN2),
          " z1(我,单元1)=", Z1_FIRST)
    print("  F1=", fmt_matrix(F1), " Y=", fmt_matrix(Y_ENC))
    print("[7] 解码器掩码自注意力（15.5）")
    print("  掩码后权重(第2行)=", MASK_W_ROW2)
    print("  M1=", fmt_matrix(M1), " H1=", fmt_matrix(H1))
    print("[8] 交叉注意力（15.6）")
    print("  缩放分数=", CROSS_SCALED_ROW1, " 权重=", CROSS_W_ROW1)
    print("  A2=", fmt_matrix(A2), " H2=", fmt_matrix(H2))
    print("[9] 解码器 FFN（15.7）F2=", fmt_matrix(F2))
    print("  H_dec=", fmt_matrix(H_DEC))
    print("[10] LN_final → 输出层打分（15.8；正文只列第 1 行 logits）")
    print("  H_out=", fmt_matrix(H_OUT))
    print("  logits[1]=", LOGITS_ROW1)
    print("[11] softmax 与交叉熵（15.8）")
    print("  5×11 概率表=", fmt_matrix(PROB_TABLE))
    for i, (label_id, p) in enumerate(zip(LABEL_IDS, TARGET_PROBS), 1):
        print(f"  第 {i} 位 {ID2TOKEN[label_id]:<9s} id={label_id:<2d} 目标概率={p:.4f}")
    print(f"  loss(展示值)={LOSS_4DP:.4f}  loss(未舍入)={LOSS_FULL:.4f}  PPL={PPL_2DP:.2f}")
    print(f"  第 1 个位置单行 loss(展示值)={-math.log(TARGET_PROBS[0]):.4f}  (未舍入)={SINGLE_LOSS_FULL:.4f}")
    print("[12] 反向第一段（15.9；嵌入侧未走完）")
    print("  ∂L/∂logits[1]=", GRAD_LOGITS_ROW1)
    print("  ∂L/∂H_out[1]=", GRAD_H_OUT_ROW1)
    print("  ∂L/∂H_dec（穿过 LN_final）=", fmt_matrix(GRAD_H_DEC))
    print("  ∂L/∂E（正文仅列 id=3/7/8 三行）:")
    for key, row in GRAD_E_ROWS.items():
        print(f"    id={key} {ID2TOKEN[key]:<5s} {row}")
    print("\n[覆盖边界] 正文未列完整 5×11 logits 表，脚本由 H_out 与 E 复算；嵌入查表侧回传梯度未展开。")


def main() -> None:
    parser = argparse.ArgumentParser(description="贯通篇逐格复算（含 LN_final 及其反向）")
    parser.add_argument("--show-all", action="store_true", help="逐站打印全部已实现数值")
    args = parser.parse_args()

    verify_station_1_ids()
    verify_station_2_embedding()
    verify_station_3_ln1()
    verify_station_4_encoder_attention()
    verify_station_5_residual()
    verify_station_6_encoder_ffn()
    verify_station_7_masked_attention()
    verify_station_8_cross_attention()
    verify_station_9_decoder_ffn()
    verify_station_10_logits()
    verify_probability_table()
    verify_station_11_softmax_and_loss()
    verify_station_12_backprop()
    print(f"15 章（贯通篇）：{_COUNT} 个断言通过（atol=1e-4）")
    if args.show_all:
        show_all()


if __name__ == "__main__":
    main()
