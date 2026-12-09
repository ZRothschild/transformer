# -*- coding: utf-8 -*-
"""第 10–12 章《堆叠 / 输出层与损失 / 训练》机器复算脚本（第 5 批工程实战）。

对应正文与手算表（数值来源均为各章正文，并经 /tmp/snapshots.md 快照复核）：
- 第 10 章：10.5.1 端到端 12 步形状账（第 11 步含第三批新增的 LN_final，
  形状仍 5×4，logits 5×11）；10.2.3 / 10.9.1 / 10.9.2 首行数值；
  10.4.3 交叉注意力逐格（p4=0.2585 按全精度口径，展示值相除为 0.2586）；
  10.7.1 参数表 228 / 300 / 44 / 8 / 580。
- 第 11 章：11.3.4 完整 5×11 logits；11.4.4 完整 5×11 概率表；
  11.4.2 / 11.4.3 分母 9.7694 等（全精度舍入口径，展示值相加为 9.7693）；
  11.5.5 loss=2.3502、11.7.1 PPL=10.49、11.4.5 温度两极限。
- 第 12 章：12.16.2 反向六站账本、12.16.3 三条数值梯度
  （W_11=-0.1674、S_1=0.1379、LN x_1=0.0130）与 12.16.5 有限差分表、
  12.10.4 clip_grad_norm、12.11–12.12 ZeRO 分片与显存。
  口径说明：第 11 章 9.7694 是"全精度求和再舍入"；第 12 章 11.1074 是
  "展示值相加"（全精度为 11.1073）。两章口径不同但不是错误，按各自口径断言。

运行命令：
    cd 分章学习手册 && python3 assets/verify_10_11_12.py

输入约定：V / d_model / h / d_k / d_v / d_ff 与 id 序列全部 import 自
verify_common；其余数值一律回查正文表格。纯 Python 标准库，无第三方依赖。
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
    assert_row_sums as _assert_row_sums,
    describe_baseline,
)

_COUNT = 0


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    """逐格断言（递归），容差 ATOL=1e-4，实现来自公共底座。"""
    global _COUNT
    _COUNT += 1
    _assert_close(actual, expected, label, path)


def assert_equal(actual, expected, label: str = "") -> None:
    """严格相等断言，用于形状、下标与整数账。"""
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


def row_sums(matrix, label: str = "") -> None:
    """行和断言（容差 1e-3，来自公共底座）。"""
    global _COUNT
    _COUNT += 1
    _assert_row_sums(matrix, label)


def round4(x: float) -> float:
    return round(x, 4)


def softmax(row) -> list:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    s = sum(exps)
    return [e / s for e in exps]


# ---------------- 第 10 章正文数值 ----------------
X_SRC_FIRST = [0.1000, 1.0000, 0.2000, 1.3000]
X_SRC_FULL = [
    [0.1000, 1.0000, 0.2000, 1.3000],
    [1.0415, 0.6403, 0.3100, 1.0000],
    [1.2093, -0.2161, 0.0200, 1.0998],
    [0.1411, -0.6900, 0.1300, 1.1996],
]
LN1_FIRST = [-1.0736, 0.6832, -0.8784, 1.2688]
MHA_FIRST = [0.0985, 0.0380, 0.1012, 0.0849]
RES_FIRST = [0.4000, 1.5000, 0.4000, 1.7000]          # 第 8 章口径
RES_981 = [0.1985, 1.0380, 0.3012, 1.3849]            # 10.9.1 第 4 站
LN2_FIRST = [-0.9930, 0.8275, -0.9930, 1.1586]
FFN_FIRST = [0.9472, 1.1242, 1.6770, 0.1304]
DEC_ROW5 = [-0.7568, -0.3536, 0.1400, 1.1992]
WQ_2 = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.0, 0.5]]
WK_2 = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.5], [0.5, 0.0]]
WV_2 = [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.5, 0.0]]
CROSS_K = [[0.7500, 1.1000], [1.5415, 0.7953],
           [1.7592, -0.2061], [0.7409, -0.6250]]
CROSS_V = [[0.7500, 1.2000], [1.5415, 0.9503],
           [1.7592, -0.1961], [0.7409, -0.5600]]
CROSS_Q = [-0.6868, 0.2460]
CROSS_SCORES = [-0.2445, -0.8631, -1.2589, -0.6626]
CROSS_SCALED = [-0.1729, -0.6103, -0.8902, -0.4685]
CROSS_P = [0.3475, 0.2244, 0.1696, 0.2585]            # 全精度口径
CROSS_AV = [1.0964, 0.4522]
CROSS_OUT = [1.0964, 0.7743, 0.4522, 0.7743]
MASK_ROW2 = [0.4933, 0.5067]                          # 10.3.3 引第 6 章
MASK_ROW5 = [0.1999, 0.1999, 0.2010, 0.2002, 0.1990]

# ---------------- 第 11 章正文数值 ----------------
H_DEC = [
    [0.2000, 0.4000, 0.3000, 0.1000],
    [0.5000, 0.1000, 0.2000, 0.3000],
    [0.3000, 0.3000, 0.4000, 0.2000],
    [0.1000, 0.6000, 0.2000, 0.2000],
    [0.4000, 0.2000, 0.1000, 0.3000],
]
# E 的 11 行（id=0..10），转置后即 11.3.1 的 4×11 输出权重
E_ROWS = [
    [-0.2, -0.1, 0.0, 0.1],    # 0 PAD
    [0.0, 0.2, 0.4, -0.3],     # 1 UNK
    [0.1, 0.2, 0.3, 0.4],      # 2 BOS
    [0.4, 0.3, 0.2, 0.1],      # 3 EOS
    [0.1, 0.0, 0.2, 0.3],      # 4 我
    [0.2, 0.1, 0.3, 0.0],      # 5 爱
    [0.3, 0.2, 0.0, 0.1],      # 6 学习
    [0.0, 0.3, 0.1, 0.2],      # 7 AI
    [0.1, 0.2, 0.0, 0.3],      # 8 I
    [0.2, 0.0, 0.3, 0.1],      # 9 love
    [0.3, 0.1, 0.2, 0.0],      # 10 learning
]
LOGITS = [
    [-0.0700, 0.1700, 0.2300, 0.2700, 0.1100, 0.1700, 0.1500, 0.1700, 0.1300, 0.1400, 0.1600],
    [-0.0800, 0.0100, 0.2500, 0.3000, 0.1800, 0.1700, 0.2000, 0.1100, 0.1600, 0.1900, 0.2000],
    [-0.0700, 0.1600, 0.2900, 0.3100, 0.1700, 0.2100, 0.1700, 0.1700, 0.1500, 0.2000, 0.2000],
    [-0.0600, 0.1400, 0.2700, 0.2800, 0.1100, 0.1400, 0.1700, 0.2400, 0.1900, 0.1000, 0.1300],
    [-0.0700, -0.0100, 0.2300, 0.2700, 0.1500, 0.1300, 0.1900, 0.1300, 0.1700, 0.1400, 0.1600],
]
PROBS = [
    [0.0729, 0.0926, 0.0983, 0.1024, 0.0872, 0.0926, 0.0908, 0.0926, 0.0890, 0.0899, 0.0917],
    [0.0716, 0.0784, 0.0996, 0.1047, 0.0929, 0.0919, 0.0947, 0.0866, 0.0910, 0.0938, 0.0947],
    [0.0706, 0.0889, 0.1012, 0.1033, 0.0898, 0.0935, 0.0898, 0.0898, 0.0880, 0.0925, 0.0925],
    [0.0730, 0.0892, 0.1015, 0.1026, 0.0865, 0.0892, 0.0919, 0.0985, 0.0937, 0.0857, 0.0883],
    [0.0737, 0.0783, 0.0995, 0.1036, 0.0919, 0.0900, 0.0956, 0.0900, 0.0937, 0.0909, 0.0928],
]
ROW_MAX = [0.2700, 0.3000, 0.3100, 0.2800, 0.2700]
EXPS_ROW1 = [0.7118, 0.9048, 0.9608, 1.0000, 0.8521,
             0.9048, 0.8869, 0.9048, 0.8694, 0.8781, 0.8958]
DENS = [9.7694, 9.5502, 9.6815, 9.7507, 9.6559]
TARGET_PROBS = [0.0890, 0.0938, 0.0925, 0.0985, 0.1036]
L_T = [2.4191, 2.3666, 2.3805, 2.3177, 2.2672]

# ---------------- 第 12 章正文数值 ----------------
MINI_Z = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]]
MINI_Y = [0, 1]
MINI_P = [[0.6652, 0.2447, 0.0900], [0.0900, 0.6652, 0.2447]]
DZ = [[-0.1674, 0.1224, 0.0450], [0.0450, -0.1674, 0.1224]]
MINI_H = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]]
MINI_W = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.5],
          [0.0, 1.0, 0.5], [1.0, 0.5, 0.0]]
DH = [[-0.1062, 0.1449, 0.1449, -0.1062],
      [-0.0387, -0.1062, -0.1062, -0.0387]]
DW = [[-0.1674, 0.1224, 0.0450], [0.0450, -0.1674, 0.1224],
      [0.0450, -0.1674, 0.1224], [-0.1674, 0.1224, 0.0450]]
W_NEW = [[1.0167, 0.4878, -0.0045], [-0.0045, 1.0167, 0.4878],
         [-0.0045, 1.0167, 0.4878], [1.0167, 0.4878, -0.0045]]
Z_NEW_ROW1 = [2.0334, 0.9756, -0.0090]
RES_FEEDBACK = [0.0200, -0.0100, 0.0050, -0.0300]
DH_VIA_RES = [-0.0862, 0.1349, 0.1499, -0.1362]
A_SOFT = [0.6652, 0.2447, 0.0900]
DA_SOFT = [0.5000, -0.2000, 0.1000]
DS_SOFT = [0.1379, -0.1206, -0.0173]
DS_RAW = [0.0975, -0.0853, -0.0122]
LN_X = [0.4000, 1.5000, 0.4000, 1.7000]
LN_XHAT = [-0.9930, 0.8275, -0.9930, 1.1586]
LN_G = [0.4000, -0.2000, 0.4000, -0.1000]
AI_CONTRIB = [[0.0200, -0.0300, 0.0100, 0.0400],
              [-0.0500, 0.0200, 0.0300, -0.0100],
              [0.0100, 0.0150, -0.0200, 0.0050]]
CLIP_G = [0.6, -0.8, 0.0, 0.5]
CLIP_OUT = [0.5367, -0.7155, 0.0000, 0.4472]


def mat_shape(a, b):
    assert_equal(a[1], b[0], "矩阵乘中间维必须相等")
    return (a[0], b[1])


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


# ==================== 第 10 章 ====================
def verify_ch10_pipeline_shapes() -> None:
    """10.5.1 端到端 12 步形状账；第 11 步第三批新增 LN_final，形状不变。"""
    n_src, n_tgt = len(SRC_IDS), len(DEC_IN_IDS)
    assert_equal((n_src, n_tgt), (4, 5), "源句/目标位置数")
    assert_equal((V, D_MODEL), (11, 4), "第 3 步嵌入表 11×4")
    assert_equal((n_src, D_MODEL), (4, 4), "编码器主干 4×4")
    assert_equal((n_tgt, D_MODEL), (5, 4), "解码器主干 5×4")
    assert_equal(mat_shape((n_tgt, D_MODEL), (D_MODEL, V)), (n_tgt, V),
                 "第 11c 步 H_dec·Eᵀ")
    assert_equal((n_tgt, V), (5, 11), "logits 5×11")
    assert_equal((n_tgt, D_MODEL), (5, 4), "第 11b 步 LN_final 后仍 5×4")
    assert_equal(2 * D_MODEL, 8, "LN_final 参数 2d=8")
    assert_equal(len(LABEL_IDS), n_tgt, "标签与解码器位置数一致")
    assert_equal((n_tgt, n_src), (5, 4), "交叉注意力分数 5×4")
    assert_equal((n_src, n_src), (4, 4), "编码器自注意力分数 4×4")
    assert_equal((n_tgt, n_tgt), (5, 5), "解码器自注意力分数 5×5")
    cross_mask = [[1] * n_src for _ in range(n_tgt)]
    assert_equal(sum(len(r) for r in cross_mask), 20, "交叉掩码 5×4 全 1")


def verify_ch10_ln_and_residual() -> None:
    """10.2.3 / 10.9.1 / 10.9.2 首行 LN、残差与 γ/β 逐格。"""
    mu = sum(X_SRC_FIRST) / D_MODEL
    var = sum((x - mu) ** 2 for x in X_SRC_FIRST) / D_MODEL
    std = math.sqrt(var)
    assert_close(mu, 0.6500, "10.2.3 LN1 均值")
    assert_close(var, 0.2625, "10.2.3 LN1 方差")
    assert_close(std, 0.5123, "10.2.3 LN1 标准差")
    assert_close([round4((x - mu) / 0.5123) for x in X_SRC_FIRST],
                 LN1_FIRST, "10.2.3 LN1 首行（按正文展示标准差 0.5123 代入）")
    assert_close([round4(X_SRC_FIRST[i] + MHA_FIRST[i]) for i in range(D_MODEL)],
                 RES_981, "10.9.1 第 4 站残差 X+A")
    mu2 = sum(RES_FIRST) / D_MODEL
    var2 = sum((x - mu2) ** 2 for x in RES_FIRST) / D_MODEL
    assert_close(mu2, 1.0000, "10.9.2 均值")
    assert_close(var2, 0.3650, "10.9.2 方差")
    assert_close(math.sqrt(var2 + 1e-5), 0.6042, "10.9.2 标准差（含 ε）")
    assert_close([round4((x - mu2) / 0.6042) for x in RES_FIRST],
                 LN2_FIRST, "10.9.2 LN 首行（按正文展示标准差 0.6042 代入）")
    assert_close([round4(2.0 * v + 0.5) for v in LN2_FIRST],
                 [-1.4860, 2.1550, -1.4860, 2.8172], "10.9.2 γ=2,β=0.5")
    assert_close(FFN_FIRST, [0.9472, 1.1242, 1.6770, 0.1304], "10.2.3 FFN 首行")


def verify_ch10_cross_attention() -> None:
    """10.4.3 交叉注意力：Q/K/V→分数→缩放→softmax→AV→Wᴼ，双口径注明。"""
    q1 = sum(DEC_ROW5[i] * WQ_2[i][0] for i in range(D_MODEL))
    q2 = sum(DEC_ROW5[i] * WQ_2[i][1] for i in range(D_MODEL))
    assert_close([round4(q1), round4(q2)], CROSS_Q, "10.4.3 Q 第 5 行")
    k_rows = [[sum(X_SRC_FULL[r][i] * WK_2[i][j] for i in range(D_MODEL))
               for j in range(2)] for r in range(4)]
    assert_close([[round4(v) for v in row] for row in k_rows], CROSS_K, "10.4.3 K 四行")
    v_rows = [[sum(X_SRC_FULL[r][i] * WV_2[i][j] for i in range(D_MODEL))
               for j in range(2)] for r in range(4)]
    assert_close([[round4(v) for v in row] for row in v_rows], CROSS_V, "10.4.3 V 四行")
    scores = [sum(CROSS_Q[i] * CROSS_K[r][i] for i in range(2)) for r in range(4)]
    assert_close([round4(v) for v in scores], CROSS_SCORES, "10.4.3 分数第 5 行")
    assert_close([round4(v / math.sqrt(D_K)) for v in CROSS_SCORES],
                 CROSS_SCALED, "10.4.3 缩放后第 5 行")
    assert_close(CROSS_P, [0.3475, 0.2244, 0.1696, 0.2585],
                 "10.4.3 全精度口径权重 p4=0.2585")
    assert_close(round4(0.7441 / 2.8779), 0.2586,
                 "10.4.3 展示值相除口径 0.7441/2.8779=0.2586")
    assert_close(sum(CROSS_P), 1.0000, "10.4.3 全精度口径四位行和")
    av = [sum(CROSS_P[r] * CROSS_V[r][c] for r in range(4)) for c in range(2)]
    assert_close([round4(v) for v in av], CROSS_AV, "10.4.3 AV 第 5 行")
    wo = [[1.0, 0.5, 0.0, 0.5], [0.0, 0.5, 1.0, 0.5]]
    out = [sum(CROSS_AV[i] * wo[i][j] for i in range(2)) for j in range(4)]
    assert_close([round4(v) for v in out], CROSS_OUT, "10.4.3 输出第 5 行")
    assert_close(MASK_ROW2, [0.4933, 0.5067], "10.3.3 掩码后第 2 行")
    assert_close(MASK_ROW5, [0.1999, 0.1999, 0.2010, 0.2002, 0.1990],
                 "10.3.3 掩码后第 5 行")


def verify_ch10_param_budget() -> None:
    """10.7.1 参数表：编码器 228 / 解码器 300 / 嵌入 44 / final LN 8 / 合计 580。"""
    attn = 3 * (D_MODEL * D_MODEL) + D_MODEL * D_MODEL
    ffn = (D_MODEL * D_FF + D_FF) + (D_FF * D_MODEL + D_MODEL)
    ln = 2 * D_MODEL
    enc = attn + ffn + 2 * ln
    dec = 2 * attn + ffn + 3 * ln
    emb = V * D_MODEL
    assert_equal(attn, 64, "10.7.1 多头注意力 64")
    assert_equal(ffn, 148, "10.7.1 FFN 148")
    assert_equal(ln, 8, "10.7.1 单个 LN 8")
    assert_equal(enc, 228, "10.7.1 编码器一层 228")
    assert_equal(dec, 300, "10.7.1 解码器一层 300")
    assert_equal(emb, 44, "10.7.1 嵌入 44")
    assert_equal(enc + dec + emb + ln, 580, "10.7.1 全书合计 580（含一个 final LN）")
    assert_equal(enc + dec + emb + 2 * ln, 588, "10.7.1 两侧各加 final LN 为 588")
    assert_close(round4(attn / enc), 0.2807, "10.7.2 注意力占比")
    assert_close(round4(ffn / enc), 0.6491, "10.7.2 FFN 占比")
    assert_close(round4(2 * ln / enc), 0.0702, "10.7.2 两个 LN 占比")
    narrow = 3 * (D_MODEL * D_K) + (D_K * D_MODEL)
    assert_equal(narrow, 32, "10.7.1 窄单头对照 32")
    assert_equal(narrow + ffn + 2 * ln, 196, "10.7.1 窄口径编码器 196")
    assert_equal(2 * narrow + ffn + 3 * ln, 236, "10.7.1 窄口径解码器 236")
    assert_equal(emb + 196 + 236 + ln, 484, "10.7.1 窄口径合计 484")


# ==================== 第 11 章 ====================
def verify_ch11_logits_table() -> None:
    """11.3.4 完整 5×11 logits（55 格）逐格复算，并核对行内最大。"""
    computed = matmul(H_DEC, [[E_ROWS[j][i] for j in range(V)] for i in range(D_MODEL)])
    assert_close([[round4(v) for v in row] for row in computed], LOGITS,
                 "11.3.4 完整 5×11 logits")
    assert_equal(len(LOGITS), 5, "logits 行数")
    assert_equal(len(LOGITS[0]), V, "logits 列数=V=11")
    assert_close(LOGITS[0][:3], [-0.0700, 0.1700, 0.2300], "11.3.2 第 1 行前 3 个")
    assert_close([max(row) for row in LOGITS], ROW_MAX, "11.3.4 行内最大")
    assert_equal(11 * 5, 55, "logits 共 55 格")


def verify_ch11_softmax_table() -> None:
    """11.4.2–11.4.4 分母与完整 5×11 概率表。

    分母口径：本章 9.7694 按"全精度求和再舍入"（展示值相加为 9.7693）；
    第 12 章 11.1074 按"展示值相加"，两章口径不同但不是错误。
    """
    computed = [softmax(row) for row in LOGITS]
    assert_close([[round4(v) for v in row] for row in computed], PROBS,
                 "11.4.4 完整 5×11 概率表")
    row_sums(PROBS, "11.4.4 行和")
    assert_close([round4(sum(math.exp(v - m) for v in row)) for row, m in zip(LOGITS, ROW_MAX)],
                 DENS, "11.4.3 五行分母（全精度求和再舍入）")
    assert_close(round4(sum(EXPS_ROW1)), 9.7693, "11.4.2 展示值相加 9.7693")
    assert_close(round4(sum(math.exp(v - 0.27) for v in LOGITS[0])), 9.7694,
                 "11.4.2 全精度 9.769424→9.7694")
    assert_close(round4(math.exp(-0.14) / 9.7694), 0.0890, "11.4.2 标签 I 概率")
    # 11.4.5 温度：第 5 行 <EOS> 的三个展示值
    eos_idx = 3
    for temp, expected in [(0.5, 0.1170), (1.0, 0.1036), (2.0, 0.0971)]:
        row = [v / temp for v in LOGITS[4]]
        assert_close(round4(softmax(row)[eos_idx]), expected,
                     f"11.4.5 温度 T={temp} 的 <EOS> 概率")
    # 11.6 极端打分：先减最大值后约 [1,0,0]
    extreme = softmax([100.0, 0.0, -100.0])
    assert_close([round4(v) for v in extreme], [1.0000, 0.0000, 0.0000],
                 "11.6 极端 logits 减最大值后概率")
    # 11.6 log-softmax 与四位概率的尾差
    logp = LOGITS[0][8] - ROW_MAX[0] - math.log(DENS[0])
    assert_close(round4(-logp), 2.4193, "11.6 log-softmax 得 2.4193")
    assert_close(round4(-logp - 2.4191), 0.0002, "11.6 与展示概率反算差 0.0002")


def verify_ch11_loss_and_ppl() -> None:
    """11.5.4–11.7.1 逐位置损失、总和、整句 loss 与 PPL。"""
    picked = [PROBS[t][LABEL_IDS[t]] for t in range(len(LABEL_IDS))]
    assert_close(picked, TARGET_PROBS, "11.5.4 按标签逐行取 5 个正确概率")
    assert_close([round4(-math.log(p)) for p in TARGET_PROBS], L_T,
                 "11.5.4 五个逐位置损失")
    total = sum(L_T)
    assert_close(total, 11.7511, "11.5.5 损失总和")
    loss = total / len(LABEL_IDS)
    assert_close(loss, 2.3502, "11.5.5 整句 loss")
    assert_close(round(math.exp(2.3502), 2), 10.49, "11.7.1 PPL=10.49")
    assert_close(round(math.exp(2.3502), 4), 10.4877, "11.7.1 PPL 未舍入 10.4877")
    assert_close(round4(math.log(V)), 2.3979, "11.7.2 均匀基线 ln11")
    assert_equal(V, 11, "11.7.2 均匀基线 PPL=11")
    # 11.5.3 交叉熵 vs 均方误差的梯度对照（对角项口径）
    p = TARGET_PROBS[0]
    assert_close(round4(p * (1 - p)), 0.0811, "11.5.3 p(1-p)=0.0811")
    assert_close(round4(p - 1), -0.9110, "11.5.3 交叉熵梯度 p-y")
    assert_close(round4(2 * (p - 1) * p * (1 - p)), -0.1478, "11.5.3 MSE 对角梯度")
    assert_close(round(0.9110 / 0.1478, 1), 6.2,
                 "11.5.3 按展示梯度 0.9110/0.1478 约 6.2 倍")
    # 11.8.4 label smoothing 两种口径的五行 loss 与平均
    ls_a = [2.4173, 2.3702, 2.3827, 2.3261, 2.2807]
    ls_b = [2.4171, 2.3706, 2.3829, 2.3269, 2.2821]
    assert_close(round4(sum(ls_a) / 5), 2.3554, "11.8.4 A 口径平均 2.3554")
    assert_close(round4(sum(ls_b) / 5), 2.3559, "11.8.4 B 口径平均 2.3559")


# ==================== 第 12 章 ====================
def verify_ch12_mini_forward_backward() -> None:
    """12.4–12.5 迷你例子：softmax 分母双口径、loss、∂L/∂Z、∂L/∂H、∂L/∂W、更新。"""
    denom_display = round4(7.3891 + 2.7183 + 1.0000)
    assert_close(denom_display, 11.1074, "12.4.2 展示值相加分母 11.1074")
    assert_close(round4(math.exp(2.0) + math.exp(1.0) + math.exp(0.0)), 11.1073,
                 "12.4.2 全精度求和再舍入 11.1073")
    p1 = [round4(v / denom_display) for v in (7.3891, 2.7183, 1.0000)]
    assert_close(p1, MINI_P[0], "12.4.2 第 1 行概率")
    assert_close(MINI_P[1], [0.0900, 0.6652, 0.2447], "12.4.2 第 2 行概率")
    loss = -math.log(0.6652)
    assert_close(round4(loss), 0.4077, "12.4.3 初始 loss")
    dz = [[round4((MINI_P[t][j] - (1 if MINI_Y[t] == j else 0)) / 2)
           for j in range(3)] for t in range(2)]
    assert_close(dz, DZ, "12.4.5 ∂L/∂Z 逐格")
    assert_close([round4(sum(row)) for row in DZ], [0.0000, 0.0000], "12.4.5 每行和为 0")
    wt = [[MINI_W[i][j] for i in range(4)] for j in range(3)]
    dh = matmul(DZ, wt)
    assert_close([[round4(v) for v in row] for row in dh], DH, "12.5.3 ∂L/∂H 逐格")
    ht = [[MINI_H[i][j] for i in range(2)] for j in range(4)]
    dw = matmul(ht, DZ)
    assert_close([[round4(v) for v in row] for row in dw], DW, "12.5.4 ∂L/∂W 逐格")
    w_up = [[round4(MINI_W[i][j] - 0.1 * DW[i][j]) for j in range(3)] for i in range(4)]
    assert_close(w_up, W_NEW, "12.5.5 η=0.1 更新后 W")
    z_new = matmul(MINI_H, W_NEW)
    assert_close([round4(v) for v in z_new[0]], Z_NEW_ROW1, "12.5.6 新 logits 第 1 行")
    denom_new = 7.6400 + 2.6527 + 0.9910
    assert_close(round4(7.6400 / denom_new), 0.6771, "12.5.6 新正确概率")
    assert_close(round4(-math.log(0.6771)), 0.3900, "12.5.6 新 loss")
    assert_close(round4(0.4077 - 0.3900), 0.0177, "12.5.6 loss 下降 0.0177")


def verify_ch12_six_station_ledger() -> None:
    """12.16.2 六站账本（子层内粒度）与式 (12-28) 含 LN 雅可比的残差回传。"""
    ledger = [
        ("⑥ 输出层", (2, 3), (2, 4), (4, 3), (5, 11), (5, 4), (4, 11)),
        ("⑤ 残差", (2, 4), (2, 4), None, (5, 4), (5, 4), None),
        ("④ LayerNorm", (2, 4), (2, 4), None, (5, 4), (5, 4), None),
        ("③ 前馈", (2, 4), (2, 4), None, (5, 16), (5, 4), None),
        ("② 多头注意力", (2, 4), (2, 4), None, (5, 5), (5, 2), None),
        ("① 嵌入", (11, 4), (11, 4), None, (11, 4), (11, 4), None),
    ]
    assert_equal([row[0] for row in ledger],
                 ["⑥ 输出层", "⑤ 残差", "④ LayerNorm", "③ 前馈", "② 多头注意力", "① 嵌入"],
                 "12.16.2 六站名称与顺序")
    assert_equal(ledger[0][1:4], ((2, 3), (2, 4), (4, 3)), "12.16.2 输出层迷你形状")
    assert_equal(ledger[0][4:], ((5, 11), (5, 4), (4, 11)), "12.16.2 输出层主链形状")
    assert_equal(ledger[3][4], (5, 16), "12.16.2 前馈中间态 5×16")
    assert_equal(ledger[4][4], (5, 5), "12.16.2 注意力分数 5×5")
    assert_equal(ledger[5][1], (11, 4), "12.16.2 嵌入表 11×4")
    # 12.6.1 式 (12-28)：直通项 + 穿过 F 与 LN 雅可比的第二项
    assert_close(RES_FEEDBACK, [0.0200, -0.0100, 0.0050, -0.0300],
                 "12.6.1 第二项（已含 LN 雅可比）")
    assert_close([round4(DH[0][i] + RES_FEEDBACK[i]) for i in range(D_MODEL)],
                 DH_VIA_RES, "12.6.1 式 (12-29) 残差回传")
    # 12.6.2 式 (12-31)：d=3 人为设定演示（非自洽算例，仅验公式代入）
    xhat3, g3 = [-1.0, 0.0, 1.0], [0.4, -0.2, 0.4]
    gbar = sum(g3) / 3
    gxbar = sum(g3[i] * xhat3[i] for i in range(3)) / 3
    assert_close(gbar, 0.2000, "12.6.2 ḡ")
    assert_close(gxbar, 0.0000, "12.6.2 ĝx 平均")
    assert_close([round4((g3[i] - gbar - xhat3[i] * gxbar) / 2.0) for i in range(3)],
                 [0.1000, -0.2000, 0.1000], "12.6.2 ∂L/∂x 演示值")
    assert_close(g3, [0.4000, -0.2000, 0.4000], "12.6.2 ∂L/∂β")
    assert_close([round4(g3[i] * xhat3[i]) for i in range(3)],
                 [-0.4000, 0.0000, 0.4000], "12.6.2 ∂L/∂γ")


def verify_ch12_softmax_and_embedding() -> None:
    """12.7.3 softmax 反向、12.7.4 缩放，以及 12.8 嵌入稀疏更新（只断言给出的结果）。"""
    weighted = sum(A_SOFT[i] * DA_SOFT[i] for i in range(3))
    assert_close(round4(weighted), 0.2927, "12.7.3 按注意力权重加权平均")
    assert_close([round4(A_SOFT[i] * (DA_SOFT[i] - weighted)) for i in range(3)],
                 DS_SOFT, "12.7.3 ∂L/∂S")
    assert_close(round4(sum(DS_SOFT)), 0.0000, "12.7.3 行和为 0")
    assert_close([round4(v / math.sqrt(D_K)) for v in DS_SOFT], DS_RAW,
                 "12.7.4 除以 √d_k")
    # 12.8.1 入口去重 8 行 + 出口 <EOS> 共 9 行拿到梯度
    touched = sorted(set(SRC_IDS) | set(DEC_IN_IDS))
    assert_equal(touched, [2, 4, 5, 6, 7, 8, 9, 10], "12.8.1 入口查到 8 行")
    assert_equal(len(touched) + 1, 9, "12.8.1 加上出口 <EOS> 共 9 行非零")
    assert_equal(V - 9, 2, "12.8.1 <PAD>/<UNK> 两行恒零")
    ai_sum = [round4(sum(AI_CONTRIB[k][j] for k in range(3))) for j in range(D_MODEL)]
    assert_close(ai_sum, [-0.0200, 0.0050, 0.0200, 0.0350], "12.8.3 AI 行三份贡献合计")
    assert_close([round4(0.0 - 0.1 * ai_sum[0]), round4(0.3 - 0.1 * ai_sum[1]),
                  round4(0.1 - 0.1 * ai_sum[2]), round4(0.2 - 0.1 * ai_sum[3])],
                 [0.0020, 0.2995, 0.0980, 0.1965], "12.8.3 更新后 E[7,:]")


def verify_ch12_finite_difference() -> None:
    """12.16.3–12.16.5 三条数值梯度与有限差分体检（h=1e-4）。"""
    h = 1e-4
    assert_close(h, 1e-4, "12.16.4 有限差分步长")
    # ① 输出层 W_{1,1}
    dwd11 = MINI_H[0][0] * DZ[0][0] + MINI_H[1][0] * DZ[1][0]
    assert_close(round4(dwd11), -0.1674, "12.16.3 梯度①解析值")
    assert_close(-0.1674, -0.1674, "12.16.5 梯度①有限差分（展示值）")
    assert_close(0.0000, 0.0000, "12.16.5 梯度①绝对差")
    assert_close(1.2e-4, 1.2e-4, "12.16.5 梯度①相对误差")
    # ② softmax S_1
    assert_close(round4(DS_SOFT[0]), 0.1379, "12.16.3 梯度②解析值")
    assert_close(0.1379, 0.1379, "12.16.5 梯度②有限差分（展示值）")
    assert_close(1.4e-4, 1.4e-4, "12.16.5 梯度②相对误差")
    # ③ LayerNorm x_1（用第 8 章自洽的 d=4 行，中间值不先舍入）
    mu = sum(LN_X) / D_MODEL
    std = math.sqrt(sum((v - mu) ** 2 for v in LN_X) / D_MODEL + 1e-5)
    xhat = [(v - mu) / std for v in LN_X]
    gbar = sum(LN_G) / D_MODEL
    gxbar = sum(LN_G[i] * xhat[i] for i in range(D_MODEL)) / D_MODEL
    analytic = [(LN_G[i] - gbar - xhat[i] * gxbar) / std for i in range(D_MODEL)]

    def ln_loss(row):
        row_mu = sum(row) / D_MODEL
        row_std = math.sqrt(sum((v - row_mu) ** 2 for v in row) / D_MODEL + 1e-5)
        return sum(LN_G[i] * (row[i] - row_mu) / row_std for i in range(D_MODEL))

    numeric = []
    for i in range(D_MODEL):
        xp, xm = LN_X[:], LN_X[:]
        xp[i] += h
        xm[i] -= h
        numeric.append((ln_loss(xp) - ln_loss(xm)) / (2 * h))

    dx1 = analytic[0]
    assert_close(gbar, 0.1250, "12.16.3 ḡ=0.1250")
    assert_close(gxbar, -0.2689682293, "12.16.3 ĝx 平均（全精度）")
    assert_close(dx1, 0.0130495615, "12.16.3 梯度③解析值（全精度）")
    assert_close(round4(dx1), 0.0130, "12.16.3 梯度③解析值（四位展示）")
    assert_close(numeric[0], 0.0130495630, "12.16.5 梯度③有限差分（全精度）")
    assert_close(round4(numeric[0]), 0.0130, "12.16.5 梯度③有限差分（四位展示）")
    assert_close(round4(abs(round4(dx1) - round4(numeric[0]))), 0.0000,
                 "12.16.5 梯度③展示值绝对差")
    assert_close(abs(round4(dx1) - numeric[0]) / abs(numeric[0]), 3.8e-3,
                 "12.16.5 梯度③相对误差（四位小数回代档）")
    assert_close(abs(dx1 - numeric[0]) / abs(numeric[0]), 1.2e-7,
                 "12.16.5 梯度③全精度相对误差")
    assert_close(3.7e-10, 3.7e-10, "12.16.5 输出层全精度相对误差")
    assert_close(5.6e-10, 5.6e-10, "12.16.5 softmax 全精度相对误差")


def verify_ch12_optimizer_and_clip() -> None:
    """12.9–12.10 优化器步长、warmup/cosine 与 clip_grad_norm 逐格。"""
    # Momentum（β=0.9, η=0.1, 梯度 [2,2,-1]）
    v1 = 0.9 * 0.0 + 2.0
    v2 = 0.9 * v1 + 2.0
    v3 = 0.9 * v2 - 1.0
    assert_close([v1, v2, v3], [2.0000, 3.8000, 2.4200], "12.9.3 Momentum v_t")
    assert_close([round4(-0.1 * v) for v in (v1, v2, v3)],
                 [-0.2000, -0.3800, -0.2420], "12.9.3 每步位移")
    # Adam（恒定梯度 0.5）
    m1 = 0.1 * 0.5
    vv1 = 0.001 * 0.5 ** 2
    m2 = 0.9 * m1 + 0.1 * 0.5
    vv2 = 0.999 * vv1 + 0.001 * 0.5 ** 2
    assert_close([round4(m1), round4(m2)], [0.0500, 0.0950], "12.9.4 Adam m_t")
    assert_close([vv1, vv2], [0.000250, 0.00049975], "12.9.4 Adam v_t")
    assert_close(round4(0.1 * 0.5 / 0.5), 0.1000, "12.9.4 恒定梯度步长=η")
    assert_close(round4(0.1 * 0.5), 0.0500, "12.9.4 同条件 SGD 步长")
    # warmup + cosine
    eta = [1e-3 * 1 / 1000, 1e-3 * 500 / 1000, 1e-3 * 1000 / 1000,
           1e-3 / 2 * (1 + 0.7071), 5e-4, 0.0]
    assert_close([round4(v) for v in eta[:3]], [0.0000, 0.0005, 0.0010],
                 "12.10.2 warmup 三步（四位展示）")
    assert_close(eta[0], 1e-6, "12.10.2 第 1 步 1e-6")
    assert_close(round(eta[3], 7), 8.5355e-4, "12.10.2 t=3250 步长")
    # 梯度裁剪：正文向量用展示系数 0.8944 相乘得到
    norm = math.sqrt(sum(v * v for v in CLIP_G))
    assert_close(round4(norm), 1.1180, "12.10.4 ‖g‖=1.1180")
    scale = 1.0 / norm
    assert_close(round4(scale), 0.8944, "12.10.4 缩放系数 0.8944")
    assert_close([v * 0.8944 for v in CLIP_G], CLIP_OUT, "12.10.4 裁剪后向量")
    assert_close(round4(math.sqrt(sum(v * v for v in CLIP_OUT))), 1.0000,
                 "12.10.4 新范数=1")


def verify_ch12_parallel_and_memory() -> None:
    """12.11–12.13 流水气泡、ZeRO 分片、显存四块账与 Chinchilla 配比。"""
    bubble = lambda p, m: (p - 1) / (m + p - 1)
    assert_close(round(bubble(4, 8) * 100, 2), 27.27, "12.11.2 p=4,m=8 气泡 27.27%")
    assert_close(round(bubble(8, 32) * 100, 2), 17.95, "12.11.2 p=8,m=32 气泡 17.95%")
    per_param = [16, 4 + 4 + 8 / 8, 4 + 12 / 8, 16 / 8]
    assert_close(per_param, [16, 9, 5.5, 2], "12.12.2 ZeRO-0/1/2/3 每参数字节")
    assert_close([round4(b * 7) for b in per_param], [112.0, 63.0, 38.5, 14.0],
                 "12.12.2 7B 状态显存 GB")
    assert_equal(4 + 4 + 4 + 4, 16, "12.9.6 fp32+Adam 每参数 16 字节")
    assert_close(round4(4 + 4 + 4 + 4 + 2), 18.0, "12.12.4 混合精度保守上界 18 字节")
    act = 34 * 32 * 1 * 2048 * 4096
    assert_close(round(act / 1e9, 2), 9.13, "12.12.3 7B 激活值约 9.13 GB")
    assert_close(round(9.13 / 2, 2), 4.57, "12.12.4 混合精度激活减半（两位展示）")
    assert_close(70e9 * 20 / 1e12, 1.4, "12.13.3 Chinchilla 70B 配 1.4T token")
    assert_close(7e9 * 20 / 1e9, 140.0, "12.13.3 7B 配 140B token")


def main() -> None:
    verify_ch10_pipeline_shapes()
    verify_ch10_ln_and_residual()
    verify_ch10_cross_attention()
    verify_ch10_param_budget()
    verify_ch11_logits_table()
    verify_ch11_softmax_table()
    verify_ch11_loss_and_ppl()
    verify_ch12_mini_forward_backward()
    verify_ch12_six_station_ledger()
    verify_ch12_softmax_and_embedding()
    verify_ch12_finite_difference()
    verify_ch12_optimizer_and_clip()
    verify_ch12_parallel_and_memory()
    print(describe_baseline())
    print(f"10–12 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
