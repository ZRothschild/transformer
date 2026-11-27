# -*- coding: utf-8 -*-
"""第 9 章《前馈网络与 MoE》机器复算脚本（第 5 批工程实战）。

对应正文与手算表（数值来源均为 09_前馈网络与MoE.md，并经 /tmp/snapshots.md 快照复核）：
- 9.4.1–9.4.4：输入行"我"[0.0000, 1.3416, 0.4472, 0.8944]，W1(4×16) 与
  b1(16) 逐单元代入，16 个 z 逐格；其中恰 4 个负数（单元 3、8、12、14）。
- 9.3.1–9.3.4 / 9.4.5：ReLU 后 h 中恰 4 个 0（逐格断言）；SwiGLU 的
  8/3 d 参数账；第一批修订版 GELU 门控 g=0.5(1+tanh)∈(0,1)，注意取值
  在 (0,1) 的是含 0.5 的整个 g，裸括号 1+tanh∈(0,2)。
- 9.4.6：16→4 降维加偏置，输出"我"行 [0.9472, 1.1242, 1.6770, 0.1304] 逐格。
- 9.5 / 9.6.6：148 / 64 / 44 参数账、148/212=0.6981；MoE 608 / 312
  （51.3%）以及 Wg 的 16 个路由参数。
- 9.6.3（第一批修订版双口径）：未舍入指数值得 g1=0.5557/g2=0.4443，
  展示值 0.4035/0.7262 相除得 0.5556/0.4444；正文 y 采用前者，
  [0.6641, 1.3001, 1.3673, 0.2680]，两个口径分别断言。
- 9.6.4–9.6.5（第一批修正版基准）：均衡时 N∑f_iP_i=1.0、裸括号
  ∑f_iP_i=0.25（不是旧的"括号=1"）；偏载例 0.3125→1.25→0.0125；
  γ=1 容量 C=2，专家 1 收 4 个配对，丢弃 2 个。
  9.6.3 口径说明按第三批修订版：在 docstring 与 verify_moe_routing 中注明。

运行命令：
    cd 分章学习手册 && python3 assets/verify_09.py

输入约定：V / d_model / h / d_k / d_v / d_ff 与 id 序列全部 import 自
verify_common；权重、偏置、路由表均取自正文表格。纯 Python 标准库。
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP

from verify_common import (
    D_FF,
    D_K,
    D_MODEL,
    H,
    V,
    SRC_IDS,
    assert_close as _assert_close,
    describe_baseline,
)

_COUNT = 0


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    """逐格断言（递归），容差 ATOL=1e-4，来自公共底座。"""
    global _COUNT
    _COUNT += 1
    _assert_close(actual, expected, label, path)


def assert_equal(actual, expected, label: str = "") -> None:
    """严格相等断言，用于形状/下标/布尔判据。"""
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


def round4(x):
    """正文展示口径的四舍五入（ROUND_HALF_UP，避免 ties-to-even）。"""
    return float(Decimal(str(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


# 9.4.1：四行教学输入（每行平方和 2.7999）
X_INPUT = [
    [0.0000, 1.3416, 0.4472, 0.8944],   # 我
    [0.8944, -0.4472, 1.3416, 0.0000],  # 爱
    [-0.4472, 0.8944, 0.0000, 1.3416],  # 学习
    [1.3416, 0.0000, -0.8944, 0.4472],  # AI
]

# 9.4.2：W1 按单元横排，每项 = (w1,w2,w3,w4,b1,j)
W1_UNITS = [
    (0.0, 0.5, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.5, 0.0, 0.0),
    (0.0, -1.0, 0.0, 0.5, 0.5),
    (1.0, 0.0, 0.5, 0.5, -0.5),
    (0.0, 0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0, 0.0),
    (-0.5, 0.5, 0.0, 1.0, 0.0),
    (1.0, -0.5, 0.0, 0.0, 0.0),
    (0.0, 0.5, 0.5, 0.5, 0.0),
    (0.0, -0.5, 0.5, 1.0, 0.0),
    (1.0, 1.0, -0.5, 0.0, -1.0),
    (0.0, 0.0, 0.0, -1.0, 0.0),
    (0.5, 0.0, 0.0, 1.0, -0.5),
    (0.0, 1.0, 1.0, 0.0, -2.0),
    (1.0, 1.0, 1.0, 1.0, 0.0),
    (0.0, 0.5, 1.0, 0.5, 0.0),
]
Z_EXPECTED = [0.6708, 1.5652, -0.3944, 0.1708, 0.4472, 0.8944, 1.5652,
              -0.6708, 1.3416, 0.4472, 0.1180, -0.8944, 0.3944, -0.2112,
              2.6832, 1.5652]
NEGATIVE_UNITS = [3, 8, 12, 14]          # 9.4.5
H_EXPECTED = [0.6708, 1.5652, 0.0000, 0.1708, 0.4472, 0.8944, 1.5652,
              0.0000, 1.3416, 0.4472, 0.1180, 0.0000, 0.3944, 0.0000,
              2.6832, 1.5652]

# 9.4.6：W2 只列非零项 (单元下标 0-based, 权重)，没列到的视为 0
W2_NONZERO = [
    [(0, 0.5), (1, 0.5), (8, 0.5), (14, -0.5)],   # 第 1 维，b2=0.5
    [(1, 0.5), (14, 0.5)],                        # 第 2 维，b2=-1.0
    [(4, 1.0), (5, 0.5), (15, 0.5)],              # 第 3 维，b2=0.0
    [(3, 1.0), (9, 1.0), (10, 1.0), (12, 1.0)],   # 第 4 维，b2=-1.0
]
B2 = [0.5, -1.0, 0.0, -1.0]
Y_EXPECTED = [0.9472, 1.1242, 1.6770, 0.1304]

# 9.6：MoE 教学设定
W_G = [
    [0.0, 0.0, 0.0, 0.0],
    [0.5, 0.5, -0.5, 0.0],
    [0.0, 0.5, 0.0, 1.0],
    [0.5, 0.0, 0.0, 0.0],
]
N_EXP = 4                                 # 9.6.3：4 专家（本章教学设定）
TOP_K = 2                                 # 9.6.3：top-2
ALPHA = 0.01                              # 9.6.4：辅助损失系数
S_EXPECTED = [1.1180, 0.8944, -0.6708, 0.4472]
P_EXPECTED = [0.4035, 0.3227, 0.0675, 0.2063]
E2_OUTPUT = [0.3100, 1.5200, 0.9800, 0.4400]   # 专家 2 教学设定输出
G_FULL_EXPECTED = [0.5557, 0.4443]        # 未舍入指数口径（正文 y 用这一组）
G_DISP_EXPECTED = [0.5556, 0.4444]        # 展示概率相除口径
Y_MOE_EXPECTED = [0.6641, 1.3001, 1.3673, 0.2680]


def gelu(z):
    """式 (9-6)：GELU tanh 近似（全精度计算，末位按四位展示断言）。"""
    return 0.5 * z * (1 + math.tanh(math.sqrt(2 / math.pi)
                                    * (z + 0.044715 * z ** 3)))


def gelu_gate(z):
    """第一批修订版口径：g=0.5(1+tanh)∈(0,1)，裸括号 ∈(0,2)。"""
    inner = math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3)
    return 0.5 * (1 + math.tanh(inner)), 1 + math.tanh(inner)


def softmax_shifted(scores):
    """softmax 一律先减本行最大值（与全书复算脚本一致）。"""
    m = max(scores)
    e = [math.exp(t - m) for t in scores]
    return [t / sum(e) for t in e]


def verify_ffn_input_and_upsample() -> None:
    """9.4.1–9.4.4：输入行与 16 个 z 逐格；4 个负数；换行的 z15。"""
    assert_close(X_INPUT[0], [0.0000, 1.3416, 0.4472, 0.8944], "9.4.1 '我'行输入")
    assert_close([len(row) for row in X_INPUT], [D_MODEL] * D_MODEL,
                 "9.4.1 输入 4×4 列数均为 d_model=4")
    assert_close([round4(sum(round4(t * t) for t in row)) for row in X_INPUT],
                 [2.7999] * 4, "9.4.1 每行平方和：1.7999+0.2000+0.8000=2.7999")

    z = [round4(sum(x * w for x, w in zip(X_INPUT[0], unit[:4])) + unit[4])
         for unit in W1_UNITS]
    assert_close(z, Z_EXPECTED, "9.4.3–9.4.4 升维后 16 个 z 逐格")
    assert_close(z[:4], [0.6708, 1.5652, -0.3944, 0.1708], "9.4.3 z1~z4 快照")
    negative_idx = [i + 1 for i, v in enumerate(z) if v < 0]
    assert_equal(negative_idx, NEGATIVE_UNITS, "9.4.5 四个负数落在单元 3/8/12/14")
    assert_close([z[i - 1] for i in NEGATIVE_UNITS],
                 [-0.3944, -0.6708, -0.8944, -0.2112], "9.4.5 四个负 z 逐格")
    assert_close(round4(sum(X_INPUT[2])), 1.7888, "9.4.7 '学习'行 z15=1.7888")
    assert_close(round4(sum(X_INPUT[3])), 0.8944, "9.4.7 'AI'行 z15=0.8944")


def verify_activation() -> None:
    """9.3 / 9.4.5：ReLU 后 h 恰 4 个 0；GELU 门控 g∈(0,1)；SwiGLU 参数账。"""
    h = [max(0.0, v) for v in Z_EXPECTED]
    assert_close(h, H_EXPECTED, "9.4.5 ReLU 后 16 维 h 逐格")
    assert_equal(h.count(0.0000), 4, "9.4.5 h 中恰 4 个 0")
    assert_equal([i + 1 for i, v in enumerate(h) if v == 0.0000], NEGATIVE_UNITS,
                 "9.4.5 四个 0 的位置 3/8/12/14")

    # 第一批修订版：GELU 门控 g（含 0.5）在 (0,1)，裸括号在 (0,2)
    g_pos, bare_pos = gelu_gate(1.3416)
    g_neg, bare_neg = gelu_gate(-0.3944)
    assert_close(round4(g_pos), 0.9100, "9.3.1 GELU(1.3416) 的门控 g≈0.9100")
    assert_close(round4(g_neg), 0.3467, "9.3.1 GELU(-0.3944) 的门控 g≈0.3467")
    assert_equal(0 < g_pos < 1 and 0 < g_neg < 1, True,
                 "9.3.1 修订版：整个门控 g=0.5(1+tanh)∈(0,1)")
    assert_equal(0 < bare_pos < 2 and 0 < bare_neg < 2, True,
                 "9.3.1 裸括号 1+tanh∈(0,2)，不是 (0,1)")
    assert_close([round4(gelu(v)) for v in (-0.3944, 0.6708, 1.3416, 2.6832, -0.2112)],
                 [-0.1367, 0.5023, 1.2208, 2.6739, -0.0879],
                 "9.3.2 / 9.4.5 GELU 逐格（含负尾巴与大正数近似恒等）")
    assert_close(round4(1.3416 * g_pos), 1.2208, "9.3.1 GELU(z)=z·g 对账")

    # SwiGLU：3 个矩阵，等参数量时中间维取 8/3 d（忽略偏置口径）
    d_ff_prime = 8 * D_MODEL / 3
    assert_close(round4(d_ff_prime), 10.6667, "9.3.4 d_ff'=8/3 d=10.6667")
    assert_close(round(d_ff_prime, 2), 10.67, "9.3.4 正文写作约 10.67（两位小数）")
    assert_equal(round(d_ff_prime), 11, "9.3.4 取整 11")
    assert_close(2 * D_MODEL * D_FF, 128, "9.3.4 忽略偏置 两矩阵 2×4×16=128")
    assert_close(3 * D_MODEL * round(d_ff_prime), 132,
                 "9.3.4 忽略偏置 三矩阵 3×4×11=132")
    assert_close(2 * D_MODEL * D_FF + D_FF + D_MODEL, 148, "9.3.4 含偏置 两矩阵 148")
    assert_close(3 * D_MODEL * round(d_ff_prime) + round(d_ff_prime)
                 + round(d_ff_prime) + D_MODEL, 158, "9.3.4 含偏置 三矩阵 158")


def verify_ffn_output() -> None:
    """9.4.6：16→4 逐维加权求和加偏置，输出"我"行逐格。"""
    y = [round4(sum(w * H_EXPECTED[j] for j, w in terms) + B2[d])
         for d, terms in enumerate(W2_NONZERO)]
    assert_close(y, Y_EXPECTED, "9.4.6 输出'我'行逐格")
    assert_close(y[0], 0.9472, "9.4.6 y1 完整算式 0.9472")
    assert_close(y[3], 0.1304, "9.4.6 y4 完整算式 0.1304")
    assert_equal(len(y), D_MODEL, "9.4.6 输出仍是 4 个数（形状复原）")
    h_gelu = [gelu(v) for v in Z_EXPECTED]
    y1_gelu = round4(0.5 * h_gelu[0] + 0.5 * h_gelu[1] + 0.5 * h_gelu[8]
                     - 0.5 * h_gelu[14] + B2[0])
    assert_close(y1_gelu, 0.7611, "9.4.5 GELU 版第 1 维输出 0.7611")
    assert_close(round4(y[0] - y1_gelu), 0.1861, "9.4.5 ReLU/GELU 输出差 0.1861")


def verify_param_budget() -> None:
    """9.5 + 9.6.6：148 / 64 / 44 参数账、212 与 0.6981；MoE 608/312。"""
    first = D_MODEL * D_FF + D_FF
    second = D_FF * D_MODEL + D_MODEL
    p_ffn = first + second
    assert_close(first, 80, "9.5.1 第一层 64+16=80")
    assert_close(second, 68, "9.5.1 第二层 64+4=68")
    assert_close(p_ffn, 148, "9.5.1 FFN 合计 80+68=148")
    p_attn = H * 3 * (D_MODEL * D_K) + D_MODEL * D_MODEL
    assert_close(p_attn, 64, "9.5.1 注意力 2×3×8+16=64")
    assert_close(4 * D_MODEL ** 2, 64, "9.5.1 短写法 4 d_model²=64")
    p_emb = V * D_MODEL
    assert_close(p_emb, 44, "9.5.1 嵌入表 11×4=44")
    one_layer = p_attn + p_ffn
    assert_close(one_layer, 212, "9.5.2 一层注意力+FFN=212")
    assert_close(round4(p_ffn / one_layer), 0.6981, "9.5.2 FFN 占比 148/212=0.6981")
    assert_close(round4(p_attn / one_layer), 0.3019, "9.5.2 注意力占比 64/212=0.3019")
    assert_close(round4(D_FF / (D_FF + 2 * D_MODEL)), 0.6667,
                 "9.5.3 k/(k+2)=4/6=0.6667（约三分之二）")
    p_moe = N_EXP * p_ffn + D_MODEL * N_EXP
    p_active = TOP_K * p_ffn + D_MODEL * N_EXP
    assert_close(p_moe, 608, "9.6.6 MoE 总参数 4×148+16=608")
    assert_close(p_active, 312, "9.6.6 每 token 乘加 2×148+16=312")
    assert_close(round4(p_active / p_moe), 0.5132, "9.6.6 激活率 312/608=51.3%")
    assert_close(round4(312 / 608 * 100), 51.3158, "9.6.6 激活率百分数 51.3%")


def verify_moe_routing() -> None:
    """9.6.3 第三批口径说明：g1/g2 双口径与对应 y 双口径，分别断言。"""
    s = [round4(sum(x * w for x, w in zip(X_INPUT[0], col))) for col in zip(*W_G)]
    assert_close(s, S_EXPECTED, "9.6.3 四个专家分数 s=xWg 逐格")
    p = softmax_shifted(s)
    assert_close([round4(v) for v in p], P_EXPECTED, "9.6.3 路由概率 p 逐格")
    assert_close(round4(sum(round4(v) for v in p)), 1.0000, "9.6.3 展示概率行和 1.0000")
    top = sorted(range(N_EXP), key=lambda i: -s[i])[:TOP_K]
    assert_equal([i + 1 for i in top], [1, 2], "9.6.3 top-2 选中专家 1、2")

    e = [math.exp(v) for v in s]
    assert_close(round4(e[0]), 3.0587, "9.6.3 e^1.1180=3.0587")
    assert_close(round4(e[1]), 2.4459, "9.6.3 e^0.8944=2.4459")
    g_full = [e[0] / (e[0] + e[1]), e[1] / (e[0] + e[1])]
    assert_close([round4(v) for v in g_full], G_FULL_EXPECTED,
                 "9.6.3 未舍入指数口径 0.5557/0.4443（正文与快照采用）")
    g_disp = [P_EXPECTED[0] / (P_EXPECTED[0] + P_EXPECTED[1]),
              P_EXPECTED[1] / (P_EXPECTED[0] + P_EXPECTED[1])]
    assert_close([round4(v) for v in g_disp], G_DISP_EXPECTED,
                 "9.6.3 展示概率相除口径 0.5556/0.4444（口径说明）")
    assert_equal(g_full[0] > g_disp[0], True, "9.6.3 未舍入口径的 g1 略大")
    assert_close(round4(sum(g_full)), 1.0000, "9.6.3 门控权重归一化和为 1")

    y_full = [round4(g_full[0] * Y_EXPECTED[i] + g_full[1] * E2_OUTPUT[i])
              for i in range(D_MODEL)]
    assert_close(y_full, Y_MOE_EXPECTED, "9.6.3 正文 y 逐格（未舍入口径）")
    y_disp = [round4(g_disp[0] * Y_EXPECTED[i] + g_disp[1] * E2_OUTPUT[i])
              for i in range(D_MODEL)]
    assert_close(y_disp[0], 0.6640, "9.6.3 展示值口径 y1 会变成 0.6640")
    assert_close(y_full[0] - y_disp[0], 0.0001, "9.6.3 两口径 y1 相差 0.0001")


def verify_aux_loss_and_capacity() -> None:
    """9.6.4–9.6.6 第一批修正版：N∑fP=1、裸括号=0.25；偏载与容量因子。"""
    pairings = [[1, 2], [1, 3], [1, 2], [1, 4]]   # 我/爱/学习/AI
    counts = [sum(1 for pair in pairings for e in pair if e == i + 1)
              for i in range(N_EXP)]
    assert_close(counts, [4, 2, 1, 1], "9.6.4 各专家收到的配对数")
    assert_close(round4(sum(counts) / sum(len(p) for p in pairings)), 1.0000,
                 "9.6.4 配对总数 8")
    f = [c / sum(len(p) for p in pairings) for c in counts]
    assert_close([round4(v) for v in f], [0.5000, 0.2500, 0.1250, 0.1250],
                 "9.6.4 f=[0.5, 0.25, 0.125, 0.125] 逐格")
    P = [0.40, 0.30, 0.18, 0.12]
    assert_close(round4(sum(P)), 1.0000, "9.6.4 ΣP_i=1")
    dot = sum(f[i] * P[i] for i in range(N_EXP))
    assert_close(round4(dot), 0.3125, "9.6.4 偏载例裸括号 0.3125")
    assert_close(round4(N_EXP * dot), 1.2500, "9.6.4 偏载例 N×括号=1.2500 > 基准 1")
    assert_close(round4(ALPHA * N_EXP * dot), 0.0125, "9.6.4 L_aux=0.01×1.25=0.0125")

    # 第一批修正版：均衡基准是 N×括号=1，裸括号=1/N=0.25（不是旧的"括号=1"）
    f_bal = [1 / N_EXP] * N_EXP
    P_bal = [1 / N_EXP] * N_EXP
    bare_bal = sum(f_bal[i] * P_bal[i] for i in range(N_EXP))
    assert_close(round4(bare_bal), 0.2500, "9.6.4 修正版：均衡裸括号=0.25（不是 1）")
    assert_close(round4(N_EXP * bare_bal), 1.0000, "9.6.4 修正版：N∑fP=1.0")
    assert_close(round4(ALPHA * N_EXP * bare_bal), ALPHA, "9.6.4 均衡时 L_aux=α=0.01")
    f_col, P_col = [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    dot_col = sum(f_col[i] * P_col[i] for i in range(N_EXP))
    assert_close(round4(dot_col), 1.0000, "9.7.1 专家坍塌时裸括号=1（与均衡基准区分）")
    assert_close(round4(N_EXP * dot_col), 4.0000, "9.7.1 坍塌时 N×括号=4")
    assert_close(round4(ALPHA * N_EXP * dot_col), 0.0400,
                 "9.7.1 坍塌辅助损失 0.04=均衡基准 0.01 的 4 倍")

    T = len(SRC_IDS)                 # 本例 batch 内 4 个 token
    capacity = lambda gamma: round4(gamma * T * TOP_K / N_EXP)
    assert_equal(T, 4, "9.6.5 batch token 数 T=4")
    assert_close(capacity(1.00), 2.0000, "9.6.5 γ=1 时 C=2")
    assert_close(counts[0] - capacity(1.00), 2, "9.6.5 γ=1 丢弃 2 个配对")
    assert_close(capacity(1.25), 2.5000, "9.6.5 γ=1.25 时 C=2.5")
    cap_round = math.floor(capacity(1.25) + 0.5)   # 正文 2.5 向上取整到 3
    assert_equal(cap_round, 3, "9.6.5 C=2.5 取整 3")
    assert_close(counts[0] - cap_round, 1, "9.6.5 γ=1.25 丢弃 1 个配对")


def main() -> None:
    verify_ffn_input_and_upsample()
    verify_activation()
    verify_ffn_output()
    verify_param_budget()
    verify_moe_routing()
    verify_aux_loss_and_capacity()
    print(describe_baseline())
    print(f"09 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
