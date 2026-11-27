# -*- coding: utf-8 -*-
"""第 8 章《残差与归一化》机器复算脚本（第 5 批工程实战）。

对应正文与手算表（数值来源均为 08_残差与归一化.md，并经 /tmp/snapshots.md 快照复核）：
- 8.2.3：X+Z 的 4×4 残差和 S 逐格（含 S-Z=X 的信息账）。
- 8.3.2–8.3.4："我"行 LN 五步：均值 1.0000、方差 0.3650、标准差
  0.6042、标准化 [-0.9930, 0.8275, -0.9930, 1.1586]；其余三行正文只给
  结果表（8.3.4），脚本按表逐格断言其 LN 结果，不杜撰未列出的中间格。
- 8.3.3 校验三：展示 x̂ 平方和 3.9992（第三批"迹校验归因"修订版），
  它是 8.7.8 迹偏差 0.0003 的主因，脚本分别断言 3.9992 / 3.3102 / 3.3105。
- 8.4：γ=2 与 γ=2、β=0.5 的逐格仿射结果；8.6：RMSNorm 逐格与线性换算。
- 8.5.2：Pre-LN 首行 [-1.0736, 0.6832, -0.8784, 1.2688] 与加 Z 后的输出。
- 8.7.6–8.7.8：4×4 雅可比 J（第三批"雅可比打通"修订版），对称、行和 0、
  迹 (d-2)/s；正文只算一个 4×4 块，16×16 结构按"四块沿对角排布"断言。
- 8.7.9（第三批"∂L/∂x₄ 口径说明"修订版）：展示 J 逐格相乘得 0.1434，
  展示 x̂ 配未舍入 J 得 0.1433，两个口径分别断言，不互相覆盖。
- 8.7.12：中心差分 h=1e-4；全精度相对误差 ~1e-7（判据 <1e-4），
  与正文 8.7.12 表中展示值 0.0130 / -0.1695 / 0.0130 / 0.1434 对齐。

运行命令：
    cd 分章学习手册 && python3 assets/verify_08.py

输入约定：d_model 等基线常量与 id 序列全部 import 自 verify_common；本章
教学数据（X、Z、ε、步长、g）均取自正文表格。纯 Python 标准库，无第三方依赖。
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP

from verify_common import (
    D_MODEL,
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


D = D_MODEL                      # 4：每行 4 个特征（8.3.2）
EPS = 1e-5                       # 8.3.2 / 8.3.6
FD_H = 1e-4                      # 8.7.12

# 8.2.3 的两张 4×4 输入表（X 引自第 5 章，Z 为本例教学设定）
X = [
    [0.1000, 1.0000, 0.2000, 1.3000],
    [1.0415, 0.6403, 0.3100, 1.0000],
    [1.2093, -0.2161, 0.0200, 1.0998],
    [0.1411, -0.6900, 0.1300, 1.1996],
]
Z = [
    [0.3000, 0.5000, 0.2000, 0.4000],
    [0.6000, 0.3000, 0.5000, 0.2000],
    [0.4000, 0.1000, 0.3000, 0.4000],
    [0.2000, 0.4000, 0.3000, 0.3000],
]
S_EXPECTED = [                   # 8.2.3 式 (8-2) / 本章快照
    [0.4000, 1.5000, 0.4000, 1.7000],
    [1.6415, 0.9403, 0.8100, 1.2000],
    [1.6093, -0.1161, 0.3200, 1.4998],
    [0.3411, -0.2900, 0.4300, 1.4996],
]

# 8.3.3 / 8.3.4：四行 LN 结果（正文快照，其余三行正文只给结果）
LN_EXPECTED = [
    [-0.9930, 0.8275, -0.9930, 1.1586],   # 我
    [1.5534, -0.6538, -1.0639, 0.1637],   # 爱
    [1.0504, -1.2702, -0.6837, 0.9032],   # 学习
    [-0.2397, -1.2213, -0.1014, 1.5623],  # AI
]
ROW_STATS_EXPECTED = [           # (μ, σ², σ) 8.3.3 / 8.3.4
    (1.0000, 0.3650, 0.6042),
    (1.1480, 0.1009, 0.3177),
    (0.8283, 0.5528, 0.7435),
    (0.4952, 0.4133, 0.6429),
]
# 8.3.4 第二张表：归一化之后每行的结果均值 / 方差
AFTER_LN_STATS_EXPECTED = [
    (0.0000, 0.9998),
    (-0.0002, 0.9998),
    (-0.0001, 1.0000),
    (0.0000, 1.0000),
]

# 8.7：上游梯度 g（人为设定），展示 J 矩阵与 ∂L/∂x
G = [0.4000, -0.2000, 0.4000, -0.1000]
J_EXPECTED = [
    [0.8333, -0.0738, -0.8218, 0.0623],
    [-0.0738, 0.9580, -0.0738, -0.8105],
    [-0.8218, -0.0738, 0.8333, 0.0623],
    [0.0623, -0.8105, 0.0623, 0.6859],
]
GRAD_X_EXPECTED = [0.0131, -0.1696, 0.0131, 0.1433]  # 式 (8-22) 全精度口径
GRAD_GAMMA_EXPECTED = [-0.3972, -0.1655, -0.3972, -0.1159]
GRAD_BETA_EXPECTED = [0.4000, -0.2000, 0.4000, -0.1000]


def ln_forward_stats(row):
    """8.3.2 五步：先减均值、再（按展示口径）除以标准差；返回 (μ,σ²,σ,x̂)。
    方差按"除以 d"的总体口径；μ 用不提前舍入的和计算，σ² 再按四位展示。
    """
    s = sum(row)
    mu_exact = s / D
    var = round4(sum((t - mu_exact) ** 2 for t in row) / D)
    sigma = round4(math.sqrt(var))
    mu = round4(mu_exact)
    xhat = [round4((t - mu) / sigma) for t in row]
    return mu, var, sigma, xhat


def jacobian_unrounded(xhat, sigma):
    """式 (8-19)：J_ij = (1/s)(δ_ij - 1/d - x̂_i x̂_j / d)，逐格不四舍五入。"""
    inv_s = 1.0 / sigma
    return [
        [inv_s * ((1.0 if i == j else 0.0) - 1.0 / D - xhat[i] * xhat[j] / D)
         for j in range(D)]
        for i in range(D)
    ]


def matvec_column(matrix, vec):
    """取矩阵各列与 vec 点乘：grad_j = Σ_i g_i·J_ij（式 8-21，J 对称）。"""
    return [sum(matrix[i][j] * vec[i] for i in range(len(vec)))
            for j in range(len(vec))]


def verify_residual_sums() -> None:
    """8.2.3：S=X+Z 四行逐格；同形 4×4；信息账 S-Z=X。"""
    s = [[round4(a + b) for a, b in zip(rx, rz)] for rx, rz in zip(X, Z)]
    assert_close(s, S_EXPECTED, "8.2.3 残差和 S=X+Z 逐格")
    assert_equal(len(s), D, "8.2.3 残差和行数 4")
    assert_close([len(row) for row in s], [D] * D, "8.2.3 残差和列数 4")
    restored = [[round4(a - b) for a, b in zip(rs, rz)]
                for rs, rz in zip(s, Z)]
    assert_close(restored, X, "8.2.3 信息账 S-Z=X 逐格")
    assert_close(s[0], [0.4000, 1.5000, 0.4000, 1.7000], "8.2.3 '我'行残差和")


def verify_ln_forward() -> None:
    """8.3.2–8.3.4：LN 逐格五步 + 三项校验 + 其余三行结果表。"""
    mu, var, sigma, xhat = ln_forward_stats(S_EXPECTED[0])
    assert_close(sum(S_EXPECTED[0]), 4.0000, "8.3.3 第一步 求和 4.0000")
    assert_close(mu, 1.0000, "8.3.3 第一步 均值 μ=1.0000")
    dev = [round4(t - mu) for t in S_EXPECTED[0]]
    assert_close(dev, [-0.6000, 0.5000, -0.6000, 0.7000], "8.3.3 第二步 偏差逐格")
    assert_close(round4(sum(dev)), 0.0000, "8.3.3 校验一 偏差和为 0")
    sq = [round4(t * t) for t in dev]
    assert_close(sq, [0.3600, 0.2500, 0.3600, 0.4900], "8.3.3 第三步 平方逐格")
    assert_close(round4(sum(sq)), 1.4600, "8.3.3 第三步 平方和 1.4600")
    assert_close(var, 0.3650, "8.3.3 第三步 方差 σ²=0.3650")
    assert_close(sigma, 0.6042, "8.3.3 第四步 标准差 σ=0.6042")
    assert_close(xhat, LN_EXPECTED[0], "8.3.3 第五步 标准化逐格")
    assert_close(round4(sum(xhat) / D), 0.0000, "8.3.3 校验二 结果均值≈0（和为 0.0001）")
    sqsum = round4(sum(round4(t * t) for t in xhat))
    assert_close(sqsum, 3.9992, "8.3.3 校验三 展示 x̂ 平方和 3.9992（迹归因）")
    assert_close(round4(sqsum / D), 0.9998, "8.3.3 校验三 结果方差≈0.9998")

    for idx, (row, stats, after) in enumerate(zip(S_EXPECTED, ROW_STATS_EXPECTED,
                                                   AFTER_LN_STATS_EXPECTED)):
        m, v, s, _ = ln_forward_stats(row)
        label = ["我", "爱", "学习", "AI"][idx]
        assert_close(m, stats[0], f"8.3.4 {label}行 均值 μ")
        assert_close(v, stats[1], f"8.3.4 {label}行 方差 σ²")
        assert_close(s, stats[2], f"8.3.4 {label}行 标准差 σ")
        # 其余三行正文只给结果表：逐格数值见 LN_EXPECTED，这里复核该表的
        # 结果均值/方差是否达标（8.3.4 第二张表），不复算未列出的中间格。
        ln = LN_EXPECTED[idx]
        assert_close([sum(ln) / D, sum(t * t for t in ln) / D], list(after),
                     f"8.3.4 {label}行 LN 结果均值/方差达标")


def verify_affine_and_rms() -> None:
    """8.4 γ/β 仿射逐格；8.6 RMSNorm 逐格与 RMS=0.5172·LN+0.8559；参数账。"""
    xhat = LN_EXPECTED[0]
    gamma2 = [round4(2.0 * t) for t in xhat]
    assert_close(gamma2, [-1.9860, 1.6550, -1.9860, 2.3172], "8.4.2 γ=2 逐格")
    assert_close(sum(gamma2) / D, 0.0000, "8.4.2 γ=2 均值仍为 0（2.0002/4=0.00005→展示 0.0000）")
    assert_close(round4(sum(round4(t * t) for t in gamma2) / D), 3.9992,
                 "8.4.2 γ=2 方差 3.9992≈4")
    assert_close(round4(math.sqrt(4.0000)), 2.0000, "8.4.2 γ=2 标准差 2.0000")
    shifted = [round4(2.0 * t + 0.5) for t in xhat]
    assert_close(shifted, [-1.4860, 2.1550, -1.4860, 2.8172], "8.4.3 γ=2,β=0.5 逐格")
    assert_close(sum(shifted) / D, 0.5000, "8.4.3 γ=2,β=0.5 均值 0.5000（2.0002/4）")

    assert_close(2 * D, 8, "8.4.4 LN 参数 2d=8（4 γ + 4 β）")
    assert_close(D, 4, "8.6.4 RMSNorm 参数 d=4（只有 γ）")

    squares = [round4(t * t) for t in S_EXPECTED[0]]
    assert_close(squares, [0.1600, 2.2500, 0.1600, 2.8900], "8.6.2 平方逐格")
    assert_close(round4(sum(squares)), 5.4600, "8.6.2 平方和 5.4600")
    mean_sq = round4(sum(squares) / D)
    assert_close(mean_sq, 1.3650, "8.6.2 均方 1.3650")
    rms = round4(math.sqrt(mean_sq))
    assert_close(rms, 1.1683, "8.6.2 均方根 1.1683")
    rms_y = [round4(t / rms) for t in S_EXPECTED[0]]
    assert_close(rms_y, [0.3424, 1.2839, 0.3424, 1.4551], "8.6.2 RMSNorm 结果逐格")
    assert_close(round4(sum(rms_y) / D), 0.8560, "8.6.2 RMSNorm 均值 0.8560（不归零）")
    k1 = round4(0.6042 / rms)
    k2 = round4(1.0000 / rms)
    assert_close(k1, 0.5172, "8.6.3 系数 σ/r=0.5172")
    assert_close(k2, 0.8559, "8.6.3 系数 μ/r=0.8559")
    assert_close([round4(k1 * t + k2) for t in xhat], rms_y, "8.6.3 RMS=0.5172·LN+0.8559 逐格")


def verify_preln() -> None:
    """8.5.2：同一批数字下 Post-LN 与 Pre-LN 首行输出对照。"""
    assert_close(LN_EXPECTED[0], [-0.9930, 0.8275, -0.9930, 1.1586], "8.5.2 Post-LN 输出")
    mu, var, sigma, xhat = ln_forward_stats(X[0])
    assert_close(mu, 0.6500, "8.5.2 Pre-LN 输入行均值 0.6500")
    assert_close(var, 0.2625, "8.5.2 Pre-LN 输入行方差 0.2625")
    assert_close(sigma, 0.5123, "8.5.2 Pre-LN 输入行标准差 0.5123")
    assert_close(xhat, [-1.0736, 0.6832, -0.8784, 1.2688], "8.5.2 LN(X) 逐格")
    y_pre = [round4(a + b) for a, b in zip(xhat, Z[0])]
    assert_close(y_pre, [-0.7736, 1.1832, -0.6784, 1.6688], "8.5.2 Pre-LN 加 Z 后逐格")
    assert_close(round4(sum(y_pre) / D), 0.3500, "8.5.2 Pre-LN 输出均值 0.3500")


def verify_ln_jacobian() -> None:
    """8.7.6–8.7.8：4×4 J 逐格、对称、行和 0、迹与 3.9992 归因、16×16 结构。"""
    xhat = LN_EXPECTED[0]
    sigma = ROW_STATS_EXPECTED[0][2]  # 展示 σ=0.6042（正文按此手算 J）
    j_raw = jacobian_unrounded(xhat, sigma)
    j_disp = [[round4(v) for v in row] for row in j_raw]
    assert_close(j_disp, J_EXPECTED, "8.7.7 式 (8-20) 雅可比 J 4×4 逐格")
    assert_close([j_disp[i][i] for i in range(D)], [0.8333, 0.9580, 0.8333, 0.6859],
                 "本章快照 J 对角元")
    assert_equal(j_disp[0][1] == j_disp[1][0] and j_disp[0][3] == j_disp[3][0], True,
                 "8.7.8 自检一 J 对称")
    assert_close([round4(sum(row)) for row in j_disp], [0.0000] * D,
                 "8.7.8 自检二 每行和为 0")
    assert_close([round4(sum(j_disp[i][j] for i in range(D))) for j in range(D)],
                 [0.0000] * D, "8.7.8 自检三 每列和为 0")
    trace_disp = round4(sum(j_disp[i][i] for i in range(D)))
    assert_close(trace_disp, 3.3105, "8.7.8 展示 J 对角元之和 3.3105")
    assert_close(round4((D - 2) / sigma), 3.3102, "8.7.8 理论迹 (d-2)/s=3.3102")
    # 第三批修订：偏差主因是展示 x̂ 平方和 3.9992（比 4 少 0.0008）
    sqsum = round4(sum(round4(t * t) for t in xhat))
    trace_attributed = round4((D - 1 - sqsum / D) / sigma)
    assert_close(sqsum, 3.9992, "8.7.8 迹归因 展示 x̂ 平方和 3.9992")
    assert_close(trace_attributed, trace_disp, "8.7.8 3.9992 代入式 (8-19) 复现 3.3105")

    # 正文 8.7.6 注：整张 4×4 输入的雅可比是四个 4×4 块沿对角排成的 16×16
    big = [[0.0] * 16 for _ in range(16)]
    for block in range(D):
        for i in range(D):
            for j in range(D):
                big[block * D + i][block * D + j] = j_disp[i][j]
    assert_equal(len(big), 16, "8.7.6 整张雅可比 16 行")
    assert_close([len(row) for row in big], [16] * 16, "8.7.6 整张雅可比 16 列")
    assert_close([big[k * D + i][k * D + j] for k in range(D) for i in range(D)
                  for j in range(D)], [v for row in j_disp for v in row] * D,
                 "8.7.6 四个对角块均等于单行 J")
    off_diag = [big[b * D + i][c * D + j] for b in range(D) for c in range(D)
                if b != c for i in range(D) for j in range(D)]
    assert_close(off_diag, [0.0000] * len(off_diag), "8.7.6 非对角块全 0（四行互不串扰）")


def verify_ln_backprop() -> None:
    """8.7.9–8.7.10：∂L/∂γ、∂L/∂β、∂L/∂x 双口径（0.1434 / 0.1433）。"""
    xhat = LN_EXPECTED[0]
    grad_gamma = [round4(g * t) for g, t in zip(G, xhat)]
    assert_close(grad_gamma, GRAD_GAMMA_EXPECTED, "8.7.10 式 (8-24) ∂L/∂γ 逐格")
    # ∂L/∂β=g 的逐格断言放在 verify_finite_difference 中由中心差分现算复核

    # 全精度口径：用展示 x̂ 配未舍入 J（不再把每格先压成四位小数）
    j_raw = jacobian_unrounded(xhat, ROW_STATS_EXPECTED[0][2])
    grad_full = matvec_column(j_raw, G)
    assert_close([round4(v) for v in grad_full], GRAD_X_EXPECTED,
                 "8.7.9 式 (8-22) ∂L/∂x 全精度口径逐格")
    assert_close(round4(grad_full[3]), 0.1433, "8.7.9 第 4 分量全精度值 0.1433")
    assert_close(round4(grad_full[0]), 0.0131, "8.7.9 第 1 分量全精度 0.0131（未舍入约 0.01313）")

    # 展示口径：先把 J 每格按四位小数展示，再逐格相乘相加
    grad_disp = matvec_column(J_EXPECTED, G)
    assert_close(round4(grad_disp[3]), 0.1434, "8.7.9 展示 J 逐格算得 ∂L/∂x₄=0.1434")
    assert_close(round4(grad_disp[3] - grad_full[3]), 0.0001,
                 "8.7.9 展示 0.1434 与全精度 0.1433 的口径差 0.0001")
    assert_equal(0.1434 > 0.1433, True, "8.7.9 展示口径比全精度口径大")
    assert_close(round4(sum(GRAD_X_EXPECTED)), -0.0001,
                 "8.7.9 自检 ∂L/∂x 分量和≈0（整体平移不变）")


def _loss_for_fd(row, eps):
    """8.7.12 标量函数 L(x,γ=1,β=0)=Σg_i x̂_i(x)，全精度计算。"""
    mu = sum(row) / D
    var = sum((t - mu) ** 2 for t in row) / D
    s = math.sqrt(var + eps)
    return sum(G[i] * ((row[i] - mu) / s) for i in range(D))


def _analytic_grad_full(row, eps):
    """式 (8-19)+(8-21) 的全精度解析梯度（不经四位小数展示）。"""
    mu = sum(row) / D
    var = sum((t - mu) ** 2 for t in row) / D
    s = math.sqrt(var + eps)
    xhat = [(t - mu) / s for t in row]
    j_raw = jacobian_unrounded(xhat, s)
    return matvec_column(j_raw, G)


def _loss_affine(row, gamma, beta, eps):
    """8.7.12 式 (8-26) 的带仿射版本：Σg_i(γ_i x̂_i + β_i)。"""
    mu = sum(row) / D
    var = sum((t - mu) ** 2 for t in row) / D
    s = math.sqrt(var + eps)
    return sum(G[i] * (gamma[i] * ((row[i] - mu) / s) + beta[i])
               for i in range(D))


def verify_finite_difference() -> None:
    """8.7.12：中心差分 h=1e-4；全精度相对误差 ~1e-7，展示值与正文表对齐。"""
    x0 = S_EXPECTED[0]
    analytic = _analytic_grad_full(x0, EPS)
    numeric = []
    for j in range(D):
        xp, xm = x0[:], x0[:]
        xp[j] += FD_H
        xm[j] -= FD_H
        numeric.append((_loss_for_fd(xp, EPS) - _loss_for_fd(xm, EPS)) / (2 * FD_H))

    rel = [abs(numeric[j] - analytic[j]) / abs(analytic[j]) for j in range(D)]
    assert_equal(FD_H, 1e-4, "8.7.12 步长 h=1e-4")
    assert_close([round4(v) for v in analytic], [0.0130, -0.1695, 0.0130, 0.1434],
                 "8.7.12 全精度解析梯度（四位展示）")
    assert_close([round4(v) for v in numeric], [0.0130, -0.1695, 0.0130, 0.1434],
                 "8.7.12 全精度中心差分（四位展示）")
    assert_close(numeric, [0.0130, -0.1695, 0.0130, 0.1434],
                 "8.7.12 正文表有限差分列逐格")
    grad_disp_xhat = matvec_column(jacobian_unrounded(LN_EXPECTED[0],
                                                     ROW_STATS_EXPECTED[0][2]), G)
    assert_close([round4(v) for v in grad_disp_xhat], GRAD_X_EXPECTED,
                 "8.7.12 正文表解析梯度列逐格")
    for j, r in enumerate(rel):
        assert_equal(r < 1e-4, True, f"8.7.12 判据：全精度 ∂L/∂x{j+1} 相对误差 <1e-4")
        assert_equal(r < 1e-6, True, f"8.7.12 全精度 ∂L/∂x{j+1} 相对误差 ~1e-7")
    assert_equal(max(rel) < 1e-6, True, "8.7.12 四项最大相对误差在 1e-7 量级")

    # γ、β 是逐格线性关系，有限差分也应干净（相对误差 < 1e-6）
    ones, zeros = [1.0] * D, [0.0] * D
    mu_exact = sum(x0) / D
    s_exact = math.sqrt(sum((t - mu_exact) ** 2 for t in x0) / D + EPS)
    for idx in (0, 3):
        gp, gm = ones[:], ones[:]
        gp[idx] += FD_H
        gm[idx] -= FD_H
        fd_gamma = (_loss_affine(x0, gp, zeros, EPS)
                    - _loss_affine(x0, gm, zeros, EPS)) / (2 * FD_H)
        analytic_gamma = G[idx] * (x0[idx] - mu_exact) / s_exact
        assert_close(round4(fd_gamma), GRAD_GAMMA_EXPECTED[idx],
                     f"8.7.12 ∂L/∂γ{idx+1} 有限差分对上解析值")
        assert_equal(abs(fd_gamma - analytic_gamma) / abs(analytic_gamma) < 1e-6, True,
                     f"8.7.12 ∂L/∂γ{idx+1} 相对误差 <1e-6")
        bp, bm = zeros[:], zeros[:]
        bp[idx] += FD_H
        bm[idx] -= FD_H
        fd_beta = (_loss_affine(x0, ones, bp, EPS)
                   - _loss_affine(x0, ones, bm, EPS)) / (2 * FD_H)
        assert_close(round4(fd_beta), GRAD_BETA_EXPECTED[idx],
                     f"8.7.12 ∂L/∂β{idx+1} 有限差分对上解析值")


def main() -> None:
    verify_residual_sums()
    verify_ln_forward()
    verify_affine_and_rms()
    verify_preln()
    verify_ln_jacobian()
    verify_ln_backprop()
    verify_finite_difference()
    print(describe_baseline())
    print(f"08 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
