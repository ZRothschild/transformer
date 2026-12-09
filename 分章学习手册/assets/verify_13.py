# -*- coding: utf-8 -*-
"""第 13 章《微调与对齐：SFT、LoRA/QLoRA、RLHF、DPO、GRPO》复算脚本（第 5 批）。

对应正文与手算表（数值来源均为 13_微调与对齐.md，并经 /tmp/snapshots.md 复核）：
- 13.2.2–13.2.4：SFT 9 位置表（含 `<BOS>`），掩码只算后 5 位，loss 0.3125→0.1700，差 0.1425。
- 13.3.3–13.3.4：LoRA r=1、α=2、缩放 α/r=2；A(4×1)、B(1×4) 逐格，
  ΔW 与 W' 全表，"我"的新输出 h'=[-0.05,0.15,-0.1,0.3]；
  真实规模 65536/16777216=0.39%。
- 13.4.3（含第三批双量化口径说明）：QLoRA 14.0000→3.5000→3.6113 GB；
  双量化把 0.5 bit/参数压到 0.127 bit/参数（节省 0.373 bit），两者不可说反。
- 13.5.2 / 13.5.5：奖励模型 loss 0.4741/0.7981、平均 0.6361；
  PPO 裁剪 ε=0.2，区间 [0.8,1.2]。π_old 是采样旧策略，π_ref 是冻结参考模型，
  两者不是同一个模型（正文以脚注强调，脚本在 docstring 与打印中保留该区分）。
- 13.6.3–13.6.4（第三批补）：DPO z₁=0.0400、σ=0.5100、L₁=0.6733；
  z₂=0.0200、σ=0.5050、L₂=0.6832；平均 0.6783；梯度 ∓0.0490/±0.0495。
- 13.7.3（第三批补）：GRPO 奖励 [1,0,0.5,0.5]、均值 0.5、标准差 0.3536、
  优势 [1.4142,-1.4142,0,0]，按正文数值例 J_GRPO=0.1314（末项 KL=0.0100）。
- 13.9.1：胜率 120/200=60.0%，95% 区间 [53.2%,66.8%]。

运行命令：
    cd 分章学习手册 && python3 assets/verify_13.py

输入约定：V / d_model / h / d_k / d_v / d_ff 与 id 序列全部 import 自
verify_common；其余数值一律回查正文。纯 Python 标准库，无第三方依赖。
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
    describe_baseline,
)

_COUNT = 0


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    """逐格断言（递归），容差 ATOL=1e-4，实现来自公共底座。"""
    global _COUNT
    _COUNT += 1
    _assert_close(actual, expected, label, path)


def assert_equal(actual, expected, label: str = "") -> None:
    global _COUNT
    _COUNT += 1
    if actual != expected:
        raise AssertionError(f"{label} 不一致: actual={actual} expected={expected}")


def round4(x: float) -> float:
    return round(x, 4)


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


# ---------------- 13.2 SFT 9 位置表 ----------------
SFT_PROBS = [0.7316, 0.5379, 0.5770, 0.6188, 0.8187,
             0.8607, 0.9048, 0.9512, 0.7047]
SFT_NEGLOG = [0.3125, 0.6201, 0.5499, 0.4800, 0.2000,
              0.1500, 0.1000, 0.0500, 0.3500]
SFT_MASK = [0, 0, 0, 0, 1, 1, 1, 1, 1]
SFT_INPUT_TOKENS = ["<BOS>", "我", "爱", "学习", "AI", "I", "love", "learning", "AI"]
SFT_LABEL_TOKENS = ["我", "爱", "学习", "AI", "I", "love", "learning", "AI", "<EOS>"]

# ---------------- 13.3 LoRA ----------------
LORA_A = [1.0, 0.5, 0.25, -1.0]
LORA_B = [0.5, -0.5, 1.0, 0.0]
LORA_R, LORA_ALPHA = 1, 2
LORA_SCALE = LORA_ALPHA / LORA_R
DELTA_W = [
    [1.0, -1.0, 2.0, 0.0],
    [0.5, -0.5, 1.0, 0.0],
    [0.25, -0.25, 0.5, 0.0],
    [-1.0, 1.0, -2.0, 0.0],
]
W_NEW = [
    [2.0, -1.0, 2.0, 0.0],
    [0.5, 0.5, 1.0, 0.0],
    [0.25, -0.25, 1.5, 0.0],
    [-1.0, 1.0, -2.0, 1.0],
]
X_WO = [0.1, 0.0, 0.2, 0.3]        # 第 2 章算例卡 id=4 "我"
LORA_H_PRIME = [-0.0500, 0.1500, -0.1000, 0.3000]

# ---------------- 13.4 QLoRA ----------------
QLORA_BYTES = [2.0, 0.5, 0.5 + 4 / 64, 0.5159]
QLORA_GB = [14.0000, 3.5000, 3.9375, 3.6113]

# ---------------- 13.5 奖励模型与 PPO ----------------
RM_DIFF = [0.5, -0.2]
RM_SIGMA = [0.6225, 0.4502]
RM_LOSS = [0.4741, 0.7981]
PPO_EPS = 0.2

# ---------------- 13.6 DPO ----------------
DPO_BETA = 0.1
DPO_LOGP = [
    (0.3, -0.1),   # 第 1 组：赢的 log 概率差、输的 log 概率差
    (0.1, -0.1),   # 第 2 组
]
DPO_Z = [0.0400, 0.0200]
DPO_SIGMA = [0.5100, 0.5050]
DPO_LOSS = [0.6733, 0.6832]

# ---------------- 13.7 GRPO ----------------
GRPO_R = [1.0, 0.0, 0.5, 0.5]
GRPO_RHO = [1.50, 0.50, 1.00, 1.00]
GRPO_ADV = [1.4142, -1.4142, 0.0000, 0.0000]
GRPO_MIN = [1.6970, -1.1314, 0.0000, 0.0000]
GRPO_TERM = [0.4243, -0.2828, 0.0000, 0.0000]


def verify_sft_masked_loss() -> None:
    """13.2.2–13.2.4：9 位置表、掩码、两种 loss 及差值。"""
    assert_equal(len(SFT_PROBS), 9, "13.2.2 SFT 序列 9 个位置")
    assert_equal(SFT_INPUT_TOKENS[0], "<BOS>", "13.2.2 位置 1 是 <BOS>")
    assert_equal(SFT_INPUT_TOKENS[4], "AI", "13.2.2 位置 5 是提示末词 AI")
    assert_equal(SFT_LABEL_TOKENS[8], "<EOS>", "13.2.2 第 9 位标签 <EOS>")
    assert_equal(sum(SFT_MASK), 5, "13.2.2 计入 loss 的 5 个回答位置")
    assert_close([round4(-math.log(p)) for p in SFT_PROBS], SFT_NEGLOG,
                 "13.2.3 九个 -ln p")
    assert_close(round4(sum(SFT_NEGLOG) / 9), 0.3125, "13.2.3 不加掩码 loss")
    answer_loss = [SFT_NEGLOG[i] for i in range(9) if SFT_MASK[i] == 1]
    assert_close(answer_loss, [0.2000, 0.1500, 0.1000, 0.0500, 0.3500],
                 "13.2.3 五个回答位置损失")
    assert_close(round4(sum(answer_loss) / 5), 0.1700, "13.2.3 加掩码 loss")
    assert_close(round4(0.3125 - 0.1700), 0.1425, "13.2.3 两者之差")


def verify_lora_low_rank() -> None:
    """13.3.3–13.3.4：ΔW/W' 全表与例句输出。"""
    assert_equal((D_MODEL, D_MODEL), (4, 4), "13.3.2 W 为 4×4")
    assert_equal(LORA_R, 1, "13.3.2 秩 r=1")
    assert_equal(LORA_SCALE, 2.0, "13.3.2 缩放 α/r=2")
    assert_equal(len(LORA_A) + len(LORA_B), 8, "13.3.3 A+B 共 8 参数")
    assert_equal(D_MODEL * D_MODEL, 16, "13.3.3 原权重 16 参数")
    ab = [[round4(LORA_A[i] * LORA_B[j]) for j in range(D_MODEL)] for i in range(D_MODEL)]
    delta = [[round4(LORA_SCALE * ab[i][j]) for j in range(D_MODEL)] for i in range(D_MODEL)]
    assert_close(delta, DELTA_W, "13.3.4 ΔW=(α/r)AB 全表")
    w0 = [[1.0 if i == j else 0.0 for j in range(D_MODEL)] for i in range(D_MODEL)]
    merged = [[round4(w0[i][j] + DELTA_W[i][j]) for j in range(D_MODEL)]
              for i in range(D_MODEL)]
    assert_close(merged, W_NEW, "13.3.4 W'=W+ΔW 全表")
    assert_close(DELTA_W[0], [1.0000, -1.0000, 2.0000, 0.0000], "13.3.4 ΔW 第一行")
    assert_close(W_NEW[0], [2.0000, -1.0000, 2.0000, 0.0000], "13.3.4 W' 第一行")
    xa = round4(sum(X_WO[i] * LORA_A[i] for i in range(D_MODEL)))
    assert_close(xa, -0.1500, "13.3.4 xA=-0.1500")
    delta_h = [round4(LORA_SCALE * xa * LORA_B[j]) for j in range(D_MODEL)]
    assert_close(delta_h, [-0.1500, 0.1500, -0.3000, 0.0000], "13.3.4 Δh")
    h_prime = [round4(X_WO[j] + delta_h[j]) for j in range(D_MODEL)]
    assert_close(h_prime, LORA_H_PRIME, "13.3.4 h'=h+Δh")
    direct = [round4(sum(X_WO[i] * W_NEW[i][j] for i in range(D_MODEL)))
              for j in range(D_MODEL)]
    assert_close(direct, LORA_H_PRIME, "13.3.4 用 W' 直接相乘核对")
    trainable, total = 2 * 4096 * 8, 4096 ** 2
    assert_equal(trainable, 65536, "13.3.3 真实规模可训练参数 65536")
    assert_equal(total, 16777216, "13.3.3 原权重参数 16777216")
    assert_close(round(trainable / total, 4), 0.0039, "13.3.3 占比 0.39%")
    assert_close(round(trainable / total * 100, 2), 0.39, "13.3.3 百分比 0.39%")
    assert_equal((2 * 4096 * 4096, (2 * 4096 * 4096) // total),
                 (33554432, 2), "13.3.6 r=4096 时 LoRA 参数为全参的 2 倍")


def verify_qlora_double_quant() -> None:
    """13.4.3：显存 14→3.5→3.6113 GB 与双量化 0.5→0.127 bit（第三批口径）。"""
    assert_close(QLORA_BYTES, [2, 0.5, 0.5625, 0.5159], "13.4.3 每参数字节")
    assert_close([round4(b * 7) for b in QLORA_BYTES], QLORA_GB,
                 "13.4.3 7B 底座显存 GB")
    dq_bits = round4(8 / 64 + 32 / (64 * 256))
    assert_close(dq_bits, 0.1270, "13.4.3 双量化后开销 0.127 bit/参数")
    assert_close(round4(0.5 - dq_bits), 0.3730, "13.4.3 节省 0.373 bit（不是 0.127）")
    assert_close(round4(dq_bits / 8), 0.0159, "13.4.3 0.127 bit 折合 0.0159 字节")
    assert_close(round4(0.5 + dq_bits / 8), 0.5159, "13.4.3 NF4+双量化每参数字节")


def verify_rm_and_ppo_clip() -> None:
    """13.5.2 / 13.5.5：奖励模型 loss、PPO 裁剪表与 π_old/π_ref 区分。"""
    sig = [round4(sigmoid(d)) for d in RM_DIFF]
    assert_close(sig, RM_SIGMA, "13.5.2 σ(分差)")
    assert_close([-math.log(sigmoid(d)) for d in RM_DIFF], RM_LOSS,
                 "13.5.2 两组奖励模型 loss（全精度 σ 回代）")
    assert_close(round4(sum(RM_LOSS) / 2), 0.6361, "13.5.2 平均 loss")
    assert_close(PPO_EPS, 0.2, "13.5.5 ε=0.2")
    assert_close([1 - PPO_EPS, 1 + PPO_EPS], [0.8, 1.2], "13.5.5 裁剪区间")
    cases = [(1.0, 1.5, 1.2), (1.0, 0.7, 0.7), (-1.0, 1.5, -1.5), (-1.0, 0.5, -0.8)]
    picked = []
    for adv, rho, expected in cases:
        clipped = min(max(rho, 0.8), 1.2)
        picked.append(round4(min(rho * adv, clipped * adv)))
    assert_close(picked, [1.2, 0.7, -1.5, -0.8], "13.5.5 PPO min 四行取值")
    assert_close(round4(0.02 * 0.5), 0.0100, "13.5.4 KL 逐 token 扣减示例")
    # 13.5.5 脚注：概率比的分母是采样时的 π_old（随训练滚动），
    # 不是全程冻结的 π_ref；两者统计口径不同，正文无数值，此处只作口径说明。


def verify_dpo_loss_and_grad() -> None:
    """13.6.3–13.6.4（第三批补）：z、σ、loss、平均与梯度方向。"""
    z_calc = [round4(DPO_BETA * (w - l)) for w, l in DPO_LOGP]
    assert_close(z_calc, DPO_Z, "13.6.3 z₁=0.0400、z₂=0.0200")
    assert_close([round4(sigmoid(z)) for z in DPO_Z], DPO_SIGMA,
                 "13.6.3 σ(0.04)=0.5100、σ(0.02)=0.5050")
    assert_close([round4(-math.log(s)) for s in DPO_SIGMA], DPO_LOSS,
                 "13.6.3 L₁=0.6733、L₂=0.6832")
    assert_close(round4(sum(DPO_LOSS) / 2), 0.6783, "13.6.3 DPO 平均 loss")
    assert_close(round4(math.log(2)), 0.6931, "13.6.3 分差为 0 时 ln2=0.6931")
    dz = [round4(s - 1) for s in DPO_SIGMA]
    assert_close(dz, [-0.4900, -0.4950], "13.6.4 ∂L/∂z")
    assert_close(round4(DPO_BETA * dz[0]), -0.0490, "13.6.4 第 1 组抬赢答案")
    assert_close(round4(-DPO_BETA * dz[0]), 0.0490, "13.6.4 第 1 组压输答案")
    assert_close(round4(DPO_BETA * dz[1]), -0.0495, "13.6.4 第 2 组抬赢答案")
    assert_close(round4(-DPO_BETA * dz[1]), 0.0495, "13.6.4 第 2 组压输答案")
    z_beta1 = round4(1.0 * (0.3 - (-0.1)))
    assert_close(z_beta1, 0.4000, "13.6.3 β=1 时 z=0.4")
    assert_close(round4(sigmoid(z_beta1)), 0.5987, "13.6.3 β=1 时 σ=0.5987")
    assert_close(round4(-math.log(0.5987)), 0.5130, "13.6.3 β=1 时 loss=0.5130")
    # 逐 token 分解：赢 -0.5-(-0.8)=+0.3；输 -2.0-(-1.9)=-0.1
    assert_close(round4(-0.5000 - (-0.8000)), 0.3000, "13.6.3 赢答案逐 token 合计")
    assert_close(round4(-2.0000 - (-1.9000)), -0.1000, "13.6.3 输答案逐 token 合计")


def verify_grpo_advantages_and_objective() -> None:
    """13.7.3（第三批补）：组内归一优势与正文数值例 J_GRPO=0.1314。"""
    mean = sum(GRPO_R) / len(GRPO_R)
    assert_close(mean, 0.5000, "13.7.3 组均值")
    sq = [(r - mean) ** 2 for r in GRPO_R]
    assert_close([round4(v) for v in sq], [0.2500, 0.2500, 0.0000, 0.0000],
                 "13.7.3 偏差平方")
    var = sum(sq) / len(GRPO_R)
    std = math.sqrt(var)
    assert_close(round4(var), 0.1250, "13.7.3 方差 0.1250")
    assert_close(round4(std), 0.3536, "13.7.3 标准差 0.3536")
    adv_full = [(r - mean) / math.sqrt(var) for r in GRPO_R]
    assert_close([round4(v) for v in adv_full], GRPO_ADV, "13.7.3 四维优势")
    assert_close(round4(sum(GRPO_ADV)), 0.0000, "13.7.3 优势之和为 0")
    clipped = [min(max(rho, 0.8), 1.2) for rho in GRPO_RHO]
    mins = [round4(min(GRPO_RHO[i] * GRPO_ADV[i], clipped[i] * GRPO_ADV[i]))
            for i in range(4)]
    assert_close(mins, GRPO_MIN, "13.7.3 四行 min(裁剪前后)")
    terms = [round4(m / 4) for m in GRPO_MIN]
    assert_close(terms, GRPO_TERM, "13.7.3 每行 1/G 贡献")
    assert_close(round4(sum(terms)), 0.1415, "13.7.3 展示值相加 0.1415")
    assert_close(round4((1.2 - 0.8) * math.sqrt(2) / 4), 0.1414,
                 "13.7.3 未舍入求和 1.69704-1.13136=0.56568→0.1414")
    kl = round4(0.02 * 0.50)
    assert_close(kl, 0.0100, "13.7.3 整句 KL 项 0.0100")
    assert_close(0.1414 - kl, 0.1314, "13.7.3 J_GRPO=0.1314（正文数值例）")


def verify_win_rate_interval() -> None:
    """13.9.1：胜率 120/200 与 95% 区间。"""
    rate = 120 / 200
    assert_close(rate, 0.6000, "13.9.1 胜率 60.0%")
    se = math.sqrt(0.6 * 0.4 / 200)
    assert_close(round4(se), 0.0346, "13.9.1 标准误 0.0346")
    lo, hi = rate - 1.96 * se, rate + 1.96 * se
    assert_close([round(lo, 3), round(hi, 3)], [0.532, 0.668],
                 "13.9.1 95% 区间 [53.2%,66.8%]")
    assert_equal(lo > 0.5, True, "13.9.1 下界高于 50% 才说明更好")


def main() -> None:
    verify_sft_masked_loss()
    verify_lora_low_rank()
    verify_qlora_double_quant()
    verify_rm_and_ppo_clip()
    verify_dpo_loss_and_grad()
    verify_grpo_advantages_and_objective()
    verify_win_rate_interval()
    print(describe_baseline())
    print(f"13 章：{_COUNT} 个断言通过（atol=1e-4）")


if __name__ == "__main__":
    main()
