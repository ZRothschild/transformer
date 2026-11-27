# -*- coding: utf-8 -*-
"""全书复算脚本的公共底座（配套文件，非正文）。

唯一来源：00_融合大纲.md 数值基线 + 02 章算例卡三条 id 序列。
任何 verify_*.py 都必须从这里取常量，禁止在脚本里另造一套 V / d_model / 词表。

纯 Python 标准库实现，无第三方依赖，保证可独立运行。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

# ---- 全书数值基线（唯一来源，不得修改）----
V = 11
D_MODEL = 4
H = 2
D_K = 2
D_V = 2
D_FF = 16

# ---- 算例卡三条 id 序列（唯一来源，不得修改）----
SRC_IDS = [4, 5, 6, 7]                 # 我 / 爱 / 学习 / AI
DEC_IN_IDS = [2, 8, 9, 10, 7]          # <BOS> / I / love / learning / AI
LABEL_IDS = [8, 9, 10, 7, 3]           # I / love / learning / AI / <EOS>

# ---- 精度约定 ----
ATOL = 1e-4        # 逐格断言容差（正文四位小数）
ROW_SUM_ATOL = 1e-3  # softmax 行和容差（大纲 2.4 规定）

# ---- 词表（11 行：4 特殊 + 7 普通）----
ID2TOKEN = {
    0: "<PAD>", 1: "<UNK>", 2: "<BOS>", 3: "<EOS>",
    4: "我", 5: "爱", 6: "学习", 7: "AI",
    8: "I", 9: "love", 10: "learning",
}


def assert_close(actual, expected, label: str = "", path: str = "") -> None:
    """递归逐格断言，容差 ATOL=1e-4；失败时打印下标路径。

    支持标量、一维数组、二维矩阵及它们的嵌套组合。
    """
    if isinstance(actual, Sequence) and isinstance(expected, Sequence):
        if len(actual) != len(expected):
            raise AssertionError(
                f"{label or '长度'} 长度不一致: {path or '/'} "
                f"actual={len(actual)} expected={len(expected)}"
            )
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_close(a, e, label, f"{path}[{i}]" if path else f"[{i}]")
        return
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=ATOL):
        raise AssertionError(
            f"{label or '数值'} 不一致: {path or '/'} "
            f"actual={actual} expected={expected} diff={float(actual)-float(expected):+.6f}"
        )


def assert_row_sums(matrix: Sequence[Sequence[float]], label: str = "") -> None:
    """断言 softmax 每行之和为 1，容差 ROW_SUM_ATOL=1e-3。"""
    for i, row in enumerate(matrix):
        s = sum(row)
        if not math.isclose(s, 1.0, rel_tol=0.0, abs_tol=ROW_SUM_ATOL):
            raise AssertionError(f"{label or 'softmax'} 第 {i} 行行和={s:.6f}，偏离 1 超过 {ROW_SUM_ATOL}")


def describe_baseline() -> str:
    """返回一行可读的数值基线，供各脚本 --show-all 打印。"""
    return (
        f"V={V}, d_model={D_MODEL}, h={H}, d_k={D_K}, d_v={D_V}, d_ff={D_FF} | "
        f"源句={SRC_IDS}, 解码器输入={DEC_IN_IDS}, 标签={LABEL_IDS}"
    )


if __name__ == "__main__":
    print("公共底座自检")
    print(describe_baseline())
    assert_close([[0.0828, 0.1018], [0.0772, 0.0591]],
                 [[0.0828, 0.1018], [0.0772, 0.0591]], "自检矩阵")
    assert_row_sums([[0.0828, 0.9172], [0.0772, 0.9228]], "自检行和")
    try:
        assert_close(0.0772, 0.0773, "自检失败路径")
    except AssertionError as exc:
        print("失败分支按预期抛出：", exc)
    print("公共底座 OK")
